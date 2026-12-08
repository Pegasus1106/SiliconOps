"""Approval, patch application, verification and outcome classification.

All functions are idempotent so Temporal activities can retry them:
  * one decision per proposal (unique constraint); a repeated identical decision returns the
    existing record, a conflicting one is rejected;
  * a patch is applied only with an approval bound to the proposal's diff hash and base commit,
    and the patched revision is a deterministic ref, so re-applying returns the same commit;
  * verification jobs have deterministic job keys.
The outcome is decided by code from recorded measurements, not by the model.
"""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from siliconops import analysis, memory, runner
from siliconops.common import artifact_path, emit, new_id, utcnow
from siliconops.drills import crash_point
from siliconops.db.models import Approval, Artifact, Evidence, Investigation, Job, PatchProposal
from siliconops.repos import Repo, repo_for
from siliconops.settings import app_config
from siliconops.tools.base import Principal, ToolContext, ToolError, record_evidence

SYSTEM = Principal("siliconops-workflow", {"system"}, {"*"})


class DecisionError(Exception):
    pass


# ----------------------------------------------------------------------------- approvals
def record_decision(s: Session, *, investigation_id: str, proposal_id: str, diff_sha256: str, base_commit: str,
                    decision: str, decider: str, comment: str | None) -> dict:
    if decision not in ("approve", "reject"):
        raise DecisionError("decision must be approve or reject")
    prop = s.get(PatchProposal, proposal_id, with_for_update=True)
    if prop is None or prop.investigation_id != investigation_id:
        raise DecisionError("unknown proposal for this investigation")
    existing = s.scalar(select(Approval).where(Approval.proposal_id == proposal_id))
    if existing:
        if (existing.decision, existing.decider, existing.diff_sha256) == (decision, decider, diff_sha256):
            return {"approval_id": existing.id, "decision": existing.decision, "replayed": True}
        raise DecisionError(f"proposal already has a decision ({existing.decision} by {existing.decider})")
    if prop.status != "pending":
        raise DecisionError(f"proposal is {prop.status}, not pending")
    if prop.expires_at < utcnow():
        prop.status = "expired"
        raise DecisionError("proposal has expired")
    if diff_sha256 != prop.diff_sha256 or Repo.diff_hash(prop.diff) != prop.diff_sha256:
        raise DecisionError("diff hash does not match the proposal under review")
    if base_commit != prop.base_commit:
        raise DecisionError("base commit does not match the proposal under review")
    inv = s.get(Investigation, investigation_id)
    if app_config().agent.require_distinct_approver and decider == inv.requester:
        raise DecisionError("the requester cannot approve their own investigation's patch")
    a = Approval(id=new_id("apr"), proposal_id=prop.id, investigation_id=investigation_id, decision=decision, decider=decider,
                 diff_sha256=diff_sha256, base_commit=base_commit, comment=comment)
    s.add(a)
    prop.status = "approved" if decision == "approve" else "rejected"
    emit(s, investigation_id, "decision_recorded", proposal_id=prop.id, decision=decision, decider=decider, approval_id=a.id)
    s.flush()
    return {"approval_id": a.id, "decision": decision, "replayed": False}


def expire_proposal(s: Session, proposal_id: str) -> None:
    prop = s.get(PatchProposal, proposal_id, with_for_update=True)
    if prop and prop.status == "pending":
        prop.status = "expired"
        emit(s, prop.investigation_id, "proposal_expired", proposal_id=prop.id)


# ----------------------------------------------------------------------------- apply
def apply_approved_patch(s: Session, investigation_id: str, proposal_id: str, approval_id: str) -> dict:
    prop = s.get(PatchProposal, proposal_id, with_for_update=True)
    apr = s.get(Approval, approval_id, with_for_update=True)
    if prop is None or prop.investigation_id != investigation_id:
        raise ToolError("unknown proposal for this investigation")
    if apr is None or apr.proposal_id != prop.id or apr.investigation_id != investigation_id:
        raise ToolError("approval does not belong to this proposal")
    if apr.decision != "approve":
        raise ToolError("proposal was not approved")
    if apr.diff_sha256 != prop.diff_sha256 or Repo.diff_hash(prop.diff) != prop.diff_sha256:
        raise ToolError("approved diff hash does not match the stored proposal (refusing to apply)")
    if apr.base_commit != prop.base_commit:
        raise ToolError("approval was given for a different base commit")
    inv = s.get(Investigation, investigation_id, with_for_update=True)
    if prop.status == "applied" and prop.applied_commit:
        return {"proposal_id": prop.id, "patched_commit": prop.applied_commit, "replayed": True}
    if prop.status != "approved":
        raise ToolError(f"proposal is {prop.status}")
    commit = repo_for(prop.project_id).apply_patch(prop.base_commit, prop.diff, f"{investigation_id}/{prop.id}",
                                                   f"SiliconOps {prop.id}: {prop.summary}\n\nApproved by {apr.decider} ({apr.id}).\n"
                                                   f"Diff sha256 {prop.diff_sha256}")
    crash_point("after_patch_ref", prop.id)                  # patched commit created, database not yet updated
    prop.status, prop.applied_commit = "applied", commit
    apr.consumed_at = apr.consumed_at or utcnow()
    pinned = dict(inv.pinned or {})
    pinned["patched_commit"] = commit
    inv.pinned = pinned
    emit(s, investigation_id, "patch_applied", proposal_id=prop.id, patched_commit=commit, approval_id=apr.id)
    s.flush()
    return {"proposal_id": prop.id, "patched_commit": commit, "replayed": False}


# ----------------------------------------------------------------------------- verification
@dataclass
class VerifyJob:
    key: str
    role: str            # patched | baseline
    profile: str
    revision: str
    params: dict


def verification_plan(s: Session, investigation_id: str, proposal_id: str) -> list[VerifyJob]:
    inv = s.get(Investigation, investigation_id)
    prop = s.get(PatchProposal, proposal_id)
    pcfg = app_config().project(inv.project_id)
    plan = []
    for profile in prop.verification_profiles:
        params = runner.validate_params(pcfg.profiles[profile], {})
        plan.append(VerifyJob(f"{inv.id}:verify:{prop.id}:{profile}", "patched", profile, prop.applied_commit, params))
        reuse = s.scalars(select(Job).where(Job.investigation_id == inv.id, Job.revision == inv.base_commit, Job.profile == profile,
                                            Job.status == "succeeded").order_by(Job.submitted_at)).all()
        reuse = [j for j in reuse if j.params == params]
        key = reuse[0].job_key if reuse else f"{inv.id}:verify-base:{profile}"
        plan.append(VerifyJob(key, "baseline", profile, inv.base_commit, params))
    return plan


def submit_verification_job(s: Session, investigation_id: str, vj: VerifyJob) -> str:
    inv = s.get(Investigation, investigation_id)
    job = runner.submit(s, job_key=vj.key, project_id=inv.project_id, investigation_id=inv.id, source="verification",
                        profile=vj.profile, revision=vj.revision, params=vj.params)
    return job.id


def _logits(s: Session, job: Job):
    aid = next((x for x in job.artifact_ids if x.endswith("_logits")), None)
    return artifact_path(s.get(Artifact, aid)) if aid else None


def evaluate_verification(s: Session, investigation_id: str, proposal_id: str, pairs: list[dict]) -> dict:
    """pairs: [{profile, patched_job_id, baseline_job_id}] -> deterministic pass/fail per profile."""
    inv = s.get(Investigation, investigation_id)
    pcfg = app_config().project(inv.project_id)
    checks = []
    for p in pairs:
        pj, bj = s.get(Job, p["patched_job_id"]), s.get(Job, p["baseline_job_id"])
        c: dict = {"profile": p["profile"], "patched_job": pj.id, "baseline_job": bj.id, "patched_status": pj.status}
        ok = pj.status == "succeeded" and bj.status == "succeeded"
        if not ok:
            c["error"] = (pj.result or {}).get("error") or (bj.result or {}).get("error")
        if ok and p["profile"] == "throughput":
            t = analysis.compare_throughput(bj.result, pj.result)
            c["throughput"] = {"baseline": t["baseline_mean_images_per_s"], "patched": t["candidate_mean_images_per_s"],
                               "ratio": t["ratio"], "required_min_ratio": pcfg.verification.throughput_min_ratio}
            ok = ok and t["ratio"] is not None and t["ratio"] >= pcfg.verification.throughput_min_ratio
        if pj.status == "succeeded" and bj.status == "succeeded" and p["profile"] in ("throughput", "correctness"):
            bl, pl = _logits(s, bj), _logits(s, pj)
            if bl and pl:
                cmp = analysis.compare_logits(bl, pl, pcfg.correctness.atol, pcfg.correctness.rtol)
                c["correctness"] = {k: cmp.get(k) for k in ("max_abs_error", "within_tolerance", "top1_flips", "atol", "rtol")}
                ok = ok and bool(cmp.get("within_tolerance"))
            else:
                c["correctness"] = {"error": "logits missing"}
                ok = False
        c["passed"] = bool(ok)
        checks.append(c)
    passed = bool(checks) and all(c["passed"] for c in checks)
    result = {"proposal_id": proposal_id, "passed": passed, "checks": checks,
              "rule": "every verification profile must pass; correctness is always checked against the frozen tolerance, "
                      f"throughput must reach {pcfg.verification.throughput_min_ratio:.0%} of the known-good revision"}
    ctx = ToolContext(s, SYSTEM, inv.project_id, inv)
    summary = "; ".join(f"{c['profile']}: {'pass' if c['passed'] else 'FAIL'}"
                        + (f" ({c['throughput']['patched']} vs {c['throughput']['baseline']} img/s, ratio {c['throughput']['ratio']})" if c.get("throughput") else "")
                        + (f" (max_abs_error {c['correctness']['max_abs_error']:.3g})" if c.get("correctness", {}).get("max_abs_error") is not None else "")
                        for c in checks)
    result["evidence_id"] = record_evidence(ctx, "verification", f"verification of {proposal_id}: {summary}",
                                            {"tool": "verification", "proposal_id": proposal_id}, result)
    emit(s, investigation_id, "verification_finished", proposal_id=proposal_id, passed=passed, summary=summary)
    return result


# ----------------------------------------------------------------------------- outcome
def classify(s: Session, investigation_id: str, terminal_reason: str | None, cancelled: bool) -> tuple[str, str]:
    inv = s.get(Investigation, investigation_id)
    if cancelled:
        return "cancelled", terminal_reason or "cancelled by request"
    ver = s.scalars(select(Evidence).where(Evidence.investigation_id == inv.id, Evidence.kind == "verification")
                    .order_by(Evidence.seq.desc())).first()
    if ver is not None:
        if ver.data.get("passed"):
            return "resolved", f"approved patch {ver.data['proposal_id']} applied and verification passed [{ver.id.split('/')[-1]}]"
        return "failed", f"approved patch {ver.data['proposal_id']} applied but verification failed [{ver.id.split('/')[-1]}]"
    props = s.scalars(select(PatchProposal).where(PatchProposal.investigation_id == inv.id)).all()
    if any(p.status == "rejected" for p in props) and not any(p.status in ("applied", "approved") for p in props):
        reason = "patch proposal rejected by the reviewer"
    elif any(p.status == "expired" for p in props):
        reason = "approval wait timed out"
    else:
        reason = terminal_reason or "no fix was proposed"
    if inv.diagnosis and inv.diagnosis.get("outcome") == "diagnosed":
        reason = f"diagnosed without a verified fix: {reason}"
    return "inconclusive", reason


def finalize(s: Session, investigation_id: str, terminal_reason: str | None, cancelled: bool) -> dict:
    from siliconops import report

    inv = s.get(Investigation, investigation_id, with_for_update=True)
    if inv.outcome is None:
        outcome, reason = classify(s, investigation_id, terminal_reason, cancelled)
        status = {"resolved": "completed", "failed": "failed", "cancelled": "cancelled"}.get(outcome, "inconclusive")
        inv.outcome, inv.outcome_reason, inv.status, inv.finished_at = outcome, reason, status, utcnow()
        emit(s, inv.id, "investigation_finished", outcome=outcome, reason=reason)
        s.flush()
        if outcome == "resolved":
            _memory_candidate(s, inv)
    rep = report.write_report(s, investigation_id)
    return {"investigation_id": inv.id, "outcome": inv.outcome, "reason": inv.outcome_reason, **rep}


def _memory_candidate(s: Session, inv: Investigation) -> None:
    prop = s.scalars(select(PatchProposal).where(PatchProposal.investigation_id == inv.id, PatchProposal.status == "applied")).first()
    if prop is None:
        return
    diag = inv.diagnosis or {}
    ev = s.scalars(select(Evidence).where(Evidence.investigation_id == inv.id, Evidence.kind.in_(["comparison", "verification", "diff"]))
                   .order_by(Evidence.seq)).all()
    m = memory.create_candidate(
        s, project_id=inv.project_id, investigation_id=inv.id, incident_family=inv.skill_name or "unknown",
        symptoms=inv.symptom + "\n" + "\n".join(e.summary for e in ev if e.kind == "comparison")[:1500],
        environment=(inv.pinned or {}).get("environment", {}), source_commit=inv.candidate_commit,
        verified_cause=diag.get("root_cause") or diag.get("diagnosis") or prop.rationale, resolution=prop.summary,
        resolution_diff=prop.diff, evidence=[{"id": e.id, "summary": e.summary} for e in ev])
    emit(s, inv.id, "memory_candidate", memory_id=m.id)
