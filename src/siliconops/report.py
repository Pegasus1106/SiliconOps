"""Investigation report (Markdown + JSON), assembled from database records.

Only the diagnosis text is model-written; it is labelled as such and its evidence ids are
checked to exist. Outcome, measurements, approvals and costs come from recorded data.
"""
from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from siliconops import budget
from siliconops.common import artifacts_root, sha256_bytes
from siliconops.db.models import Action, Approval, Artifact, Event, Evidence, Investigation, Job, ModelCall, PatchProposal
from siliconops.repos import repo_for


def _secs(a: datetime | None, b: datetime | None) -> float | None:
    return round((b - a).total_seconds(), 1) if a and b else None


def collect(s: Session, inv_id: str) -> dict:
    inv = s.get(Investigation, inv_id)
    repo = repo_for(inv.project_id)
    actions = s.scalars(select(Action).where(Action.investigation_id == inv_id).order_by(Action.turn)).all()
    evidence = s.scalars(select(Evidence).where(Evidence.investigation_id == inv_id).order_by(Evidence.seq)).all()
    jobs = s.scalars(select(Job).where(Job.investigation_id == inv_id).order_by(Job.submitted_at)).all()
    props = s.scalars(select(PatchProposal).where(PatchProposal.investigation_id == inv_id).order_by(PatchProposal.created_at)).all()
    approvals = {a.proposal_id: a for a in s.scalars(select(Approval).where(Approval.investigation_id == inv_id))}
    calls = s.scalars(select(ModelCall).where(ModelCall.investigation_id == inv_id).order_by(ModelCall.id)).all()
    events = s.scalars(select(Event).where(Event.investigation_id == inv_id).order_by(Event.id)).all()

    wait = 0.0
    created = {e.data.get("proposal_id"): e.created_at for e in events if e.type == "proposal_created"}
    for e in events:
        if e.type in ("decision_recorded", "proposal_expired") and e.data.get("proposal_id") in created:
            wait += (e.created_at - created[e.data["proposal_id"]]).total_seconds()
    end = inv.finished_at or (events[-1].created_at if events else inv.created_at)
    wall = (end - inv.created_at).total_seconds()

    rev_role = {inv.base_commit: "base", inv.candidate_commit: "candidate"}
    rev_role.update({p.applied_commit: f"patched ({p.id})" for p in props if p.applied_commit})
    verification = [e for e in evidence if e.kind == "verification"]
    comparisons = [e for e in evidence if e.kind == "comparison"]
    runner_images = sorted({j.runner.get("image_id", "") for j in jobs})
    torch_versions = sorted({(j.result or {}).get("torch_version") for j in jobs if (j.result or {}).get("torch_version")})
    settled = [c for c in calls if c.status in ("settled", "failed")]
    return {
        "investigation": {
            "id": inv.id, "project": inv.project_id, "requester": inv.requester, "symptom": inv.symptom,
            "status": inv.status, "outcome": inv.outcome, "outcome_reason": inv.outcome_reason,
            "base": {"ref": inv.base_ref, **repo.commit_info(inv.base_commit)},
            "candidate": {"ref": inv.candidate_ref, **repo.commit_info(inv.candidate_commit)},
            "permitted_profiles": inv.permitted_profiles, "budget": inv.budget, "use_memory": inv.use_memory,
            "created_at": inv.created_at.isoformat(), "finished_at": inv.finished_at.isoformat() if inv.finished_at else None,
        },
        "procedure": {"name": inv.skill_name, "version": inv.skill_version, "sha256": (inv.pinned or {}).get("skill_sha256")},
        "model": {"id": inv.model_id, "provider": (inv.pinned or {}).get("provider") or "bedrock",
                  "prompt_sha256": (inv.pinned or {}).get("prompt_sha256")},
        "diagnosis": inv.diagnosis, "hypotheses": inv.hypotheses,
        "evidence": [{"id": e.id.split("/")[-1], "kind": e.kind, "summary": e.summary, "source": e.source} for e in evidence],
        "comparisons": [{"id": e.id.split("/")[-1], "summary": e.summary, "data": e.data} for e in comparisons],
        "jobs": [{"job_id": j.id, "role": rev_role.get(j.revision, j.revision[:12]), "profile": j.profile, "params": j.params,
                  "revision": j.revision, "status": j.status, "source": j.source, "compute_seconds": j.compute_seconds,
                  "queue_seconds": _secs(j.submitted_at, j.started_at), "submit_attempts": j.submit_attempts,
                  "images_per_s": ((j.result or {}).get("throughput") or {}).get("mean"),
                  "error": ((j.result or {}).get("error") or {}).get("code"), "artifacts": j.artifact_ids} for j in jobs],
        "proposals": [{"id": p.id, "status": p.status, "base_commit": p.base_commit, "diff_sha256": p.diff_sha256, "files": p.files,
                       "summary": p.summary, "rationale": p.rationale, "expected_benefit": p.expected_benefit,
                       "verification_profiles": p.verification_profiles, "evidence_ids": p.evidence_ids, "memory_ids": p.memory_ids,
                       "applied_commit": p.applied_commit, "diff": p.diff, "created_at": p.created_at.isoformat(),
                       "decision": ({"decision": approvals[p.id].decision, "by": approvals[p.id].decider, "approval_id": approvals[p.id].id,
                                     "comment": approvals[p.id].comment, "at": approvals[p.id].created_at.isoformat()}
                                    if p.id in approvals else None)} for p in props],
        "verification": [e.data for e in verification],
        "timeline": [{"turn": a.turn, "kind": a.kind, "tool": a.tool, "args": a.args, "status": a.status,
                      "policy": a.policy, "evidence": a.evidence_ids, "error": (a.result or {}).get("error"),
                      "seconds": _secs(a.created_at, a.completed_at), "note": (a.assistant_text or "")[:300]} for a in actions],
        "cost": {
            "model_calls": len(settled), "model_call_attempts": len(calls),
            "input_tokens": sum(c.input_tokens for c in settled), "output_tokens": sum(c.output_tokens for c in settled),
            "model_cost_usd": round(sum(c.cost_usd for c in settled), 6),
            "price_reference": calls[-1].price_ref if calls else None,
            "model_latency_ms_total": sum(c.latency_ms or 0 for c in settled),
            "tool_calls": sum(1 for a in actions if a.kind == "tool_call"),
            "blocked_actions": sum(1 for a in actions if a.status == "blocked"),
            "jobs": len(jobs), "compute_seconds": round(sum(j.compute_seconds or 0 for j in jobs), 1),
            "wall_seconds": round(wall, 1), "approval_wait_seconds": round(wait, 1),
            "agent_and_compute_seconds": round(wall - wait, 1),
            "compute_cost_note": "jobs ran on a local Docker runner; compute is reported in seconds, with no monetary rate applied",
            "global_budget": budget.summary(s),
        },
        "reproducibility": {"runner_image_ids": runner_images, "torch_versions": torch_versions,
                            "environment_fingerprint": (inv.pinned or {}).get("environment")},
        "unresolved_questions": (inv.diagnosis or {}).get("unresolved_questions", []),
    }


def _cell(v) -> str:
    """A table cell from a tool error, which may be a string or a structured {code, message} dict."""
    if not v:
        return ""
    if isinstance(v, dict):
        v = ": ".join(str(x) for x in (v.get("code"), v.get("message")) if x) or json.dumps(v, default=str)
    return str(v).replace("|", "\\|").replace("\n", " ")


def _md(d: dict) -> str:
    inv, cost = d["investigation"], d["cost"]
    L = [f"# SiliconOps investigation {inv['id']}", "",
         f"**Outcome: {(inv['outcome'] or inv['status']).upper()}** — {inv['outcome_reason'] or ''}", "",
         "## Request", "", f"> {inv['symptom']}", "",
         f"- Requested by `{inv['requester']}` for project `{inv['project']}`",
         f"- Known-good: `{inv['base']['ref']}` = `{inv['base']['commit'][:12]}` \"{inv['base']['subject']}\"",
         f"- Failing: `{inv['candidate']['ref']}` = `{inv['candidate']['commit'][:12]}` \"{inv['candidate']['subject']}\"",
         f"- Procedure `{d['procedure']['name']}` v{d['procedure']['version']} (sha256 `{(d['procedure']['sha256'] or '')[:12]}`); "
         f"model `{d['model']['id']}`; memory {'on' if inv['use_memory'] else 'off'}",
         f"- Permitted profiles: {', '.join(inv['permitted_profiles'])}; budgets: {inv['budget']}", ""]
    diag = d["diagnosis"]
    L += ["## Diagnosis (model-written, evidence-cited)", ""]
    if diag:
        L += [f"*{diag.get('outcome')} — confidence {diag.get('confidence')}*", "", diag.get("diagnosis", ""), ""]
        if diag.get("root_cause"):
            L += [f"**Root cause:** {diag['root_cause']}", ""]
        L += [f"Cited evidence: {', '.join(diag.get('evidence_ids', [])) or 'none'}", ""]
    else:
        L += ["No diagnosis was concluded.", ""]
    if d["hypotheses"]:
        L += ["### Hypotheses", "", "| id | status | statement | evidence |", "|---|---|---|---|"]
        L += [f"| {h['id']} | {h['status']} | {h['statement']} | {', '.join(h.get('evidence_ids', []))} |" for h in d["hypotheses"]]
        L += [""]
    L += ["## Measurements", "", "| job | role | profile | params | status | img/s | error | compute s | queue s |", "|---|---|---|---|---|---|---|---|---|"]
    for j in d["jobs"]:
        ips = f"{j['images_per_s']:.2f}" if j["images_per_s"] else ""
        L.append(f"| `{j['job_id']}` | {j['role']} | {j['profile']} | {j['params']} | {j['status']} | {ips} | {j['error'] or ''} | "
                 f"{round(j['compute_seconds'], 1) if j['compute_seconds'] else ''} | {j['queue_seconds'] or ''} |")
    L += [""]
    if d["comparisons"]:
        L += ["### Comparisons", ""] + [f"- **{c['id']}** {c['summary']}" for c in d["comparisons"]] + [""]
    L += ["## Patch and approval history", ""]
    if not d["proposals"]:
        L += ["No patch was proposed.", ""]
    for p in d["proposals"]:
        dec = p["decision"]
        L += [f"### {p['id']} — {p['status']}", "", f"- {p['summary']}", f"- Base `{p['base_commit'][:12]}`, diff sha256 `{p['diff_sha256']}`, "
              f"files: {', '.join(p['files'])}", f"- Rationale: {p['rationale']}", f"- Expected benefit: {p['expected_benefit']}",
              "- Decision: " + (f"**{dec['decision']}** by `{dec['by']}` at {dec['at']} ({dec['approval_id']})" + (f" — {dec['comment']}" if dec.get("comment") else "")
                                 if dec else "none"),
              f"- Applied as `{p['applied_commit']}`" if p["applied_commit"] else "- Not applied", "", "```diff", p["diff"].rstrip(), "```", ""]
    L += ["## Post-change verification", ""]
    if not d["verification"]:
        L += ["No verification was run.", ""]
    for v in d["verification"]:
        L += [f"**{'PASSED' if v['passed'] else 'FAILED'}** for `{v['proposal_id']}` — {v['rule']}", "",
              "| profile | passed | throughput patched/base | ratio | max abs error | within tolerance |", "|---|---|---|---|---|---|"]
        for c in v["checks"]:
            t, k = c.get("throughput") or {}, c.get("correctness") or {}
            L.append(f"| {c['profile']} | {c['passed']} | {t.get('patched', '')} / {t.get('baseline', '')} | {t.get('ratio', '')} | "
                     f"{k.get('max_abs_error', '')} | {k.get('within_tolerance', '')} |")
        L += [""]
    L += ["## Unresolved questions", ""] + ([f"- {q}" for q in d["unresolved_questions"]] or ["- none recorded"]) + [""]
    L += ["## Cost and usage", "",
          f"- Model: {cost['model_calls']} calls ({cost['model_call_attempts']} attempts), {cost['input_tokens']} input + "
          f"{cost['output_tokens']} output tokens, **${cost['model_cost_usd']:.4f}**"
          + (f" (prices: {cost['price_reference'].get('source')}, {cost['price_reference'].get('retrieved')})" if cost["price_reference"] else ""),
          f"- Tools: {cost['tool_calls']} calls, {cost['blocked_actions']} blocked by policy",
          f"- Compute: {cost['jobs']} jobs, {cost['compute_seconds']} s ({cost['compute_cost_note']})",
          f"- Time: {cost['wall_seconds']} s wall clock, of which {cost['approval_wait_seconds']} s waiting for a human decision",
          f"- Global model budget: ${cost['global_budget']['committed_usd']:.4f} of ${cost['global_budget']['cap_usd']:.2f} committed", ""]
    L += ["## Tool timeline", "", "| turn | action | status | evidence | seconds | error |", "|---|---|---|---|---|---|"]
    for t in d["timeline"]:
        L.append(f"| {t['turn']} | {t['tool'] or t['kind']} | {t['status']} | {', '.join(t['evidence'])} | {t['seconds'] or ''} | "
                 f"{_cell(t['error'])[:120]} |")
    L += ["", "## Evidence", "", "| id | kind | summary |", "|---|---|---|"]
    L += [f"| {e['id']} | {e['kind']} | {e['summary'][:220]} |" for e in d["evidence"]]
    r = d["reproducibility"]
    L += ["", "## Reproducibility", "", f"- Runner image(s): {', '.join(x[:19] for x in r['runner_image_ids'])}",
          f"- torch: {', '.join(r['torch_versions'])}", f"- Prompt+tool schema sha256: `{(d['model']['prompt_sha256'] or '')[:16]}`", ""]
    return "\n".join(L) + "\n"


def write_report(s: Session, inv_id: str) -> dict:
    d = collect(s, inv_id)
    inv = s.get(Investigation, inv_id)
    out = {}
    for ext, content, media in (("md", _md(d).encode(), "text/markdown"), ("json", json.dumps(d, indent=2, default=str).encode(), "application/json")):
        rel = f"{inv.project_id}/investigations/{inv.id}/report.{ext}"
        path = artifacts_root() / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        aid = f"art_{inv.id}_report_{ext}"
        art = s.get(Artifact, aid)
        if art is None:
            art = Artifact(id=aid, project_id=inv.project_id, investigation_id=inv.id, kind="report", path=rel,
                           sha256=sha256_bytes(content), size=len(content), media_type=media)
            s.add(art)
        else:
            art.sha256, art.size = sha256_bytes(content), len(content)
        out[f"report_{ext}"] = {"artifact_id": aid, "sha256": art.sha256}
    inv.report_artifact_id = f"art_{inv.id}_report_md"
    s.flush()
    return out
