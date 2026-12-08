"""Temporal activities. Every side effect lives here, and every one is idempotent by a stable key."""
from __future__ import annotations

import contextvars
import threading
import time
from contextlib import contextmanager

from sqlalchemy import select
from temporalio import activity
from temporalio.exceptions import ApplicationError

from siliconops import runner, services
from siliconops.agent import loop
from siliconops.agent.skills import load_skills
from siliconops.common import emit
from siliconops.db.models import Action, Investigation, Job, PatchProposal
from siliconops.db.session import session_scope
from siliconops.memory import environment_fingerprint
from siliconops.settings import app_config
from siliconops.tools import ToolContext, ToolError, run_tool
from siliconops.workflows.types import (
    ApplyIn, DecideIn, EvaluateIn, ExecIn, FinalizeIn, FollowupIn, PrepareOut, RecordDecisionIn, StartIn, StatusIn, VerifyJobIn,
)


@contextmanager
def heartbeating(interval_s: float = 5.0):
    """Heartbeat from a background thread while a long call (model, MCP tool) runs, so a crashed
    worker is detected within the heartbeat timeout instead of the full start-to-close timeout."""
    stop = threading.Event()
    ctx = contextvars.copy_context()

    def beat() -> None:
        while not stop.wait(interval_s):
            try:
                ctx.run(activity.heartbeat)
            except Exception:  # noqa: BLE001 - heartbeat failures must not kill the call
                return

    t = threading.Thread(target=beat, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=2)


@activity.defn
def prepare_investigation(inp: StartIn) -> PrepareOut:
    with session_scope() as s:
        inv = s.get(Investigation, inp.investigation_id, with_for_update=True)
        pinned = dict(inv.pinned or {})
        if "environment" not in pinned:
            rcfg = app_config().project(inv.project_id).runner
            pinned["environment"] = environment_fingerprint(inv.project_id, runner._image_id(rcfg.image))
            pinned["skill_sha256"] = load_skills()[inv.skill_name].sha256
            inv.pinned = pinned
            if inv.status == "queued":
                inv.status = "collecting"
            emit(s, inv.id, "status", status="collecting", environment=pinned["environment"])
            s.flush()
        if inv.use_memory and "memory_preload" not in pinned:
            ctx = ToolContext(s, loop.AGENT_PRINCIPAL, inv.project_id, inv)
            try:
                res = run_tool(ctx, "search_memory", {"query": inv.symptom[:300]})
                pinned["memory_preload"] = {"evidence_id": res.get("evidence_id"), "applicable": len(res["applicable"]),
                                            "not_applicable": len(res["not_applicable"])}
            except ToolError as e:
                pinned["memory_preload"] = {"evidence_id": None, "applicable": 0, "not_applicable": 0, "error": str(e)}
            inv.pinned = dict(pinned)
            emit(s, inv.id, "memory_retrieved", **pinned["memory_preload"])
        a = app_config().agent
        from siliconops.agent.policy import MAX_TURNS_WITHOUT_PROGRESS

        return PrepareOut(a.max_turns, a.approval_timeout_s, inv.requester, a.require_distinct_approver, MAX_TURNS_WITHOUT_PROGRESS)


@activity.defn
def set_status(inp: StatusIn) -> None:
    with session_scope() as s:
        inv = s.get(Investigation, inp.investigation_id, with_for_update=True)
        if inv.outcome is None and inv.status != inp.status:
            inv.status = inp.status
            emit(s, inv.id, "status", status=inp.status, detail=inp.detail)


@activity.defn
def decide(inp: DecideIn) -> loop.DecisionRef:
    try:
        with heartbeating():
            return loop.decide(inp.investigation_id, inp.turn)
    except loop.TransientModelError as e:
        raise ApplicationError(str(e), type="TransientModelError") from e


@activity.defn
def execute(inp: ExecIn) -> loop.ExecOutcome:
    with heartbeating():
        return loop.execute(inp.investigation_id, inp.action_key)


@activity.defn
def wait_job(job_id: str) -> str:
    """Poll a job until it finishes. Heartbeats let a restarted worker take over the same job."""
    try:
        while True:
            if activity.is_cancelled():
                raise ApplicationError("job wait cancelled", type="Cancelled", non_retryable=True)
            with session_scope() as s:
                job = runner.poll(s, job_id)
                status = job.status
            activity.heartbeat(status)
            if status in runner.TERMINAL:
                return status
            time.sleep(2)
    except BaseException:
        if activity.is_cancelled():          # cancelled while waiting: stop the job, not just the wait
            with session_scope() as s:
                runner.cancel(s, job_id)
        raise


@activity.defn
def proposal_info(inp: ExecIn) -> dict:
    """The exact proposal (id, diff hash, base commit) a decision must match."""
    with session_scope() as s:
        a = s.scalar(select(Action).where(Action.action_key == inp.action_key))
        p = s.get(PatchProposal, a.result["proposal_id"])
        return {"proposal_id": p.id, "diff_sha256": p.diff_sha256, "base_commit": p.base_commit, "files": p.files}


@activity.defn
def finish_job_action(inp: ExecIn) -> dict:
    return loop.finish_job_action(inp.investigation_id, inp.action_key)


@activity.defn
def record_decision(inp: RecordDecisionIn) -> dict:
    d = inp.decision
    with session_scope() as s:
        try:
            return services.record_decision(s, investigation_id=inp.investigation_id, proposal_id=d.proposal_id, diff_sha256=d.diff_sha256,
                                            base_commit=d.base_commit, decision=d.decision, decider=d.decider, comment=d.comment)
        except services.DecisionError as e:
            raise ApplicationError(str(e), type="DecisionError", non_retryable=True) from e


@activity.defn
def expire_proposal(inp: ApplyIn) -> None:
    with session_scope() as s:
        services.expire_proposal(s, inp.proposal_id)


@activity.defn
def apply_patch(inp: ApplyIn) -> dict:
    with session_scope() as s:
        try:
            return services.apply_approved_patch(s, inp.investigation_id, inp.proposal_id, inp.approval_id)
        except ToolError as e:
            raise ApplicationError(str(e), type="ApplyRefused", non_retryable=True) from e


@activity.defn
def verification_plan(inp: ApplyIn) -> list[VerifyJobIn]:
    with session_scope() as s:
        return [VerifyJobIn(inp.investigation_id, v.key, v.role, v.profile, v.revision, v.params)
                for v in services.verification_plan(s, inp.investigation_id, inp.proposal_id)]


@activity.defn
def submit_verification_job(inp: VerifyJobIn) -> str:
    with heartbeating(), session_scope() as s:
        jid = services.submit_verification_job(s, inp.investigation_id, services.VerifyJob(inp.key, inp.role, inp.profile, inp.revision, inp.params))
        emit(s, inp.investigation_id, "verification_job", job_id=jid, role=inp.role, profile=inp.profile, revision=inp.revision)
        return jid


@activity.defn
def evaluate_verification(inp: EvaluateIn) -> dict:
    with session_scope() as s:
        return services.evaluate_verification(s, inp.investigation_id, inp.proposal_id, inp.pairs)


@activity.defn
def set_followup(inp: FollowupIn) -> None:
    loop.set_followup(inp.action_key, inp.update, inp.followup)


@activity.defn
def cancel_jobs(inp: StartIn) -> list[str]:
    cancelled = []
    with session_scope() as s:
        jobs = s.scalars(select(Job).where(Job.investigation_id == inp.investigation_id, Job.status.in_(["submitting", "running"]))).all()
        ids = [j.id for j in jobs]
    for jid in ids:
        with session_scope() as s:
            runner.cancel(s, jid)
            cancelled.append(jid)
    with session_scope() as s:
        emit(s, inp.investigation_id, "jobs_cancelled", job_ids=cancelled)
    return cancelled


@activity.defn
def finalize(inp: FinalizeIn) -> dict:
    with session_scope() as s:
        return services.finalize(s, inp.investigation_id, inp.reason, inp.cancelled)


ALL = [prepare_investigation, set_status, decide, execute, wait_job, proposal_info, finish_job_action, record_decision, expire_proposal,
       apply_patch, verification_plan, submit_verification_job, evaluate_verification, set_followup, cancel_jobs, finalize]
