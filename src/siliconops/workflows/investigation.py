"""Durable investigation workflow (deterministic; all side effects run in activities).

    queued -> collecting -> diagnosing <-> running_job -> awaiting_approval -> verifying -> completed
                                                                                        -> failed
                                       (any stage) -> inconclusive | cancelled

Human decisions arrive as a Workflow Update, validated against the pending proposal's id,
diff hash and base commit, so a stale or mismatched approval is rejected before it is recorded.
"""
from __future__ import annotations

import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, is_cancelled_exception

with workflow.unsafe.imports_passed_through():
    from siliconops.workflows import activities as A
    from siliconops.workflows.types import (
        ApplyIn, DecideIn, DecisionIn, EvaluateIn, ExecIn, FinalizeIn, FollowupIn, RecordDecisionIn, StartIn, StatusIn,
    )

DB = dict(start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=10, initial_interval=timedelta(seconds=1)))
MODEL = dict(start_to_close_timeout=timedelta(seconds=240), heartbeat_timeout=timedelta(seconds=20),
             retry_policy=RetryPolicy(maximum_attempts=4, initial_interval=timedelta(seconds=5), backoff_coefficient=2.0))
TOOL = dict(start_to_close_timeout=timedelta(seconds=600), heartbeat_timeout=timedelta(seconds=20), retry_policy=RetryPolicy(maximum_attempts=5, initial_interval=timedelta(seconds=2)))
WAIT = dict(start_to_close_timeout=timedelta(hours=1), heartbeat_timeout=timedelta(seconds=30),
            retry_policy=RetryPolicy(maximum_attempts=20, initial_interval=timedelta(seconds=2)))


@workflow.defn(name="Investigation")
class InvestigationWorkflow:
    def __init__(self) -> None:
        self.status = "queued"
        self.pending: dict | None = None
        self.decision: DecisionIn | None = None
        self.requester = ""
        self.distinct_approver = False
        self.turn = 0

    # ------------------------------------------------------------------ human decisions
    @workflow.update
    async def submit_decision(self, d: DecisionIn) -> str:
        self.decision = d
        return "accepted"

    @submit_decision.validator
    def _validate_decision(self, d: DecisionIn) -> None:
        p = self.pending
        if p is None:
            raise ValueError("no proposal is awaiting a decision")
        if d.proposal_id != p["proposal_id"]:
            raise ValueError(f"decision is for {d.proposal_id}, but {p['proposal_id']} is under review")
        if d.diff_sha256 != p["diff_sha256"] or d.base_commit != p["base_commit"]:
            raise ValueError("decision does not match the exact diff and base commit under review")
        if d.decision not in ("approve", "reject"):
            raise ValueError("decision must be approve or reject")
        if self.decision is not None:
            raise ValueError("a decision has already been submitted")
        if self.distinct_approver and d.decider == self.requester and d.decision == "approve":
            raise ValueError("the requester cannot approve their own investigation's patch")

    @workflow.query
    def state(self) -> dict:
        return {"status": self.status, "turn": self.turn, "pending_proposal": self.pending}

    # ------------------------------------------------------------------ helpers
    async def _status(self, inv: str, status: str, detail: str | None = None) -> None:
        self.status = status
        await workflow.execute_activity(A.set_status, StatusIn(inv, status, detail), **DB)

    async def _run_job(self, inv: str, job_id: str) -> str:
        return await workflow.execute_activity(A.wait_job, job_id, **WAIT)

    async def _approval_and_verify(self, inv: str, action_key: str, proposal: dict, timeout_s: int) -> None:
        self.pending = proposal
        self.decision = None
        await self._status(inv, "awaiting_approval", proposal["proposal_id"])
        try:
            await workflow.wait_condition(lambda: self.decision is not None, timeout=timedelta(seconds=timeout_s))
        except asyncio.TimeoutError:
            self.pending = None
            await workflow.execute_activity(A.expire_proposal, ApplyIn(inv, proposal["proposal_id"], ""), **DB)
            await workflow.execute_activity(A.set_followup, FollowupIn(action_key, {"decision": "expired"},
                                            "No reviewer decided within the approval window; the proposal expired."), **DB)
            return
        d, self.decision, self.pending = self.decision, None, None
        try:
            rec = await workflow.execute_activity(A.record_decision, RecordDecisionIn(inv, d), **DB)
        except ActivityError as e:
            await workflow.execute_activity(A.set_followup, FollowupIn(action_key, {"decision": "invalid", "error": str(e.cause)},
                                            "The decision could not be recorded; the proposal remains unapproved."), **DB)
            return
        if d.decision == "reject":
            await workflow.execute_activity(A.set_followup, FollowupIn(
                action_key, {"decision": "rejected", "by": d.decider, "comment": d.comment},
                f"The reviewer rejected this proposal{': ' + d.comment if d.comment else ''}. Reconsider the diagnosis or "
                "propose a different fix, or conclude."), **DB)
            await self._status(inv, "diagnosing")
            return
        applied = await workflow.execute_activity(A.apply_patch, ApplyIn(inv, proposal["proposal_id"], rec["approval_id"]), **DB)
        await self._status(inv, "verifying", applied["patched_commit"])
        plan = await workflow.execute_activity(A.verification_plan, ApplyIn(inv, proposal["proposal_id"], rec["approval_id"]), **DB)
        job_ids = {}
        for vj in plan:
            job_ids[vj.key] = await workflow.execute_activity(A.submit_verification_job, vj, **TOOL)
        for jid in job_ids.values():
            await self._run_job(inv, jid)
        pairs = []
        for profile in sorted({vj.profile for vj in plan}):
            patched = next(job_ids[v.key] for v in plan if v.profile == profile and v.role == "patched")
            base = next(job_ids[v.key] for v in plan if v.profile == profile and v.role == "baseline")
            pairs.append({"profile": profile, "patched_job_id": patched, "baseline_job_id": base})
        result = await workflow.execute_activity(A.evaluate_verification, EvaluateIn(inv, proposal["proposal_id"], pairs), **DB)
        verdict = "passed" if result["passed"] else "FAILED"
        await workflow.execute_activity(A.set_followup, FollowupIn(
            action_key, {"decision": "approved", "approval_id": rec["approval_id"], "patched_commit": applied["patched_commit"],
                         "verification": result},
            f"The reviewer approved the patch. It was applied as {applied['patched_commit'][:12]} and verification {verdict} "
            f"[{result['evidence_id']}]. Now call conclude with the final diagnosis, the evidence ids, and any unresolved questions"
            + ("." if result["passed"] else ", or propose a different fix if budget allows.")), **DB)
        await self._status(inv, "diagnosing")

    # ------------------------------------------------------------------ main loop
    @workflow.run
    async def run(self, inp: StartIn) -> dict:
        inv = inp.investigation_id
        reason: str | None = None
        cancelled = False
        try:
            prep = await workflow.execute_activity(A.prepare_investigation, inp, **DB)
            self.requester, self.distinct_approver = prep.requester, prep.require_distinct_approver
            await self._status(inv, "diagnosing")
            stalled = 0                      # consecutive turns with no tool call or only a repeated identical call
            for turn in range(prep.max_turns):
                self.turn = turn
                ref = await workflow.execute_activity(A.decide, DecideIn(inv, turn), **MODEL)
                if ref.kind in ("budget_exhausted", "model_error"):
                    reason = f"{ref.kind}: {ref.detail}"
                    break
                out = await workflow.execute_activity(A.execute, ExecIn(inv, ref.action_key), **TOOL)
                stalled = stalled + 1 if ref.kind == "invalid" or out.status == "duplicate" else 0
                if stalled >= prep.max_turns_without_progress:
                    reason = f"no progress in {stalled} consecutive turns (no tool call or a repeated identical call)"
                    break
                if out.job_id:
                    await self._status(inv, "running_job", out.job_id)
                    await self._run_job(inv, out.job_id)
                    await workflow.execute_activity(A.finish_job_action, ExecIn(inv, ref.action_key), **DB)
                    await self._status(inv, "diagnosing")
                elif out.proposal_id:
                    proposal = await workflow.execute_activity(A.proposal_info, ExecIn(inv, ref.action_key), **DB)
                    await self._approval_and_verify(inv, ref.action_key, proposal, prep.approval_timeout_s)
                elif out.terminal:
                    reason = "agent concluded"
                    break
            else:
                reason = f"turn limit ({prep.max_turns}) reached"
        except (asyncio.CancelledError, ActivityError) as e:
            # Workflow cancellation reaches us either directly or as a cancelled activity.
            if isinstance(e, asyncio.CancelledError) or is_cancelled_exception(e):
                cancelled = True
                reason = "cancelled by request"
                await workflow.execute_activity(A.cancel_jobs, inp, **DB)
            else:
                reason = f"workflow error: {e.cause}" if e.cause else f"workflow error: {e}"
        self.status = "finalizing"
        result = await workflow.execute_activity(A.finalize, FinalizeIn(inv, reason, cancelled), **DB)
        self.status = result["outcome"]
        return result

