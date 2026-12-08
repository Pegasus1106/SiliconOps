"""The bounded decision loop's two halves, each safe to retry:

decide(investigation, turn)
    Rebuild the working context from the database, reserve budget, ask the model for exactly
    one typed action, settle the cost and persist the decision. If a decision for this turn is
    already stored (the activity is being retried), it is returned without calling the model.

execute(investigation, action_key)
    Check the action against policy, then run the tool (through the MCP server by default).
    A stored outcome is returned as-is on retry; job submission is keyed by the action key,
    so a retry reconciles with the existing job instead of starting a second one.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from dataclasses import dataclass

from sqlalchemy import func, select

from siliconops import budget, runner
from siliconops.agent import context, policy
from siliconops.agent.skills import Skill, load_skills
from siliconops.common import emit, stable_json, utcnow
from siliconops.drills import crash_point
from siliconops.db.models import Action, Evidence, Investigation, Job, ModelCall
from siliconops.db.session import session_scope
from siliconops.llm.base import Provider, ProviderError, estimate_tokens
from siliconops.llm.pricing import Price, PriceMissing, price_for
from siliconops.settings import app_config
from siliconops.tools import REGISTRY, Principal, ToolContext, ToolError, run_tool
from siliconops.tools.base import record_evidence
from siliconops.tools.engineering import job_evidence_summary

AGENT_PRINCIPAL = Principal("siliconops-agent", {"agent"}, {"*"})

# Named scripted providers for tests and offline demos (registered by evals/tests, never by default).
SCRIPTS: dict[str, Provider] = {}


@dataclass
class DecisionRef:
    action_key: str
    turn: int
    kind: str          # tool_call | propose_patch | conclude | invalid | budget_exhausted | model_error
    tool: str | None = None
    detail: str | None = None


@dataclass
class ExecOutcome:
    action_key: str
    status: str        # done | duplicate | blocked | running | awaiting_approval
    job_id: str | None = None
    proposal_id: str | None = None
    terminal: bool = False


class TransientModelError(Exception):
    """Raised so Temporal retries the decision activity."""


def provider_for(inv: Investigation) -> Provider:
    name = (inv.pinned or {}).get("provider")
    if name and name.startswith("scripted:"):
        return SCRIPTS[name.split(":", 1)[1]]
    cfg = app_config().model
    if cfg.provider == "scripted":
        raise RuntimeError("scripted provider requested without a script name")
    from siliconops.llm.bedrock import BedrockProvider

    return BedrockProvider(cfg.model_id, cfg.region)


def _price(provider: Provider) -> Price:
    if provider.name == "scripted":
        return Price(provider.model_id, 0.0, 0.0, None, None, "scripted provider (no charge)", "n/a")
    return price_for(provider.model_id)


def skill_of(inv: Investigation) -> Skill:
    sk = load_skills()[inv.skill_name]
    if (inv.pinned or {}).get("skill_sha256") not in (None, sk.sha256):
        raise RuntimeError(f"procedure {sk.name} changed since the investigation started; refusing to continue with a different version")
    return sk


def tool_specs(skill: Skill, inv: Investigation | None = None) -> list[dict]:
    """Tools offered to the model: the procedure's allow-list, minus tools this investigation cannot use."""
    hidden = {"search_memory"} if inv is not None and not inv.use_memory else set()
    return [REGISTRY[t].spec() for t in skill.allowed_tools if t in REGISTRY and REGISTRY[t].model_facing and t not in hidden]


def model_calls_used(s, inv_id: str) -> int:
    return int(s.scalar(select(func.count()).select_from(ModelCall).where(
        ModelCall.investigation_id == inv_id, ModelCall.status.in_(["settled", "failed", "reserved"]))) or 0)


# ----------------------------------------------------------------------------- decide
def decide(investigation_id: str, turn: int) -> DecisionRef:
    key = f"{investigation_id}:{turn}"
    with session_scope() as s:
        existing = s.scalar(select(Action).where(Action.action_key == key))
        if existing:
            return DecisionRef(key, turn, existing.kind, existing.tool)
        inv = s.get(Investigation, investigation_id)
        if model_calls_used(s, inv.id) >= inv.budget["max_model_calls"]:
            return DecisionRef(key, turn, "budget_exhausted", detail=f"model-call budget ({inv.budget['max_model_calls']}) used")
        skill = skill_of(inv)
        system = context.system_prompt(inv, skill)
        messages = context.build_messages(s, inv)
        tools = tool_specs(skill, inv)
        provider = provider_for(inv)
        try:
            price = _price(provider)
        except PriceMissing as e:
            return DecisionRef(key, turn, "model_error", detail=str(e))
        max_out = app_config().model.max_output_tokens
        try:
            call = budget.reserve(s, price=price, provider=provider.name, investigation_id=inv.id, action_key=key,
                                  est_input_tokens=estimate_tokens(system, messages, tools), max_output_tokens=max_out,
                                  investigation_cap=inv.budget["max_model_cost_usd"])
        except budget.BudgetExceeded as e:
            emit(s, inv.id, "budget_exhausted", reason=str(e))
            return DecisionRef(key, turn, "budget_exhausted", detail=str(e))
        prompt_sha = hashlib.sha256(stable_json([system, tools]).encode()).hexdigest()
        call_id = call.id

    try:
        out = provider.converse(system=system, messages=messages, tools=tools, max_tokens=max_out,
                                temperature=app_config().model.temperature)
    except ProviderError as e:
        with session_scope() as s:
            budget.fail(s, call_id, str(e), e.billed_possible)
            emit(s, investigation_id, "model_error", error=str(e)[:300], retryable=e.retryable)
        if e.retryable:
            raise TransientModelError(str(e)) from e
        return DecisionRef(key, turn, "model_error", detail=str(e)[:500])

    crash_point("after_model_call", key)                     # model answered (and billed), decision not yet stored
    with session_scope() as s:
        mc = budget.settle(s, call_id, price, out.usage, out.latency_ms, out.stop_reason)
        first = out.tool_uses[0] if out.tool_uses else None
        kind = "invalid" if first is None else ("conclude" if first.name == "conclude" else
                                                "propose_patch" if first.name == "propose_patch" else "tool_call")
        inv = s.get(Investigation, investigation_id)
        pinned = dict(inv.pinned or {})
        pinned.setdefault("prompt_sha256", prompt_sha)
        inv.pinned = pinned
        s.add(Action(investigation_id=investigation_id, action_key=key, turn=turn, kind=kind, tool=first.name if first else None,
                     tool_use_id=first.tool_use_id if first else None, args=first.input if first else {},
                     assistant_text=out.text[:4000] or None, assistant_content=out.content, model_call_id=mc.id, status="decided"))
        emit(s, investigation_id, "decision", turn=turn, kind=kind, tool=first.name if first else None,
             args=first.input if first else None, note=out.text[:400] or None, tokens_in=out.usage.input_tokens,
             tokens_out=out.usage.output_tokens, cost_usd=round(mc.cost_usd, 6))
    return DecisionRef(key, turn, kind, first.name if first else None)


# ----------------------------------------------------------------------------- execute
def _transport() -> str:
    return os.environ.get("SILICONOPS_TOOL_TRANSPORT", "mcp")


def _call_via_mcp(investigation_id: str, project_id: str, tool: str, args: dict, idempotency_key: str) -> dict:
    from siliconops.adapters.mcp_client import call_tool

    return asyncio.run(call_tool(tool, {**args, "investigation_id": investigation_id, "project_id": project_id,
                                        "idempotency_key": idempotency_key}))


def _finish(s, a: Action, result: dict, status: str = "done") -> None:
    if isinstance(result, dict) and result.get("evidence_id"):
        ev = s.get(Evidence, f"{a.investigation_id}/{result['evidence_id']}")
        if ev:
            result = {**result, "_summary": ev.summary}
            a.evidence_ids = [result["evidence_id"]]
    a.result, a.status, a.completed_at = result, status, utcnow()


def execute(investigation_id: str, action_key: str) -> ExecOutcome:
    with session_scope() as s:
        a = s.scalar(select(Action).where(Action.action_key == action_key).with_for_update())
        if a.status in ("done", "blocked", "error"):     # replayed activity: report the recorded outcome
            status = "duplicate" if a.status == "done" and str((a.result or {}).get("note", "")).startswith("Identical ") else a.status
            return ExecOutcome(action_key, status, terminal=a.kind == "conclude" and a.status == "done")
        if a.status == "running":
            if a.kind == "propose_patch":
                return ExecOutcome(action_key, "awaiting_approval", proposal_id=(a.result or {}).get("proposal_id"))
            if (a.result or {}).get("job_id"):
                return ExecOutcome(action_key, "running", job_id=a.result["job_id"])
        inv = s.get(Investigation, investigation_id)
        if a.kind == "invalid":
            _finish(s, a, {"error": "no tool call in the response"})
            return ExecOutcome(action_key, "done")
        dup = policy.duplicate_of(s, inv, a)
        if dup is not None:
            _finish(s, a, {"note": f"Identical {a.tool} call already answered at turn {dup.turn}"
                                   + (f" as {dup.evidence_ids[0]}" if dup.evidence_ids else "")
                                   + "; it was not run again. Use that result and take the next step of the procedure. "
                                   "Consecutive turns without progress (repeated calls or no tool call) end the investigation "
                                   f"after {policy.MAX_TURNS_WITHOUT_PROGRESS}."})
            emit(s, inv.id, "duplicate_skipped", turn=a.turn, tool=a.tool, earlier_turn=dup.turn)
            return ExecOutcome(action_key, "duplicate")
        verdict = policy.check(s, inv, skill_of(inv), a.tool, a.args)
        a.policy = verdict.as_dict()
        if not verdict.allowed:
            _finish(s, a, {"error": "blocked by execution policy: " + "; ".join(verdict.reasons), "blocked": True}, "blocked")
            emit(s, inv.id, "action_blocked", turn=a.turn, tool=a.tool, reasons=verdict.reasons)
            return ExecOutcome(action_key, "blocked")
        a.status = "running"
        emit(s, inv.id, "tool_started", turn=a.turn, tool=a.tool)
        s.commit()
        tool, args, project_id = a.tool, dict(a.args), inv.project_id

    try:
        if _transport() == "mcp" and REGISTRY[tool].mcp:
            payload = _call_via_mcp(investigation_id, project_id, tool, args, action_key)
        else:
            with session_scope() as s:
                inv = s.get(Investigation, investigation_id)
                ctx = ToolContext(s, AGENT_PRINCIPAL, project_id, inv, idempotency_key=action_key)
                payload = run_tool(ctx, tool, args)
    except ToolError as e:
        payload = {"error": str(e)}
    except Exception as e:  # noqa: BLE001 - an unexpected tool failure is reported to the model, not fatal
        payload = {"error": f"tool failed: {type(e).__name__}: {str(e)[:400]}"}
    if payload.get("job_id"):
        crash_point("after_job_submit", action_key)          # job started, result not yet recorded

    with session_scope() as s:
        a = s.scalar(select(Action).where(Action.action_key == action_key).with_for_update())
        if payload.get("job_id") and not payload.get("error"):
            a.result = payload
            emit(s, investigation_id, "job_submitted", turn=a.turn, job_id=payload["job_id"], profile=args.get("profile"),
                 revision=payload.get("revision"))
            return ExecOutcome(action_key, "running", job_id=payload["job_id"])
        if a.kind == "propose_patch" and payload.get("proposal_id"):
            a.result = payload
            emit(s, investigation_id, "proposal_created", turn=a.turn, proposal_id=payload["proposal_id"],
                 diff_sha256=payload["diff_sha256"], files=payload["files"])
            return ExecOutcome(action_key, "awaiting_approval", proposal_id=payload["proposal_id"])
        _finish(s, a, payload)
        emit(s, investigation_id, "tool_finished", turn=a.turn, tool=tool, error=payload.get("error"),
             evidence_id=payload.get("evidence_id"), summary=(a.result or {}).get("_summary"))
        terminal = a.kind == "conclude" and not payload.get("error")
        return ExecOutcome(action_key, "done", terminal=terminal)


def finish_job_action(investigation_id: str, action_key: str) -> dict:
    """Turn a finished job into the action's result and a citable evidence record (idempotent)."""
    with session_scope() as s:
        a = s.scalar(select(Action).where(Action.action_key == action_key).with_for_update())
        if a.status == "done":
            return a.result
        job = s.get(Job, a.result["job_id"])
        inv = s.get(Investigation, investigation_id)
        summ = runner.summarize(job)
        ctx = ToolContext(s, AGENT_PRINCIPAL, inv.project_id, inv)
        eid = record_evidence(ctx, "job_result", job_evidence_summary(job, summ),
                              {"tool": "submit_validation", "job_id": job.id, "revision": job.revision, "artifacts": job.artifact_ids}, summ)
        _finish(s, a, {**summ, "evidence_id": eid})
        emit(s, investigation_id, "job_finished", turn=a.turn, job_id=job.id, status=job.status, evidence_id=eid,
             summary=job_evidence_summary(job, summ))
        return a.result


def set_followup(action_key: str, result_update: dict, followup: str | None, status: str = "done") -> None:
    """Record what happened to a proposal (decision, verification) as that action's tool result."""
    with session_scope() as s:
        a = s.scalar(select(Action).where(Action.action_key == action_key).with_for_update())
        res = dict(a.result or {})
        res.update(result_update)
        if followup:
            res["_followup"] = followup
        a.result, a.status, a.completed_at = res, status, utcnow()


def json_size(obj) -> int:
    return len(json.dumps(obj, default=str))
