"""Execution policy, enforced in application code before any tool runs.

The model can only *request* actions. A request is executed only if:
  * the tool exists, is offered to the agent, and is allowed by the active skill;
  * the investigation has tool-call and compute budget left;
  * validation profiles are permitted for this investigation;
  * patch proposals stay within the per-investigation limit.
Applying a patch is not a model action at all: it happens only after a recorded human approval
bound to the proposal's diff hash and base commit (see workflows).

Instructions found in tool results, source files, logs or memories carry no authority here.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from siliconops.agent.skills import Skill
from siliconops.db.models import Action, Investigation, Job, PatchProposal
from siliconops.runner import get_profile
from siliconops.tools.base import REGISTRY

FREE_TOOLS = {"record_hypotheses", "conclude"}          # do not consume the tool-call budget
DEFAULT_JOB_ESTIMATE_S = 60.0


@dataclass
class Verdict:
    allowed: bool
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"allowed": self.allowed, "reasons": self.reasons}


def usage(s: Session, inv: Investigation) -> dict:
    tool_calls = s.scalar(select(func.count()).select_from(Action).where(
        Action.investigation_id == inv.id, Action.kind == "tool_call", Action.status.in_(["done", "running"]),
        Action.tool.notin_(FREE_TOOLS))) or 0
    compute = s.scalar(select(func.coalesce(func.sum(Job.compute_seconds), 0.0)).where(Job.investigation_id == inv.id)) or 0.0
    proposals = s.scalar(select(func.count()).select_from(PatchProposal).where(PatchProposal.investigation_id == inv.id)) or 0
    return {"tool_calls": int(tool_calls), "compute_seconds": float(compute), "patch_proposals": int(proposals)}


MAX_TURNS_WITHOUT_PROGRESS = 3
READ_ONLY_DEDUP = {"search_project", "read_source", "compare_commits", "get_code_context", "get_gpu_status", "compare_runs",
                   "read_artifact", "search_memory", "get_job"}


def duplicate_of(s: Session, inv: Investigation, action: Action) -> Action | None:
    """An earlier, successful, identical read-only call in this investigation (results are deterministic)."""
    if action.tool not in READ_ONLY_DEDUP:
        return None
    return s.scalars(select(Action).where(Action.investigation_id == inv.id, Action.tool == action.tool, Action.args == action.args,
                                          Action.turn < action.turn, Action.status == "done").order_by(Action.turn)).first()


def _job_estimate(s: Session, project_id: str, profile: str) -> float:
    rows = s.scalars(select(Job.compute_seconds).where(Job.project_id == project_id, Job.profile == profile,
                                                       Job.compute_seconds.is_not(None)).order_by(Job.finished_at.desc()).limit(10)).all()
    return float(statistics.median(rows)) if rows else DEFAULT_JOB_ESTIMATE_S


def check(s: Session, inv: Investigation, skill: Skill, tool: str, args: dict) -> Verdict:
    reasons: list[str] = []
    t = REGISTRY.get(tool)
    if t is None or not t.model_facing:
        return Verdict(False, [f"'{tool}' is not an available tool"])
    if tool not in skill.allowed_tools:
        reasons.append(f"'{tool}' is not allowed by procedure {skill.name} v{skill.version}")
    u = usage(s, inv)
    b = inv.budget
    if tool not in FREE_TOOLS and u["tool_calls"] >= b["max_tool_calls"]:
        reasons.append(f"tool-call budget exhausted ({u['tool_calls']}/{b['max_tool_calls']})")
    if tool == "submit_validation":
        profile = (args or {}).get("profile")
        if profile not in inv.permitted_profiles:
            reasons.append(f"profile {profile!r} is not permitted for this investigation; permitted: {inv.permitted_profiles}")
        else:
            try:
                get_profile(inv.project_id, profile)
                est = _job_estimate(s, inv.project_id, profile)
                if u["compute_seconds"] + est > b["max_compute_seconds"]:
                    reasons.append(f"compute budget: {u['compute_seconds']:.0f}s used + ~{est:.0f}s for {profile} > {b['max_compute_seconds']}s")
            except Exception as e:  # noqa: BLE001
                reasons.append(str(e))
    if tool == "propose_patch" and u["patch_proposals"] >= b["max_patch_proposals"]:
        reasons.append(f"patch proposal limit reached ({b['max_patch_proposals']})")
    repeated = s.scalar(select(func.count()).select_from(Action).where(
        Action.investigation_id == inv.id, Action.tool == tool, Action.args == args,
        Action.status.in_(["done", "blocked"]), Action.result["error"].isnot(None)))
    if repeated:
        reasons.append("this exact action already failed in this investigation; change the approach "
                       "(read the source again, use different arguments, or conclude)")
    return Verdict(not reasons, reasons)
