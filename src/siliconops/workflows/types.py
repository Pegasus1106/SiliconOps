"""Dataclasses passed between the workflow and its activities (Temporal's default JSON converter)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StartIn:
    investigation_id: str


@dataclass
class PrepareOut:
    max_turns: int
    approval_timeout_s: int
    requester: str
    require_distinct_approver: bool
    max_turns_without_progress: int = 3


@dataclass
class DecideIn:
    investigation_id: str
    turn: int


@dataclass
class ExecIn:
    investigation_id: str
    action_key: str


@dataclass
class DecisionIn:
    proposal_id: str
    diff_sha256: str
    base_commit: str
    decision: str            # approve | reject
    decider: str
    comment: str | None = None


@dataclass
class RecordDecisionIn:
    investigation_id: str
    decision: DecisionIn


@dataclass
class ApplyIn:
    investigation_id: str
    proposal_id: str
    approval_id: str


@dataclass
class VerifyJobIn:
    investigation_id: str
    key: str
    role: str
    profile: str
    revision: str
    params: dict


@dataclass
class EvaluateIn:
    investigation_id: str
    proposal_id: str
    pairs: list[dict] = field(default_factory=list)


@dataclass
class FollowupIn:
    action_key: str
    update: dict
    followup: str | None = None


@dataclass
class FinalizeIn:
    investigation_id: str
    reason: str | None
    cancelled: bool = False


@dataclass
class StatusIn:
    investigation_id: str
    status: str
    detail: str | None = None
