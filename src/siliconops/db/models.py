"""PostgreSQL schema.

Every write that can be retried by Temporal has a stable key with a uniqueness constraint
(investigation idempotency key, action key, job key, proposal key, one decision per proposal),
so a retry reconciles with the existing row instead of creating a duplicate.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON, BigInteger, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text,
    UniqueConstraint, func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JSONType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


def _now() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class ApiUser(Base):
    __tablename__ = "api_users"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    token_sha256: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    roles: Mapped[list] = mapped_column(JSONType, nullable=False)          # requester | approver | memory_reviewer | admin
    projects: Mapped[list] = mapped_column(JSONType, nullable=False)       # project ids this user may access
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = _now()


class Investigation(Base):
    __tablename__ = "investigations"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    requester: Mapped[str] = mapped_column(String(64), nullable=False)
    symptom: Mapped[str] = mapped_column(Text, nullable=False)
    base_ref: Mapped[str] = mapped_column(String(200), nullable=False)
    candidate_ref: Mapped[str] = mapped_column(String(200), nullable=False)
    base_commit: Mapped[str] = mapped_column(String(40), nullable=False)
    candidate_commit: Mapped[str] = mapped_column(String(40), nullable=False)
    permitted_profiles: Mapped[list] = mapped_column(JSONType, nullable=False)
    budget: Mapped[dict] = mapped_column(JSONType, nullable=False)
    use_memory: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    outcome: Mapped[str | None] = mapped_column(String(32))               # resolved | failed | inconclusive | cancelled
    outcome_reason: Mapped[str | None] = mapped_column(Text)
    skill_name: Mapped[str | None] = mapped_column(String(80))
    skill_version: Mapped[str | None] = mapped_column(String(20))
    model_id: Mapped[str | None] = mapped_column(String(200))
    workflow_id: Mapped[str] = mapped_column(String(80), nullable=False)
    hypotheses: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    diagnosis: Mapped[dict | None] = mapped_column(JSONType)
    pinned: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)   # input hashes, runner image, skill hash
    report_artifact_id: Mapped[str | None] = mapped_column(String(40))
    created_at: Mapped[datetime] = _now()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (UniqueConstraint("project_id", "idempotency_key", name="uq_investigation_idempotency"),)


class Action(Base):
    """One model decision (tool request, proposal, conclusion) and its outcome."""
    __tablename__ = "actions"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    investigation_id: Mapped[str] = mapped_column(ForeignKey("investigations.id"), nullable=False, index=True)
    action_key: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)   # <investigation>:<turn>
    turn: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)          # tool_call | propose_patch | conclude | invalid | none
    tool: Mapped[str | None] = mapped_column(String(64))
    tool_use_id: Mapped[str | None] = mapped_column(String(80))
    args: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    assistant_text: Mapped[str | None] = mapped_column(Text)
    assistant_content: Mapped[list | None] = mapped_column(JSONType)       # exact model content blocks, for transcript replay
    model_call_id: Mapped[int | None] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="decided")  # decided | blocked | running | done | error
    policy: Mapped[dict | None] = mapped_column(JSONType)                  # gate verdict and reasons
    result: Mapped[dict | None] = mapped_column(JSONType)                  # compact result shown to the model
    evidence_ids: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    created_at: Mapped[datetime] = _now()
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (UniqueConstraint("investigation_id", "turn", name="uq_action_turn"),)


class ModelCall(Base):
    """Every attempted model call, reserved before it is made and settled afterwards."""
    __tablename__ = "model_calls"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    investigation_id: Mapped[str | None] = mapped_column(String(40), index=True)
    action_key: Mapped[str | None] = mapped_column(String(120))
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model_id: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)        # reserved | settled | failed | released
    reserved_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cache_read_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cache_write_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    stop_reason: Mapped[str | None] = mapped_column(String(32))
    price_ref: Mapped[dict | None] = mapped_column(JSONType)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _now()
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class BudgetAccount(Base):
    """Row-locked during reservation so concurrent workers cannot overspend the cap together."""
    __tablename__ = "budget_accounts"
    scope: Mapped[str] = mapped_column(String(40), primary_key=True)       # "global"
    cap_usd: Mapped[float] = mapped_column(Float, nullable=False)
    updated_at: Mapped[datetime] = _now()


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    job_key: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)     # <investigation>:<action/step>
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    investigation_id: Mapped[str | None] = mapped_column(String(40), index=True)
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="agent")   # agent | verification | mcp
    profile: Mapped[str] = mapped_column(String(64), nullable=False)
    revision: Mapped[str] = mapped_column(String(40), nullable=False)
    params: Mapped[dict] = mapped_column(JSONType, nullable=False)
    argv: Mapped[list] = mapped_column(JSONType, nullable=False)
    runner: Mapped[dict] = mapped_column(JSONType, nullable=False)         # backend, image digest, limits
    status: Mapped[str] = mapped_column(String(20), nullable=False)        # submitting | running | succeeded | failed | timed_out | cancelled | lost
    container: Mapped[str | None] = mapped_column(String(120))
    exit_code: Mapped[int | None] = mapped_column(Integer)
    result: Mapped[dict | None] = mapped_column(JSONType)                  # parsed results.json (bounded)
    artifact_ids: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    submit_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    submitted_at: Mapped[datetime] = _now()
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    compute_seconds: Mapped[float | None] = mapped_column(Float)


class Artifact(Base):
    __tablename__ = "artifacts"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    investigation_id: Mapped[str | None] = mapped_column(String(40), index=True)
    kind: Mapped[str] = mapped_column(String(40), nullable=False)          # job_results | job_log | logits | diff | report | patch
    path: Mapped[str] = mapped_column(Text, nullable=False)                # relative to var/artifacts
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    media_type: Mapped[str] = mapped_column(String(80), nullable=False)
    created_at: Mapped[datetime] = _now()


class Evidence(Base):
    """A citable fact produced by a tool. Diagnoses must cite these IDs."""
    __tablename__ = "evidence"
    id: Mapped[str] = mapped_column(String(48), primary_key=True)          # <investigation>/E<n>
    investigation_id: Mapped[str] = mapped_column(ForeignKey("investigations.id"), nullable=False, index=True)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(String(40), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[dict] = mapped_column(JSONType, nullable=False)        # {tool, job_id, artifact_id, commit, path...}
    data: Mapped[dict] = mapped_column(JSONType, nullable=False)
    created_at: Mapped[datetime] = _now()
    __table_args__ = (UniqueConstraint("investigation_id", "seq", name="uq_evidence_seq"),)


class PatchProposal(Base):
    __tablename__ = "patch_proposals"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    proposal_key: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    investigation_id: Mapped[str] = mapped_column(ForeignKey("investigations.id"), nullable=False, index=True)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    base_commit: Mapped[str] = mapped_column(String(40), nullable=False)
    diff: Mapped[str] = mapped_column(Text, nullable=False)
    diff_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    files: Mapped[list] = mapped_column(JSONType, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    expected_benefit: Mapped[str] = mapped_column(Text, nullable=False)
    verification_profiles: Mapped[list] = mapped_column(JSONType, nullable=False)
    evidence_ids: Mapped[list] = mapped_column(JSONType, nullable=False)
    memory_ids: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")  # pending | approved | rejected | expired | applied | superseded
    applied_commit: Mapped[str | None] = mapped_column(String(40))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = _now()


class Approval(Base):
    """A human decision bound to one proposal's exact diff hash and base commit."""
    __tablename__ = "approvals"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    proposal_id: Mapped[str] = mapped_column(ForeignKey("patch_proposals.id"), unique=True, nullable=False)
    investigation_id: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    decision: Mapped[str] = mapped_column(String(12), nullable=False)       # approve | reject
    decider: Mapped[str] = mapped_column(String(64), nullable=False)
    diff_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    base_commit: Mapped[str] = mapped_column(String(40), nullable=False)
    comment: Mapped[str | None] = mapped_column(Text)
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _now()
    __table_args__ = (CheckConstraint("decision in ('approve','reject')", name="ck_approval_decision"),)


class Memory(Base):
    __tablename__ = "memories"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    incident_family: Mapped[str] = mapped_column(String(64), nullable=False)
    symptoms: Mapped[str] = mapped_column(Text, nullable=False)
    environment: Mapped[dict] = mapped_column(JSONType, nullable=False)    # fingerprint used for compatibility checks
    source_commit: Mapped[str] = mapped_column(String(40), nullable=False)
    verified_cause: Mapped[str] = mapped_column(Text, nullable=False)
    resolution: Mapped[str] = mapped_column(Text, nullable=False)
    resolution_diff: Mapped[str | None] = mapped_column(Text)
    evidence: Mapped[list] = mapped_column(JSONType, nullable=False)        # evidence ids + summaries from the source investigation
    source_investigation_id: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="candidate")  # candidate | approved | rejected | superseded | expired
    reviewer: Mapped[str | None] = mapped_column(String(64))
    review_comment: Mapped[str | None] = mapped_column(Text)
    supersedes_id: Mapped[str | None] = mapped_column(String(40))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    search: Mapped[str | None] = mapped_column(TSVECTOR)                   # maintained by a trigger
    created_at: Mapped[datetime] = _now()
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (Index("ix_memories_search", "search", postgresql_using="gin"),)


class Event(Base):
    """Durable progress events; the id is the SSE event id clients resume from."""
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    investigation_id: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    type: Mapped[str] = mapped_column(String(48), nullable=False)
    data: Mapped[dict] = mapped_column(JSONType, nullable=False)
    created_at: Mapped[datetime] = _now()
