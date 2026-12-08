"""Reviewed long-term project memory.

Lifecycle: candidate (created only after a verified resolution) -> approved | rejected by a
human reviewer -> later superseded or expired. Only approved, unexpired, same-project memories
are ever retrieved, and every retrieval is checked against the current situation:

  * environment: the runner image, resource limits and frozen tolerance must match the
    environment the resolution was verified in;
  * code: if the memory carries a patch, it must still apply to the revision under
    investigation (`git apply --check`), otherwise the old fix cannot be reused as-is.

Incompatible memories are returned separately with reasons, so the agent knows they exist
but is told not to apply them.
"""
from __future__ import annotations

from datetime import timedelta

from sqlalchemy import Text, cast, func, select, text
from sqlalchemy.orm import Session

from siliconops.common import new_id, utcnow
from siliconops.db.models import Memory
from siliconops.repos import RepoError, repo_for
from siliconops.settings import app_config

MEMORY_TTL = timedelta(days=90)


def environment_fingerprint(project_id: str, runner_image_id: str) -> dict:
    p = app_config().project(project_id)
    return {"runner_image_id": runner_image_id, "cpus": p.runner.cpus, "memory_mb": p.runner.memory_mb,
            "tolerance": {"atol": p.correctness.atol, "rtol": p.correctness.rtol}}


def compatibility(mem: Memory, env_now: dict, candidate_commit: str | None) -> tuple[bool, list[str]]:
    reasons = []
    for k, v in mem.environment.items():
        if env_now.get(k) != v:
            reasons.append(f"environment changed: {k} was {str(v)[:24]!r}, now {str(env_now.get(k))[:24]!r}")
    if mem.resolution_diff and candidate_commit:
        try:
            repo_for(mem.project_id).check_patch(candidate_commit, mem.resolution_diff)
        except RepoError as e:
            reasons.append(f"the recorded patch no longer applies to {candidate_commit[:12]}: {str(e)[:160]}")
    return (not reasons), reasons


def search(s: Session, project_id: str, query: str, env_now: dict, candidate_commit: str | None, limit: int = 5) -> dict:
    now = utcnow()
    # Match on any query term, ranked by relevance. An all-terms (AND) query misses the same incident described in
    # different words ("throughput is lower" vs "throughput dropped"); applicability is decided by compatibility() below.
    q = func.to_tsquery("english", func.replace(cast(func.plainto_tsquery("english", query), Text), "&", "|"))
    rows = s.execute(
        select(Memory, func.ts_rank(Memory.search, q).label("rank"))
        .where(Memory.project_id == project_id, Memory.status == "approved", Memory.expires_at > now, Memory.search.op("@@")(q))
        .order_by(text("rank DESC")).limit(limit)
    ).all()
    applicable, not_applicable = [], []
    for mem, rank in rows:
        ok, reasons = compatibility(mem, env_now, candidate_commit)
        item = {"memory_id": mem.id, "incident_family": mem.incident_family, "symptoms": mem.symptoms,
                "verified_cause": mem.verified_cause, "resolution": mem.resolution, "source_commit": mem.source_commit,
                "source_investigation": mem.source_investigation_id, "reviewer": mem.reviewer,
                "evidence": mem.evidence[:6], "relevance": round(float(rank), 4)}
        if ok:
            item["resolution_diff"] = mem.resolution_diff
            applicable.append(item)
        else:
            item["not_applicable_because"] = reasons
            not_applicable.append(item)
    return {"applicable": applicable, "not_applicable": not_applicable,
            "note": "Memories are prior human-reviewed findings. Verify them against this investigation's own evidence before relying on them."}


def create_candidate(s: Session, *, project_id: str, investigation_id: str, incident_family: str, symptoms: str, environment: dict,
                     source_commit: str, verified_cause: str, resolution: str, resolution_diff: str | None, evidence: list[dict]) -> Memory:
    existing = s.scalar(select(Memory).where(Memory.source_investigation_id == investigation_id))
    if existing:
        return existing
    m = Memory(id=new_id("mem"), project_id=project_id, incident_family=incident_family, symptoms=symptoms, environment=environment,
               source_commit=source_commit, verified_cause=verified_cause, resolution=resolution, resolution_diff=resolution_diff,
               evidence=evidence, source_investigation_id=investigation_id, status="candidate", expires_at=utcnow() + MEMORY_TTL)
    s.add(m)
    s.flush()
    return m


class ReviewError(Exception):
    pass


TRANSITIONS = {"candidate": {"approve": "approved", "reject": "rejected"},
               "approved": {"supersede": "superseded", "expire": "expired"}}


def review(s: Session, memory_id: str, action: str, reviewer: str, comment: str | None, supersedes_id: str | None = None) -> Memory:
    m = s.get(Memory, memory_id, with_for_update=True)
    if m is None:
        raise ReviewError("unknown memory")
    nxt = TRANSITIONS.get(m.status, {}).get(action)
    if nxt is None:
        raise ReviewError(f"cannot {action} a memory in state {m.status}")
    m.status, m.reviewer, m.review_comment, m.reviewed_at = nxt, reviewer, comment, utcnow()
    if action == "approve" and supersedes_id:
        old = s.get(Memory, supersedes_id, with_for_update=True)
        if old is None or old.project_id != m.project_id or old.status != "approved":
            raise ReviewError("supersedes_id must be an approved memory in the same project")
        old.status, old.reviewed_at = "superseded", utcnow()
        m.supersedes_id = supersedes_id
    s.flush()
    return m
