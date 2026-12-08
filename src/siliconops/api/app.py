"""SiliconOps HTTP API.

    uvicorn siliconops.api.app:app --host 127.0.0.1 --port 8080

Bearer tokens map to users (stored as SHA-256 hashes) with roles and project scopes. Every
read and write checks the caller's project access, including event streams and reports.
Repositories are named by project and ref; the API never accepts paths, URLs, commands or images.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from temporalio.client import Client, WorkflowUpdateFailedError
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError

from siliconops import budget, memory
from siliconops.agent.skills import select_skill
from siliconops.common import artifact_path, emit, new_id
from siliconops.db.models import ApiUser, Artifact, Event, Investigation, Memory, PatchProposal
from siliconops.db.session import session_scope
from siliconops.repos import RepoError, repo_for
from siliconops.settings import InvestigationBudget, app_config, settings
from siliconops.workflows.types import DecisionIn, StartIn

app = FastAPI(title="SiliconOps", version="0.1.0")
_client: Client | None = None


async def temporal() -> Client:
    global _client
    if _client is None:
        st = settings()
        _client = await Client.connect(st.temporal_address, namespace=st.temporal_namespace)
    return _client


# ----------------------------------------------------------------------------- auth
class User(BaseModel):
    id: str
    roles: list[str]
    projects: list[str]

    def need(self, role: str) -> None:
        if role not in self.roles and "admin" not in self.roles:
            raise HTTPException(403, f"requires role {role}")

    def project(self, project_id: str) -> None:
        if "*" not in self.projects and project_id not in self.projects:
            raise HTTPException(404, "not found")


def current_user(authorization: str = Header(default="")) -> User:
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing bearer token")
    digest = hashlib.sha256(authorization.removeprefix("Bearer ").strip().encode()).hexdigest()
    with session_scope() as s:
        u = s.scalar(select(ApiUser).where(ApiUser.token_sha256 == digest, ApiUser.active.is_(True)))
        if u is None:
            raise HTTPException(401, "invalid token")
        return User(id=u.id, roles=list(u.roles), projects=list(u.projects))


def _inv(s, inv_id: str, user: User) -> Investigation:
    inv = s.get(Investigation, inv_id)
    if inv is None:
        raise HTTPException(404, "not found")
    user.project(inv.project_id)
    return inv


# ----------------------------------------------------------------------------- investigations
class BudgetOverride(BaseModel):
    max_model_calls: int | None = Field(default=None, ge=1)
    max_tool_calls: int | None = Field(default=None, ge=1)
    max_compute_seconds: int | None = Field(default=None, ge=30)
    max_model_cost_usd: float | None = Field(default=None, gt=0)
    max_patch_proposals: int | None = Field(default=None, ge=1)


class CreateInvestigation(BaseModel):
    project_id: str
    base_ref: str = Field(description="known-good branch name or full commit SHA")
    candidate_ref: str = Field(description="failing branch name or full commit SHA")
    symptom: str = Field(min_length=10, max_length=4000)
    permitted_profiles: list[str] | None = None
    budget: BudgetOverride = BudgetOverride()
    idempotency_key: str = Field(min_length=8, max_length=128)
    skill: str | None = None
    use_memory: bool = True
    provider: str | None = Field(default=None, description="test/demo only: scripted:<name> (requires SILICONOPS_ALLOW_SCRIPTED=1)")


def _budget(override: BudgetOverride) -> dict:
    base = app_config().budgets.default_investigation.model_dump()
    for k, v in override.model_dump(exclude_none=True).items():
        if v > base[k]:
            raise HTTPException(422, f"budget.{k}={v} exceeds the server default {base[k]}; budgets can only be lowered per request")
        base[k] = v
    return InvestigationBudget(**base).model_dump()


@app.post("/investigations", status_code=201)
async def create_investigation(req: CreateInvestigation, user: User = Depends(current_user)) -> dict:
    user.need("requester")
    user.project(req.project_id)
    try:
        pcfg = app_config().project(req.project_id)
    except KeyError:
        raise HTTPException(404, "not found") from None
    repo = repo_for(req.project_id)
    try:
        base, cand = repo.resolve_ref(req.base_ref), repo.resolve_ref(req.candidate_ref)
    except RepoError as e:
        raise HTTPException(422, str(e)) from e
    profiles = req.permitted_profiles or list(pcfg.profiles)
    unknown = sorted(set(profiles) - set(pcfg.profiles))
    if unknown:
        raise HTTPException(422, f"unknown profiles {unknown}")
    if req.provider and not (req.provider.startswith("scripted:") and os.environ.get("SILICONOPS_ALLOW_SCRIPTED") == "1"):
        raise HTTPException(422, "provider override is not allowed on this server")
    try:
        skill = select_skill(req.symptom, req.skill)
    except KeyError as e:
        raise HTTPException(422, str(e)) from e
    inv_id = new_id("inv")
    model_id = req.provider or app_config().model.model_id
    with session_scope() as s:
        s.execute(insert(Investigation).values(
            id=inv_id, project_id=req.project_id, idempotency_key=req.idempotency_key, requester=user.id, symptom=req.symptom,
            base_ref=req.base_ref, candidate_ref=req.candidate_ref, base_commit=base, candidate_commit=cand, permitted_profiles=profiles,
            budget=_budget(req.budget), use_memory=req.use_memory, status="queued", skill_name=skill.name, skill_version=skill.version,
            model_id=model_id, workflow_id=inv_id, hypotheses=[],
            pinned={"provider": req.provider} if req.provider else {},
        ).on_conflict_do_nothing(constraint="uq_investigation_idempotency"))
        inv = s.scalar(select(Investigation).where(Investigation.project_id == req.project_id,
                                                   Investigation.idempotency_key == req.idempotency_key))
        created = inv.id == inv_id
        if created:
            emit(s, inv.id, "created", requester=user.id, base=base, candidate=cand, skill=skill.name, skill_version=skill.version)
        out = {"id": inv.id, "created": created, "status": inv.status, "base_commit": inv.base_commit,
               "candidate_commit": inv.candidate_commit, "skill": inv.skill_name, "workflow_id": inv.workflow_id}
    client = await temporal()
    try:
        await client.start_workflow("Investigation", StartIn(out["id"]), id=out["workflow_id"], task_queue=settings().task_queue,
                                    id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE)
    except WorkflowAlreadyStartedError:
        pass                                        # same idempotency key: the run already exists
    return out


@app.get("/investigations/{inv_id}")
async def get_investigation(inv_id: str, user: User = Depends(current_user)) -> dict:
    with session_scope() as s:
        inv = _inv(s, inv_id, user)
        props = s.scalars(select(PatchProposal).where(PatchProposal.investigation_id == inv_id).order_by(PatchProposal.created_at)).all()
        return {"id": inv.id, "project_id": inv.project_id, "status": inv.status, "outcome": inv.outcome, "outcome_reason": inv.outcome_reason,
                "symptom": inv.symptom, "base_commit": inv.base_commit, "candidate_commit": inv.candidate_commit, "skill": inv.skill_name,
                "model_id": inv.model_id, "budget": inv.budget, "hypotheses": inv.hypotheses, "diagnosis": inv.diagnosis,
                "pending_proposals": [{"id": p.id, "diff_sha256": p.diff_sha256, "files": p.files, "summary": p.summary}
                                      for p in props if p.status == "pending"],
                "proposals": [{"id": p.id, "status": p.status} for p in props], "report_artifact_id": inv.report_artifact_id}


@app.get("/investigations/{inv_id}/proposals/{proposal_id}")
async def get_proposal(inv_id: str, proposal_id: str, user: User = Depends(current_user)) -> dict:
    with session_scope() as s:
        _inv(s, inv_id, user)
        p = s.get(PatchProposal, proposal_id)
        if p is None or p.investigation_id != inv_id:
            raise HTTPException(404, "not found")
        return {"id": p.id, "status": p.status, "base_commit": p.base_commit, "diff_sha256": p.diff_sha256, "files": p.files,
                "summary": p.summary, "rationale": p.rationale, "expected_benefit": p.expected_benefit,
                "verification_profiles": p.verification_profiles, "evidence_ids": p.evidence_ids, "memory_ids": p.memory_ids,
                "expires_at": p.expires_at.isoformat(), "diff": p.diff}


class DecisionBody(BaseModel):
    proposal_id: str
    diff_sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="hash of the diff you reviewed")
    decision: Literal["approve", "reject"]
    comment: str | None = Field(default=None, max_length=2000)


@app.post("/investigations/{inv_id}/decisions")
async def decide(inv_id: str, body: DecisionBody, user: User = Depends(current_user)) -> dict:
    user.need("approver")
    with session_scope() as s:
        inv = _inv(s, inv_id, user)
        p = s.get(PatchProposal, body.proposal_id)
        if p is None or p.investigation_id != inv_id:
            raise HTTPException(404, "proposal not found")
        base_commit, wf = p.base_commit, inv.workflow_id
    handle = (await temporal()).get_workflow_handle(wf)
    try:
        res = await handle.execute_update("submit_decision", DecisionIn(body.proposal_id, body.diff_sha256, base_commit, body.decision,
                                                                       user.id, body.comment))
    except WorkflowUpdateFailedError as e:
        raise HTTPException(409, f"decision rejected: {e.cause.message if e.cause else e}") from e
    return {"result": res, "proposal_id": body.proposal_id, "decision": body.decision, "decider": user.id}


@app.post("/investigations/{inv_id}/cancel")
async def cancel(inv_id: str, user: User = Depends(current_user)) -> dict:
    user.need("requester")
    with session_scope() as s:
        inv = _inv(s, inv_id, user)
        wf = inv.workflow_id
        emit(s, inv.id, "cancel_requested", by=user.id)
    await (await temporal()).get_workflow_handle(wf).cancel()
    return {"cancel_requested": True, "note": "running jobs are stopped by the workflow; poll status for cleanup results"}


@app.get("/investigations/{inv_id}/events")
async def events(inv_id: str, after: int = Query(default=0, ge=0), limit: int = Query(default=200, le=1000),
                 user: User = Depends(current_user)) -> list[dict]:
    with session_scope() as s:
        _inv(s, inv_id, user)
        rows = s.scalars(select(Event).where(Event.investigation_id == inv_id, Event.id > after).order_by(Event.id).limit(limit)).all()
        return [{"id": e.id, "type": e.type, "at": e.created_at.isoformat(), "data": e.data} for e in rows]


@app.get("/investigations/{inv_id}/events/stream")
async def stream(inv_id: str, request: Request, user: User = Depends(current_user),
                 last_event_id: str | None = Header(default=None)) -> StreamingResponse:
    with session_scope() as s:
        _inv(s, inv_id, user)
    after = int(last_event_id) if last_event_id and last_event_id.isdigit() else 0

    async def gen():
        nonlocal after
        while not await request.is_disconnected():
            with session_scope() as s:
                rows = s.scalars(select(Event).where(Event.investigation_id == inv_id, Event.id > after).order_by(Event.id).limit(100)).all()
                batch = [(e.id, e.type, e.created_at.isoformat(), e.data) for e in rows]
                done = s.get(Investigation, inv_id).outcome is not None
            for eid, typ, at, data in batch:
                after = eid
                yield f"id: {eid}\nevent: {typ}\ndata: {json.dumps({'at': at, **data}, default=str)}\n\n"
            if done and not batch:
                yield "event: end\ndata: {}\n\n"
                return
            await asyncio.sleep(1.0)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/investigations/{inv_id}/report")
async def report(inv_id: str, format: Literal["md", "json"] = "md", user: User = Depends(current_user)):
    with session_scope() as s:
        inv = _inv(s, inv_id, user)
        art = s.get(Artifact, f"art_{inv.id}_report_{format}")
        if art is None:
            raise HTTPException(404, "report not written yet")
        body = artifact_path(art).read_text()
    return PlainTextResponse(body, media_type="text/markdown" if format == "md" else "application/json")


# ----------------------------------------------------------------------------- memory review
@app.get("/memories")
async def list_memories(project_id: str, status: str = "candidate", user: User = Depends(current_user)) -> list[dict]:
    user.project(project_id)
    with session_scope() as s:
        rows = s.scalars(select(Memory).where(Memory.project_id == project_id, Memory.status == status).order_by(Memory.created_at)).all()
        return [{"id": m.id, "status": m.status, "incident_family": m.incident_family, "symptoms": m.symptoms[:400],
                 "verified_cause": m.verified_cause, "resolution": m.resolution, "source_investigation": m.source_investigation_id,
                 "environment": m.environment, "evidence": m.evidence, "expires_at": m.expires_at.isoformat()} for m in rows]


class MemoryReview(BaseModel):
    action: Literal["approve", "reject", "supersede", "expire"]
    comment: str | None = Field(default=None, max_length=2000)
    supersedes_id: str | None = None


@app.post("/memories/{memory_id}/review")
async def review_memory(memory_id: str, body: MemoryReview, user: User = Depends(current_user)) -> dict:
    user.need("memory_reviewer")
    with session_scope() as s:
        m = s.get(Memory, memory_id)
        if m is None:
            raise HTTPException(404, "not found")
        user.project(m.project_id)
        try:
            m = memory.review(s, memory_id, body.action, user.id, body.comment, body.supersedes_id)
        except memory.ReviewError as e:
            raise HTTPException(409, str(e)) from e
        return {"id": m.id, "status": m.status, "reviewer": m.reviewer}


@app.get("/budget")
async def get_budget(user: User = Depends(current_user)) -> dict:
    with session_scope() as s:
        return budget.summary(s)


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}
