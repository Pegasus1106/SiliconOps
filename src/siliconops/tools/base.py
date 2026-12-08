"""Tool registry: typed arguments, scope rules and evidence recording shared by the agent and MCP."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from siliconops.db.models import Evidence, Investigation
from siliconops.repos import Repo, RepoError, repo_for


class ToolError(Exception):
    """A tool refused or failed in an expected way; the message is shown to the caller."""


@dataclass
class Principal:
    id: str
    roles: set[str]
    projects: set[str]

    def can_access(self, project_id: str) -> bool:
        return "*" in self.projects or project_id in self.projects


@dataclass
class ToolContext:
    s: Session
    principal: Principal
    project_id: str
    investigation: Investigation | None = None
    idempotency_key: str | None = None
    _repo: Repo | None = None

    @property
    def repo(self) -> Repo:
        if self._repo is None:
            self._repo = repo_for(self.project_id)
        return self._repo

    def revision(self, alias: str) -> str:
        """Resolve base | candidate | patched | <full sha> | <allowed branch> to a pinned commit."""
        inv = self.investigation
        if inv is not None:
            if alias in ("base", "known_good"):
                return inv.base_commit
            if alias == "candidate":
                return inv.candidate_commit
            if alias == "patched":
                patched = (inv.pinned or {}).get("patched_commit")
                if not patched:
                    raise ToolError("no approved patch has been applied yet, so there is no 'patched' revision")
                return patched
        try:
            return self.repo.resolve_ref(alias)
        except RepoError as e:
            raise ToolError(str(e)) from e


@dataclass
class ToolResult:
    data: dict
    evidence_kind: str | None = None          # if set, an evidence record is created for this result
    evidence_summary: str | None = None
    evidence_source: dict = field(default_factory=dict)
    job_id: str | None = None                 # set when the caller should wait for a job before continuing


@dataclass
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    handler: Callable[[ToolContext, BaseModel], ToolResult]
    model_facing: bool = True                 # offered to the investigating agent
    mcp: bool = True                          # exposed on the MCP server
    needs_investigation: bool = False
    side_effect: str = "read"                 # read | compute | write

    def spec(self) -> dict:
        """Bedrock Converse toolSpec, using the simplified model-facing schema (see model_schema)."""
        return {"toolSpec": {"name": self.name, "description": self.description,
                             "inputSchema": {"json": model_schema(self.args)}}}


# Size limits stay enforced by pydantic on every call; they are only left out of what the model sees.
_MODEL_SCHEMA_DROP = {"maxLength", "minLength", "maxItems", "minItems", "title"}


def model_schema(args: type[BaseModel]) -> dict:
    """JSON schema for the model: $refs inlined, size limits and titles removed.

    Measured on Mistral Large 3 (Bedrock): with the full pydantic schema, string arguments holding Python code
    came back with quotes replaced by 「」/“”/backticks and newlines dropped (6/6 samples); with this
    form they were clean (3/3). The full schema is still published over MCP and used for validation."""
    full = args.model_json_schema()
    defs = full.get("$defs", {})

    def walk(node, in_properties: bool = False):
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
        if in_properties:      # keys here are argument names, which may legitimately be e.g. "title"
            return {k: walk(v) for k, v in node.items()}
        return {k: walk(v, in_properties=(k == "properties")) for k, v in node.items()
                if k != "$defs" and k not in _MODEL_SCHEMA_DROP}

    return walk(full)


REGISTRY: dict[str, Tool] = {}


def register(tool: Tool) -> Tool:
    REGISTRY[tool.name] = tool
    return tool


def parse_args(tool: Tool, raw: dict) -> BaseModel:
    try:
        return tool.args.model_validate(raw or {})
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(x) for x in err['loc']) or 'args'}: {err['msg']}" for err in e.errors()[:6])
        raise ToolError(f"invalid arguments for {tool.name}: {problems}") from e


def record_evidence(ctx: ToolContext, kind: str, summary: str, source: dict, data: dict) -> str:
    inv = ctx.investigation
    # Serialise numbering per investigation by locking its row (aggregates cannot be locked);
    # the (investigation_id, seq) unique constraint is the backstop.
    ctx.s.execute(select(Investigation.id).where(Investigation.id == inv.id).with_for_update())
    seq = (ctx.s.scalar(select(func.coalesce(func.max(Evidence.seq), 0)).where(Evidence.investigation_id == inv.id)) or 0) + 1
    eid = f"E{seq}"
    ctx.s.add(Evidence(id=f"{inv.id}/{eid}", investigation_id=inv.id, seq=seq, kind=kind, summary=summary[:1000], source=source, data=data))
    ctx.s.flush()
    return eid


def run_tool(ctx: ToolContext, name: str, raw_args: dict) -> dict:
    """Validate, authorize and execute a tool. Returns the payload shown to the caller."""
    tool = REGISTRY.get(name)
    if tool is None:
        raise ToolError(f"unknown tool {name!r}")
    if not ctx.principal.can_access(ctx.project_id):
        raise ToolError(f"principal {ctx.principal.id} has no access to project {ctx.project_id}")
    if tool.needs_investigation and ctx.investigation is None:
        raise ToolError(f"{name} requires an investigation_id")
    if ctx.investigation is not None and ctx.investigation.project_id != ctx.project_id:
        raise ToolError("investigation belongs to a different project")
    args = parse_args(tool, raw_args)
    res = tool.handler(ctx, args)
    payload = dict(res.data)
    if res.evidence_kind and ctx.investigation is not None:
        payload["evidence_id"] = record_evidence(ctx, res.evidence_kind, res.evidence_summary or name,
                                                 {"tool": name, **res.evidence_source}, res.data)
    if res.job_id:
        payload["job_id"] = res.job_id
    return payload
