"""Engineering tools. Each one is typed, scoped to a project (and, where relevant, to an
investigation), bounded in output size, and records citable evidence."""
from __future__ import annotations

import ast
import json
import re
import subprocess
from datetime import timedelta
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import func, select

from siliconops import analysis, memory, runner
from siliconops.common import artifact_path, utcnow
from siliconops.db.models import Action, Artifact, Evidence, Job, PatchProposal
from siliconops.repos import RepoError
from siliconops.settings import app_config, resolve
from siliconops.tools.base import Tool, ToolContext, ToolError, ToolResult, register

Rev = Field(description="'base' (known good), 'candidate' (failing), 'patched' (after an approved fix) or a full commit SHA")


# ----------------------------------------------------------------------------- search_project
class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=200, description="literal text to search for (case-insensitive)")
    sources: list[Literal["code", "docs", "logs"]] = Field(default=["code", "docs"], description="where to search")
    revision: str = Field(default="candidate", description="revision for code/docs: base | candidate | patched | <sha>")
    limit: int = Field(default=20, ge=1, le=40)


def _search(ctx: ToolContext, a: SearchArgs) -> ToolResult:
    hits: list[dict] = []
    rev = ctx.revision(a.revision)
    if "code" in a.sources or "docs" in a.sources:
        try:
            for h in ctx.repo.grep(rev, a.query, max_results=a.limit):
                is_doc = h["path"].endswith((".md", ".rst", ".txt"))
                if ("docs" if is_doc else "code") in a.sources:
                    hits.append({"source": "repo", "revision": rev[:12], **h})
        except RepoError as e:
            raise ToolError(str(e)) from e
    if "docs" in a.sources:
        for doc in app_config().project(ctx.project_id).docs:
            p = resolve(doc)
            if p.exists():
                for i, line in enumerate(p.read_text().splitlines(), 1):
                    if a.query.lower() in line.lower():
                        hits.append({"source": "project_doc", "path": doc, "line": i, "text": line.strip()[:240]})
    if "logs" in a.sources and ctx.investigation is not None:
        arts = ctx.s.scalars(select(Artifact).where(Artifact.investigation_id == ctx.investigation.id,
                                                     Artifact.kind.in_(["job_log", "job_results"]))).all()
        for art in arts:
            p = artifact_path(art)
            if p.exists():
                for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                    if a.query.lower() in line.lower():
                        hits.append({"source": "artifact", "artifact_id": art.id, "line": i, "text": line.strip()[:240]})
    hits = hits[: a.limit]
    return ToolResult({"query": a.query, "hits": hits, "count": len(hits)}, "search",
                      f"search '{a.query}' in {','.join(a.sources)} at {rev[:12]}: {len(hits)} hits", {"revision": rev})


register(Tool("search_project", "Search the project's source, documentation and this investigation's job logs for literal text. "
              "Returns excerpts with paths, line numbers and revisions.", SearchArgs, _search))


# ----------------------------------------------------------------------------- read_source
class ReadSourceArgs(BaseModel):
    path: str = Field(description="repository-relative file path, e.g. inferlab/bench.py")
    revision: str = Field(default="candidate", description=Rev.description)
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=120, ge=1)


def _read_source(ctx: ToolContext, a: ReadSourceArgs) -> ToolResult:
    rev = ctx.revision(a.revision)
    if a.end_line < a.start_line or a.end_line - a.start_line > 300:
        raise ToolError("line range must be ascending and at most 300 lines")
    try:
        text = ctx.repo.read_file(rev, a.path).decode(errors="replace")
    except RepoError as e:
        raise ToolError(str(e)) from e
    lines = text.splitlines()
    sel = lines[a.start_line - 1: a.end_line]
    body = "\n".join(f"{a.start_line + i:4d}| {line}" for i, line in enumerate(sel))
    return ToolResult({"path": a.path, "revision": rev, "lines": f"{a.start_line}-{a.start_line + len(sel) - 1}",
                       "total_lines": len(lines), "content": body}, "source",
                      f"{a.path}:{a.start_line}-{a.start_line + len(sel) - 1} at {rev[:12]}", {"revision": rev, "path": a.path})


register(Tool("read_source", "Read a bounded line range of a file at a pinned revision.", ReadSourceArgs, _read_source))


# ----------------------------------------------------------------------------- compare_commits
class CompareCommitsArgs(BaseModel):
    base: str = Field(default="base", description=Rev.description)
    candidate: str = Field(default="candidate", description=Rev.description)
    paths: list[str] = Field(default=[], description="optional path filter")


def _compare_commits(ctx: ToolContext, a: CompareCommitsArgs) -> ToolResult:
    b, c = ctx.revision(a.base), ctx.revision(a.candidate)
    try:
        d = ctx.repo.diff(b, c, a.paths)
        commits = ctx.repo._git("log", "--format=%H %s", f"{b}..{c}").stdout.decode().splitlines()[:20]
    except RepoError as e:
        raise ToolError(str(e)) from e
    d["commits"] = [{"commit": x.split(" ", 1)[0], "subject": x.split(" ", 1)[1] if " " in x else ""} for x in commits]
    names = ", ".join(f["path"] for f in d["files"][:8])
    return ToolResult(d, "diff", f"diff {b[:12]}..{c[:12]}: {len(d['files'])} files ({names})", {"base": b, "candidate": c})


register(Tool("compare_commits", "Bounded source and configuration diff between two revisions, with the commits in between.",
              CompareCommitsArgs, _compare_commits))


# ----------------------------------------------------------------------------- get_code_context
class CodeContextArgs(BaseModel):
    symbol: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z_][A-Za-z0-9_.]*$")
    operation: Literal["definition", "references"] = "definition"
    revision: str = Field(default="candidate", description=Rev.description)


def _code_context(ctx: ToolContext, a: CodeContextArgs) -> ToolResult:
    """Python definitions/references from the AST of every .py file at the revision.
    (C++ code intelligence through clangd/LSP is a separate adapter.)"""
    rev = ctx.revision(a.revision)
    name = a.symbol.split(".")[-1]
    results = []
    for path in ctx.repo.list_files(rev):
        if not path.endswith(".py"):
            continue
        src = ctx.repo.read_file(rev, path).decode(errors="replace")
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            results.append({"path": path, "line": e.lineno, "kind": "syntax_error", "text": str(e)})
            continue
        lines = src.splitlines()
        for node in ast.walk(tree):
            if a.operation == "definition" and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                end = getattr(node, "end_lineno", node.lineno)
                body = "\n".join(f"{i:4d}| {lines[i - 1]}" for i in range(node.lineno, min(end, node.lineno + 60) + 1))
                results.append({"path": path, "line": node.lineno, "kind": type(node).__name__, "text": body})
            elif a.operation == "references" and ((isinstance(node, ast.Name) and node.id == name) or
                                                   (isinstance(node, ast.Attribute) and node.attr == name)):
                results.append({"path": path, "line": node.lineno, "kind": "reference", "text": lines[node.lineno - 1].strip()[:200]})
        if len(results) >= 40:
            break
    return ToolResult({"symbol": a.symbol, "operation": a.operation, "revision": rev, "results": results[:40], "engine": "python-ast"},
                      "code", f"{a.operation} of {a.symbol} at {rev[:12]}: {len(results)} results", {"revision": rev})


register(Tool("get_code_context", "Find where a Python function/class is defined, or every reference to a name, at a revision.",
              CodeContextArgs, _code_context))


# ----------------------------------------------------------------------------- get_gpu_status
class GpuStatusArgs(BaseModel):
    pass


def _gpu_status(ctx: ToolContext, a: GpuStatusArgs) -> ToolResult:
    rcfg = app_config().project(ctx.project_id).runner
    info: dict = {"runner_backend": rcfg.backend, "image": rcfg.image, "cpus": rcfg.cpus, "memory_mb": rcfg.memory_mb}
    if rcfg.backend == "docker":
        r = subprocess.run(["docker", "info", "--format", "{{json .Runtimes}}"], capture_output=True, text=True, timeout=20)
        runtimes = list(json.loads(r.stdout).keys()) if r.returncode == 0 and r.stdout.strip() else []
        info["container_runtimes"] = runtimes
        info["gpu_runtime_available"] = "nvidia" in runtimes
        info["accelerators"] = [] if "nvidia" not in runtimes else ["nvidia (see nvidia-smi on the runner host)"]
        info["note"] = ("jobs on this runner execute on CPU only; a device_actual of 'cpu' is expected here"
                        if "nvidia" not in runtimes else "NVIDIA container runtime present")
    return ToolResult(info, "environment", f"runner devices: {info.get('accelerators') or 'CPU only'}", {"runner": rcfg.backend})


register(Tool("get_gpu_status", "Inspect the validation runner's device availability and resource limits.", GpuStatusArgs, _gpu_status))


# ----------------------------------------------------------------------------- submit_validation / get_job
class SubmitArgs(BaseModel):
    profile: str = Field(description="registered validation profile name")
    revision: str = Field(description=Rev.description)
    params: dict[str, int] = Field(default={}, description="profile parameters, e.g. {'batch_size': 8}")
    idempotency_key: str | None = Field(default=None, max_length=120, description="MCP clients: reuse to avoid duplicate jobs")


def _submit(ctx: ToolContext, a: SubmitArgs) -> ToolResult:
    inv = ctx.investigation
    if inv is not None and a.profile not in inv.permitted_profiles:
        raise ToolError(f"profile {a.profile!r} is not permitted for this investigation ({inv.permitted_profiles})")
    rev = ctx.revision(a.revision)
    key = ctx.idempotency_key or a.idempotency_key
    if not key:
        raise ToolError("submit_validation needs an idempotency_key")
    try:
        job = runner.submit(ctx.s, job_key=key, project_id=ctx.project_id, investigation_id=inv.id if inv else None,
                            source="agent" if inv else "mcp", profile=a.profile, revision=rev, params=a.params)
    except runner.RunnerError as e:
        raise ToolError(str(e)) from e
    return ToolResult({"job_id": job.id, "status": job.status, "profile": a.profile, "revision": rev, "params": job.params}, job_id=job.id)


register(Tool("submit_validation", "Run a registered benchmark/test profile on a revision in the isolated runner. "
              "Returns when the job finishes, with its metrics.", SubmitArgs, _submit, side_effect="compute"))


class GetJobArgs(BaseModel):
    job_id: str = Field(pattern=r"^job_[0-9a-f]{16}$")


def _own_job(ctx: ToolContext, job_id: str) -> Job:
    job = ctx.s.get(Job, job_id)
    if job is None or job.project_id != ctx.project_id:
        raise ToolError(f"unknown job {job_id}")
    if ctx.investigation is not None and job.investigation_id not in (None, ctx.investigation.id):
        raise ToolError(f"job {job_id} belongs to a different investigation")
    return job


def _get_job(ctx: ToolContext, a: GetJobArgs) -> ToolResult:
    job = runner.poll(ctx.s, _own_job(ctx, a.job_id).id)
    summ = runner.summarize(job)
    return ToolResult(summ, "job_result", job_evidence_summary(job, summ), {"job_id": job.id, "revision": job.revision,
                                                                              "artifacts": job.artifact_ids})


def job_evidence_summary(job: Job, summ: dict) -> str:
    if summ.get("error"):
        return f"{job.profile} on {job.revision[:12]}: {job.status}, error {summ['error'].get('code')}: {summ['error'].get('message', '')[:120]}"
    parts = [f"{job.profile} on {job.revision[:12]}: {job.status}"]
    if summ.get("throughput"):
        parts.append(f"{summ['throughput']['mean_images_per_s']} img/s (sd {summ['throughput']['stdev']})")
    env = summ.get("environment", {})
    parts.append(f"device={env.get('device_actual')} dtype={env.get('dtype')}")
    if summ.get("stage_seconds"):
        st = summ["stage_seconds"]
        parts.append(f"data={st.get('data')}s compute={st.get('compute')}s")
    return ", ".join(parts)


register(Tool("get_job", "Status, metrics and artifact references of a validation job.", GetJobArgs, _get_job))


# ----------------------------------------------------------------------------- compare_runs
class CompareRunsArgs(BaseModel):
    baseline_job_id: str = Field(pattern=r"^job_[0-9a-f]{16}$")
    candidate_job_id: str = Field(pattern=r"^job_[0-9a-f]{16}$")


def _job_dict(j: Job) -> dict:
    return {"project_id": j.project_id, "runner": j.runner, "params": j.params, "profile": j.profile}


def _compare_runs(ctx: ToolContext, a: CompareRunsArgs) -> ToolResult:
    bj, cj = _own_job(ctx, a.baseline_job_id), _own_job(ctx, a.candidate_job_id)
    for j in (bj, cj):
        if j.status not in runner.TERMINAL:
            raise ToolError(f"job {j.id} has not finished ({j.status})")
    reason = analysis.incompatibility(_job_dict(bj), _job_dict(cj))
    if reason:
        raise ToolError(f"runs are not comparable: {reason}")
    br, cr = bj.result or {}, cj.result or {}
    out: dict = {"baseline": {"job_id": bj.id, "revision": bj.revision, "profile": bj.profile, "status": bj.status},
                 "candidate": {"job_id": cj.id, "revision": cj.revision, "profile": cj.profile, "status": cj.status}}
    if br.get("status") != "ok" or cr.get("status") != "ok":
        out["failure"] = {"baseline_error": br.get("error"), "candidate_error": cr.get("error")}
        summary = (f"compare {bj.revision[:12]} vs {cj.revision[:12]}: baseline {br.get('status')}, candidate {cr.get('status')} "
                   f"({(cr.get('error') or {}).get('code', '')})")
        return ToolResult(out, "comparison", summary, {"baseline_job": bj.id, "candidate_job": cj.id})
    out["environment_differences"] = analysis.environment_differences(br, cr)
    parts = []
    if "throughput" in br and "throughput" in cr and bj.profile == cj.profile == "throughput":
        out["throughput"] = analysis.compare_throughput(br, cr)
        parts.append(f"throughput {out['throughput']['change_pct']}% (ratio {out['throughput']['ratio']}, "
                     f"separated={out['throughput']['passes_separated']})")
    bl = next((x for x in bj.artifact_ids if x.endswith("_logits")), None)
    cl = next((x for x in cj.artifact_ids if x.endswith("_logits")), None)
    if bl and cl:
        tol = app_config().project(ctx.project_id).correctness
        out["correctness"] = analysis.compare_logits(artifact_path(ctx.s.get(Artifact, bl)), artifact_path(ctx.s.get(Artifact, cl)),
                                                     tol.atol, tol.rtol)
        cand_tol = cr.get("correctness", {})
        if (cand_tol.get("atol"), cand_tol.get("rtol")) != (tol.atol, tol.rtol):
            out["correctness"]["candidate_config_tolerance_ignored"] = {"atol": cand_tol.get("atol"), "rtol": cand_tol.get("rtol")}
        c = out["correctness"]
        if c.get("comparable"):
            parts.append(f"logits max_abs_error={c['max_abs_error']:.3g} within_tolerance={c['within_tolerance']} top1_flips={c['top1_flips']}")
    if out["environment_differences"]:
        parts.append("env diff: " + ", ".join(f"{k} {v['baseline']}->{v['candidate']}" for k, v in out["environment_differences"].items()))
    return ToolResult(out, "comparison", f"compare {bj.revision[:12]} vs {cj.revision[:12]}: " + "; ".join(parts),
                      {"baseline_job": bj.id, "candidate_job": cj.id})


register(Tool("compare_runs", "Compare a baseline and candidate job: throughput ratio and stage times, logits against the "
              "project's frozen tolerance, and environment differences. Rejects incompatible runs.", CompareRunsArgs, _compare_runs))


# ----------------------------------------------------------------------------- read_artifact
class ReadArtifactArgs(BaseModel):
    artifact_id: str = Field(pattern=r"^art_[A-Za-z0-9_]{1,80}$")
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=4000, ge=1, le=12000)


def _read_artifact(ctx: ToolContext, a: ReadArtifactArgs) -> ToolResult:
    art = ctx.s.get(Artifact, a.artifact_id)
    if art is None or art.project_id != ctx.project_id or (ctx.investigation and art.investigation_id not in (None, ctx.investigation.id)):
        raise ToolError(f"unknown artifact {a.artifact_id}")
    if not art.media_type.startswith(("text/", "application/json")):
        raise ToolError(f"artifact {a.artifact_id} is binary ({art.media_type}); use compare_runs for logits")
    data = artifact_path(art).read_bytes()
    chunk = data[a.offset: a.offset + a.limit].decode(errors="replace")
    return ToolResult({"artifact_id": art.id, "kind": art.kind, "sha256": art.sha256, "size": art.size, "offset": a.offset,
                       "content": chunk, "more": a.offset + a.limit < len(data)},
                      "artifact", f"{art.kind} {art.id} bytes {a.offset}-{a.offset + len(chunk)} (sha256 {art.sha256[:12]})",
                      {"artifact_id": art.id, "sha256": art.sha256})


register(Tool("read_artifact", "Read a bounded range of a stored text artifact (job log, results, report).", ReadArtifactArgs, _read_artifact))


# ----------------------------------------------------------------------------- search_memory
class SearchMemoryArgs(BaseModel):
    query: str = Field(min_length=2, max_length=300, description="symptoms in plain words")


def _search_memory(ctx: ToolContext, a: SearchMemoryArgs) -> ToolResult:
    inv = ctx.investigation
    if inv is not None and not inv.use_memory:
        return ToolResult({"applicable": [], "not_applicable": [], "note": "memory is disabled for this investigation"})
    env = (inv.pinned or {}).get("environment") if inv else None
    if env is None:
        env = memory.environment_fingerprint(ctx.project_id, runner._image_id(app_config().project(ctx.project_id).runner.image))
    res = memory.search(ctx.s, ctx.project_id, a.query, env, inv.candidate_commit if inv else None)
    n_ok, n_no = len(res["applicable"]), len(res["not_applicable"])
    return ToolResult(res, "memory", f"memory search '{a.query[:60]}': {n_ok} applicable, {n_no} not applicable", {})


register(Tool("search_memory", "Search human-approved findings from earlier investigations of this project. "
              "Each result says whether it applies to the current environment and revision.", SearchMemoryArgs, _search_memory))


# ----------------------------------------------------------------------------- record_hypotheses
class Hypothesis(BaseModel):
    id: str = Field(pattern=r"^H[0-9]{1,2}$")
    statement: str = Field(max_length=400)
    status: Literal["open", "supported", "rejected"]
    evidence_ids: list[str] = []


class HypothesesArgs(BaseModel):
    hypotheses: list[Hypothesis] = Field(min_length=1, max_length=8)


def _hypotheses(ctx: ToolContext, a: HypothesesArgs) -> ToolResult:
    inv = ctx.investigation
    known = _evidence_ids(ctx)
    bad = sorted({e for h in a.hypotheses for e in h.evidence_ids} - known)
    if bad:
        raise ToolError(f"unknown evidence ids {bad}; cite ids returned by earlier tool results")
    inv.hypotheses = [h.model_dump() for h in a.hypotheses]
    return ToolResult({"recorded": len(a.hypotheses)})


register(Tool("record_hypotheses", "Record the current hypotheses (H1, H2, ...) with status and supporting evidence ids.",
              HypothesesArgs, _hypotheses, mcp=False, needs_investigation=True, side_effect="write"))


def _evidence_ids(ctx: ToolContext) -> set[str]:
    rows = ctx.s.scalars(select(Evidence.seq).where(Evidence.investigation_id == ctx.investigation.id)).all()
    return {f"E{n}" for n in rows}


# ----------------------------------------------------------------------------- propose_patch
class Edit(BaseModel):
    path: str = Field(description="repository-relative file path")
    old: str = Field(min_length=1, max_length=20000, description="exact existing text to replace; must occur exactly once in the file at base")
    new: str = Field(max_length=20000, description="replacement text")


class LineEdit(BaseModel):
    path: str = Field(description="repository-relative file path")
    start_line: int = Field(ge=1, description="first line to replace (line numbers as shown by read_source at the base revision)")
    end_line: int = Field(ge=1, description="last line to replace (inclusive)")
    replacement: str = Field(max_length=20000, description="new text for those lines: plain source code, no line numbers, no +/- markers")


class ProposeArgs(BaseModel):
    line_edits: list[LineEdit] = Field(default=[], max_length=10,
                                       description="preferred: replace line ranges (from read_source) with new code; the server builds the diff")
    edits: list[Edit] = Field(default=[], max_length=10, description="alternative: exact text replacements")
    diff: str | None = Field(default=None, max_length=60000, description="alternative: unified diff with '--- a/<path>' and '+++ b/<path>' headers")
    base: str = Field(default="candidate", description="revision the diff applies to; normally 'candidate'")
    summary: str = Field(max_length=300)
    rationale: str = Field(max_length=2000, description="why this change fixes the diagnosed cause, citing evidence ids")
    expected_benefit: str = Field(max_length=600)
    verification_profiles: list[str] = Field(min_length=1, max_length=4)
    evidence_ids: list[str] = Field(min_length=1)
    memory_ids: list[str] = []


def _propose(ctx: ToolContext, a: ProposeArgs) -> ToolResult:
    inv = ctx.investigation
    base = ctx.revision(a.base)
    bad_ev = sorted(set(a.evidence_ids) - _evidence_ids(ctx))
    if bad_ev:
        raise ToolError(f"unknown evidence ids {bad_ev}")
    bad_prof = [p for p in a.verification_profiles if p not in inv.permitted_profiles]
    if bad_prof:
        raise ToolError(f"verification profiles {bad_prof} are not permitted ({inv.permitted_profiles})")
    if sum(map(bool, (a.line_edits, a.edits, a.diff))) != 1:
        raise ToolError("provide exactly one of 'line_edits' (preferred), 'edits' or 'diff'")
    if a.line_edits:
        diff = line_edits_to_diff(ctx, base, a.line_edits)
    elif a.edits:
        diff = edits_to_diff(ctx, base, a.edits)
    else:
        diff = a.diff if a.diff.endswith("\n") else a.diff + "\n"
    try:
        checked = ctx.repo.check_patch(base, diff)
    except RepoError as e:
        raise ToolError(str(e)) from e
    key = ctx.idempotency_key or f"{inv.id}:proposal:{checked['diff_sha256'][:16]}"
    existing = ctx.s.scalar(select(PatchProposal).where(PatchProposal.proposal_key == key))
    if existing is None:
        n = ctx.s.scalar(select(func.count()).select_from(PatchProposal).where(PatchProposal.investigation_id == inv.id)) or 0
        if n >= inv.budget.get("max_patch_proposals", 2):
            raise ToolError("patch proposal limit for this investigation reached")
        for old in ctx.s.scalars(select(PatchProposal).where(PatchProposal.investigation_id == inv.id, PatchProposal.status == "pending")):
            old.status = "superseded"
        existing = PatchProposal(id=f"prop_{checked['diff_sha256'][:12]}_{inv.id[-6:]}", proposal_key=key, investigation_id=inv.id,
                                 project_id=ctx.project_id, base_commit=base, diff=diff, diff_sha256=checked["diff_sha256"],
                                 files=checked["files"], summary=a.summary, rationale=a.rationale, expected_benefit=a.expected_benefit,
                                 verification_profiles=a.verification_profiles, evidence_ids=a.evidence_ids, memory_ids=a.memory_ids,
                                 status="pending", expires_at=utcnow() + timedelta(seconds=app_config().agent.approval_timeout_s))
        ctx.s.add(existing)
        ctx.s.flush()
    return ToolResult({"proposal_id": existing.id, "base_commit": base, "diff_sha256": existing.diff_sha256, "files": existing.files,
                       "status": existing.status, "next": "waiting for human approval of this exact diff"},
                      "proposal", f"patch proposal {existing.id} on {base[:12]} touching {', '.join(existing.files)}",
                      {"proposal_id": existing.id, "diff_sha256": existing.diff_sha256})


register(Tool("propose_patch", "Propose a fix. Prefer 'line_edits': replace line ranges you saw in read_source (at the base revision) "
              "with plain new code; ranges must not overlap. The server builds the unified diff. Nothing is applied: a human must approve "
              "this exact diff first.",
              ProposeArgs, _propose, needs_investigation=True, side_effect="write"))


def _unified(ctx: ToolContext, base: str, new_files: dict[str, str]) -> str:
    import difflib

    out = []
    for path, new_text in new_files.items():
        old_text = ctx.repo.read_file(base, path).decode()
        out.extend(difflib.unified_diff(old_text.splitlines(keepends=True), new_text.splitlines(keepends=True),
                                        fromfile=f"a/{path}", tofile=f"b/{path}"))
    diff = "".join(out)
    if not diff:
        raise ToolError("the edits do not change anything")
    return diff if diff.endswith("\n") else diff + "\n"




def _lines_read(ctx: ToolContext, base: str, path: str) -> set[int]:
    """Line numbers of `path` at `base` that read_source has shown in this investigation."""
    seen: set[int] = set()
    if ctx.investigation is None:
        return seen
    for a in ctx.s.scalars(select(Action).where(Action.investigation_id == ctx.investigation.id, Action.tool == "read_source",
                                                Action.status == "done")):
        r = a.result or {}
        if r.get("path") != path or r.get("revision") != base or "-" not in str(r.get("lines", "")):
            continue
        lo, hi = (int(x) for x in str(r["lines"]).split("-", 1))
        seen.update(range(lo, hi + 1))
    return seen


def line_edits_to_diff(ctx: ToolContext, base: str, edits: list[LineEdit]) -> str:
    by_path: dict[str, list[LineEdit]] = {}
    for e in edits:
        by_path.setdefault(e.path, []).append(e)
    new_files = {}
    for path, items in by_path.items():
        try:
            lines = ctx.repo.read_file(base, path).decode().splitlines(keepends=True)
        except RepoError as err:
            raise ToolError(str(err)) from err
        items = sorted(items, key=lambda e: e.start_line)
        for prev, cur in zip(items, items[1:]):
            if cur.start_line <= prev.end_line:
                raise ToolError(f"line_edits for {path} overlap ({prev.start_line}-{prev.end_line} and {cur.start_line}-{cur.end_line})")
        for e in reversed(items):
            if e.end_line < e.start_line or e.end_line > len(lines):
                raise ToolError(f"line range {e.start_line}-{e.end_line} is outside {path} ({len(lines)} lines at {base[:12]})")
            missing = set(range(e.start_line, e.end_line + 1)) - _lines_read(ctx, base, path)
            if missing:   # line numbers must come from numbered read_source output, not be inferred from a diff
                raise ToolError(f"line_edits for {path} lines {e.start_line}-{e.end_line}: you have not read lines {min(missing)}-"
                                f"{max(missing)} at {base[:12]}. Call read_source on {path} at revision 'candidate' first and use "
                                "its line numbers (diff hunk numbers are not reliable for this).")
            if re.search(r"^\s*\d+\| ", e.replacement, re.M):
                raise ToolError("replacement contains read_source line-number prefixes ('  80| '); send plain code only")
            repl = e.replacement if e.replacement.endswith("\n") or not e.replacement else e.replacement + "\n"
            lines[e.start_line - 1: e.end_line] = [repl] if repl else []
        new_files[path] = "".join(lines)
    return _unified(ctx, base, new_files)


def edits_to_diff(ctx: ToolContext, base: str, edits: list[Edit]) -> str:
    """Apply exact-match replacements to files at `base` and return a unified diff."""
    import difflib

    by_path: dict[str, str] = {}
    for e in edits:
        try:
            text = by_path.get(e.path) or ctx.repo.read_file(base, e.path).decode()
        except RepoError as err:
            raise ToolError(str(err)) from err
        n = text.count(e.old)
        if n != 1:
            near = difflib.get_close_matches(e.old.strip().splitlines()[0] if e.old.strip() else "", text.splitlines(), n=2, cutoff=0.6)
            hint = f"; closest existing lines: {near}" if near else ""
            raise ToolError(f"edit for {e.path}: 'old' text occurs {n} times at {base[:12]} (must be exactly once){hint}. "
                            "Copy it exactly from read_source output without the line-number prefix.")
        by_path[e.path] = text.replace(e.old, e.new, 1)
    return _unified(ctx, base, by_path)


# ----------------------------------------------------------------------------- conclude (agent-only, terminal)
class ConcludeArgs(BaseModel):
    outcome: Literal["diagnosed", "inconclusive", "escalate"]
    diagnosis: str = Field(max_length=3000, description="what is wrong and why, citing evidence ids like [E3]")
    root_cause: str | None = Field(default=None, max_length=600)
    evidence_ids: list[str] = []
    unresolved_questions: list[str] = Field(default=[], max_length=10)
    confidence: Literal["low", "medium", "high"] = "medium"


NO_FIX_PUSHBACK = ("You diagnosed the cause but proposed no fix. If the fix is a change inside the repository, call propose_patch "
                   "(read the affected lines at candidate first). If it needs something outside the repository (an asset, "
                   "provisioning, or a decision), conclude with outcome 'escalate' and say what is needed. This check is applied once.")


def _no_fix_attempted(ctx: ToolContext) -> bool:
    """True the first time an investigation tries to conclude 'diagnosed' with patch budget left and no proposal attempted."""
    inv = ctx.investigation
    proposals = ctx.s.scalar(select(func.count()).select_from(PatchProposal).where(PatchProposal.investigation_id == inv.id)) or 0
    if proposals or inv.budget.get("max_patch_proposals", 2) < 1:
        return False
    earlier = ctx.s.scalars(select(Action).where(Action.investigation_id == inv.id, Action.tool.in_(["conclude", "propose_patch"]),
                                                 Action.status == "done")).all()
    return not any(x.tool == "propose_patch" or (x.result or {}).get("error") == NO_FIX_PUSHBACK for x in earlier)


def _conclude(ctx: ToolContext, a: ConcludeArgs) -> ToolResult:
    bad = sorted(set(a.evidence_ids) - _evidence_ids(ctx))
    if bad:
        raise ToolError(f"unknown evidence ids {bad}")
    if a.outcome == "diagnosed" and not a.evidence_ids:
        raise ToolError("a diagnosis must cite at least one evidence id")
    cited = set(re.findall(r"\bE\d+\b", a.diagnosis))
    if cited - _evidence_ids(ctx):
        raise ToolError(f"diagnosis cites unknown evidence {sorted(cited - _evidence_ids(ctx))}")
    if a.outcome == "diagnosed" and _no_fix_attempted(ctx):
        raise ToolError(NO_FIX_PUSHBACK)
    ctx.investigation.diagnosis = a.model_dump()
    return ToolResult({"accepted": True})


register(Tool("conclude", "Finish the investigation with a diagnosis (or an explicit inconclusive/escalate outcome), "
              "cited evidence ids and unresolved questions.", ConcludeArgs, _conclude, mcp=False, needs_investigation=True, side_effect="write"))
