"""Isolated job runner for registered validation profiles.

Submission is idempotent by `job_key`:
  1. the job row is inserted (unique job_key) and committed *before* anything is started;
  2. the container is started with a deterministic name (`sops-<job_id>`), so a retried
     submission after a crash finds the existing container instead of starting a second one.

Jobs run detached, so they keep running while a SiliconOps worker restarts; a new worker
continues polling the same job id. Containers run with no network, a read-only root and
source mount, dropped capabilities, no-new-privileges, CPU/memory/pid limits, an unprivileged
user, and no credentials. The fixture repository is trusted; containers alone are not a
complete boundary for hostile code (see docs/threat-model.md).
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from siliconops.common import new_id, store_artifact, utcnow
from siliconops.db.models import Job
from siliconops.repos import repo_for
from siliconops.settings import ProfileConfig, app_config, resolve, settings

LOG_TAIL_BYTES = 64_000
TERMINAL = {"succeeded", "failed", "timed_out", "cancelled", "lost"}


class RunnerError(Exception):
    pass


class ParamError(RunnerError):
    pass


# ---------------------------------------------------------------------------- profile validation
def validate_params(profile: ProfileConfig, params: dict | None) -> dict:
    params = dict(params or {})
    unknown = set(params) - set(profile.params)
    if unknown:
        raise ParamError(f"unknown parameter(s) {sorted(unknown)}; allowed: {sorted(profile.params)}")
    out = {}
    for name, spec in profile.params.items():
        v = params.get(name, spec.default)
        if isinstance(v, bool) or not isinstance(v, int):
            raise ParamError(f"{name} must be an integer")
        if not (spec.min <= v <= spec.max):
            raise ParamError(f"{name}={v} outside the allowed range {spec.min}..{spec.max}")
        out[name] = v
    return out


def build_argv(profile: ProfileConfig, params: dict) -> list[str]:
    argv = list(profile.argv)
    for name, spec in profile.params.items():
        argv += [spec.flag, str(params[name])]
    return argv + ["--out", "/out"]


def get_profile(project_id: str, name: str) -> ProfileConfig:
    profiles = app_config().project(project_id).profiles
    if name not in profiles:
        raise ParamError(f"unknown validation profile {name!r}; registered: {sorted(profiles)}")
    return profiles[name]


# ---------------------------------------------------------------------------- docker helpers
def _docker(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)


def _container(job_id: str) -> str:
    return f"sops-{job_id}"


def _image_id(image: str) -> str:
    r = _docker("image", "inspect", "--format", "{{.Id}}", image)
    if r.returncode != 0:
        raise RunnerError(f"runner image {image!r} not available: {r.stderr.strip()[:200]}")
    return r.stdout.strip()


def _inspect(name: str) -> dict | None:
    r = _docker("inspect", "--format", "{{json .State}}", name)
    if r.returncode != 0:
        return None
    return json.loads(r.stdout)


def _parse_ts(s: str | None) -> datetime | None:
    if not s or s.startswith("0001-"):
        return None
    s = s.rstrip("Z")
    if "." in s:
        head, frac = s.split(".", 1)
        s = f"{head}.{frac[:6]}"
    return datetime.fromisoformat(s + "+00:00")


def job_dir(job_id: str) -> Path:
    return settings().var / "jobs" / job_id


# ---------------------------------------------------------------------------- submit / poll / cancel
def submit(s: Session, *, job_key: str, project_id: str, investigation_id: str | None, source: str, profile: str,
           revision: str, params: dict | None) -> Job:
    """Create-or-return the job for `job_key` and make sure its container has been started."""
    pcfg = get_profile(project_id, profile)
    clean = validate_params(pcfg, params)
    repo = repo_for(project_id)
    if not repo.is_reachable(revision):
        raise RunnerError(f"revision {revision[:12]} is not an allowed commit")
    rcfg = app_config().project(project_id).runner

    existing = s.scalar(select(Job).where(Job.job_key == job_key))
    if existing is None:
        job_id = new_id("job")
        s.execute(insert(Job).values(
            id=job_id, job_key=job_key, project_id=project_id, investigation_id=investigation_id, source=source,
            profile=profile, revision=revision, params=clean, argv=build_argv(pcfg, clean),
            runner={"backend": rcfg.backend, "image": rcfg.image, "image_id": _image_id(rcfg.image), "cpus": rcfg.cpus,
                    "memory_mb": rcfg.memory_mb, "pids_limit": rcfg.pids_limit, "timeout_s": pcfg.timeout_s, "network": "none"},
            status="submitting", artifact_ids=[], submit_attempts=0,
        ).on_conflict_do_nothing(index_elements=["job_key"]))
        s.commit()                                   # durable before any side effect
        existing = s.scalar(select(Job).where(Job.job_key == job_key))
    if existing.params != clean or existing.profile != profile or existing.revision != revision:
        raise RunnerError(f"job key {job_key} already used for a different request")
    if existing.status == "submitting":
        _start(s, existing, pcfg)
    return existing


def _has_slot(s: Session, job: Job) -> bool:
    """FIFO admission: start only if a slot is free and no older job of this project is waiting."""
    rcfg = app_config().project(job.project_id).runner
    running = s.scalar(select(func.count()).select_from(Job).where(Job.project_id == job.project_id, Job.status == "running")) or 0
    older = s.scalar(select(func.count()).select_from(Job).where(Job.project_id == job.project_id, Job.status == "submitting",
                                                                 Job.submitted_at < job.submitted_at)) or 0
    return running < rcfg.max_concurrent_jobs and older == 0


def _start(s: Session, job: Job, pcfg: ProfileConfig) -> None:
    name = _container(job.id)
    state = _inspect(name)
    if state is None and not _has_slot(s, job):
        s.commit()                                    # stays queued ("submitting"); poll() retries
        return
    job.submit_attempts += 1
    if state is None:
        rcfg = app_config().project(job.project_id).runner
        src = repo_for(job.project_id).export(job.revision)
        out = job_dir(job.id) / "out"
        out.mkdir(parents=True, exist_ok=True)
        out.chmod(0o777)                              # container user 10001 writes here
        args = ["run", "-d", "--name", name, "--label", f"siliconops.job_id={job.id}",
                "--network", "none", "--cpus", str(rcfg.cpus), "--memory", f"{rcfg.memory_mb}m",
                "--pids-limit", str(rcfg.pids_limit), "--read-only", "--tmpfs", "/tmp:rw,size=256m",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "10001:10001",
                "-e", f"SOPS_CPUS={int(rcfg.cpus)}", "-e", "HOME=/tmp",
                "--mount", f"type=bind,source={src},target=/work,readonly",
                "--mount", f"type=bind,source={out},target=/out"]
        for m in rcfg.mounts:
            args += ["--mount", f"type=bind,source={resolve(m.source)},target={m.target},readonly"]
        args += [job.runner["image_id"], *job.argv]
        r = _docker(*args, timeout=120)
        if r.returncode != 0 and "already in use" not in r.stderr:   # name conflict == started by an earlier attempt
            job.status = "failed"
            job.result = {"status": "error", "error": {"code": "runner_start_failed", "message": r.stderr.strip()[:500]}}
            job.finished_at = utcnow()
            s.commit()
            return
    job.status = "running"
    job.container = name
    s.commit()


def poll(s: Session, job_id: str) -> Job:
    """Advance a job's state from its container. Safe to call repeatedly and from any worker."""
    job = s.get(Job, job_id, with_for_update=True)
    if job is None:
        raise RunnerError(f"unknown job {job_id}")
    if job.status in TERMINAL:
        return job
    if job.status == "submitting":
        _start(s, job, get_profile(job.project_id, job.profile))
        return job
    state = _inspect(_container(job.id))
    if state is None:
        out = job_dir(job.id) / "out" / "results.json"
        if out.exists():
            _collect(s, job, None, 0)
        else:
            job.status, job.finished_at = "lost", utcnow()
            job.result = {"status": "error", "error": {"code": "container_lost", "message": "container disappeared without results"}}
            s.commit()
        return job
    started = _parse_ts(state.get("StartedAt"))
    if started and not job.started_at:
        job.started_at = started
    if state.get("Running"):
        if started and utcnow() > started + timedelta(seconds=job.runner["timeout_s"]):
            _docker("kill", _container(job.id))
            _collect(s, job, state, None, timed_out=True)
        else:
            s.commit()
        return job
    _collect(s, job, state, state.get("ExitCode"))
    return job


def _collect(s: Session, job: Job, state: dict | None, exit_code: int | None, timed_out: bool = False) -> None:
    out = job_dir(job.id) / "out"
    name = _container(job.id)
    logs = _docker("logs", "--tail", "400", name).stdout[-LOG_TAIL_BYTES:] if state is not None else ""
    base = f"{job.project_id}/jobs/{job.id}"
    ids = []
    a = store_artifact(s, project_id=job.project_id, investigation_id=job.investigation_id, kind="job_log",
                       rel_path=f"{base}/stdout.log", content=logs.encode(), media_type="text/plain", artifact_id=f"art_{job.id}_log")
    ids.append(a.id)
    result: dict = {}
    rpath = out / "results.json"
    limit = get_profile(job.project_id, job.profile).output_limit_kb * 1024
    if rpath.exists():
        raw = rpath.read_bytes()
        if len(raw) > limit:
            result = {"status": "error", "error": {"code": "output_limit_exceeded", "message": f"results.json is {len(raw)} bytes"}}
        else:
            try:
                result = json.loads(raw)
            except ValueError:
                result = {"status": "error", "error": {"code": "results_unparsable", "message": "results.json is not valid JSON"}}
            a = store_artifact(s, project_id=job.project_id, investigation_id=job.investigation_id, kind="job_results",
                               rel_path=f"{base}/results.json", source=rpath, media_type="application/json", artifact_id=f"art_{job.id}_results")
            ids.append(a.id)
    lpath = out / "logits.npy"
    if lpath.exists():
        a = store_artifact(s, project_id=job.project_id, investigation_id=job.investigation_id, kind="logits",
                           rel_path=f"{base}/logits.npy", source=lpath, artifact_id=f"art_{job.id}_logits")
        ids.append(a.id)
    if not result:
        result = {"status": "error", "error": {"code": "no_results", "message": "job produced no results.json"}}
    job.result = result
    job.artifact_ids = ids
    job.exit_code = exit_code
    if state:
        st, fin = _parse_ts(state.get("StartedAt")), _parse_ts(state.get("FinishedAt"))
        job.started_at = job.started_at or st
        if st and fin and fin > st:
            job.compute_seconds = (fin - st).total_seconds()
    job.finished_at = utcnow()
    job.status = "timed_out" if timed_out else ("succeeded" if exit_code == 0 and result.get("status") == "ok" else "failed")
    s.commit()
    _docker("rm", "-f", name)


def cancel(s: Session, job_id: str) -> Job:
    """Stop the container and record the job as cancelled (idempotent)."""
    job = s.get(Job, job_id, with_for_update=True)
    if job is None or job.status in TERMINAL:
        return job
    _docker("kill", _container(job.id))
    state = _inspect(_container(job.id))
    _collect(s, job, state, None)
    job.status = "cancelled"
    job.result = {**(job.result or {}), "cancelled": True}
    s.commit()
    _docker("rm", "-f", _container(job.id))
    return job


def summarize(job: Job) -> dict:
    """Compact, model-facing summary of a job and its metrics."""
    r = job.result or {}
    out = {"job_id": job.id, "profile": job.profile, "revision": job.revision, "params": job.params, "status": job.status,
           "compute_seconds": round(job.compute_seconds, 1) if job.compute_seconds else None, "artifacts": job.artifact_ids}
    if r.get("status") == "error":
        out["error"] = r.get("error")
        return out
    keep = ("device_requested", "device_actual", "dtype", "threads", "batch_size", "num_images", "torch_version", "inferlab_version")
    out["environment"] = {k: r.get(k) for k in keep if k in r}
    if "throughput" in r:
        t = r["throughput"]
        out["throughput"] = {"mean_images_per_s": round(t["mean"], 2), "stdev": round(t["stdev"], 2),
                             "per_pass": [round(x, 2) for x in t["images_per_s"]]}
    if "stage_seconds" in r:
        out["stage_seconds"] = {k: round(v, 3) for k, v in r["stage_seconds"].items()}
    if "latency_ms" in r:
        out["latency_ms"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r["latency_ms"].items()}
    if "correctness" in r:
        c = r["correctness"]
        out["correctness"] = {"logits_sha256": c.get("logits_sha256", "")[:16], "finite": c.get("finite"),
                              "candidate_config_tolerance": {"atol": c.get("atol"), "rtol": c.get("rtol")}}
    if "smoke" in r:
        out["smoke"] = r["smoke"]
    return out
