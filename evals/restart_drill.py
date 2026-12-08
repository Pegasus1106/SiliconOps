"""Controlled worker-restart drills.

Each drill starts a fresh worker (optionally armed with a crash point), runs one complete
investigation with the scripted plumbing provider (no model spend), auto-approves the proposal,
restarts the worker whenever it dies, and then checks the durable-execution invariants:

  * every job key maps to exactly one job and that job's container was started once;
  * every turn has exactly one recorded decision;
  * the approved patch produced exactly one patched ref, applied once;
  * the investigation reached the expected outcome.

    python evals/restart_drill.py --runs 10
Results: var/evals/restart-drills-<timestamp>.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from sqlalchemy import func, select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from siliconops.db.models import Action, Investigation, Job, PatchProposal  # noqa: E402
from siliconops.db.session import session_scope  # noqa: E402
from siliconops.repos import repo_for  # noqa: E402

KINDS = ["kill_during_job_wait", "after_job_submit", "after_patch_ref", "kill_during_approval_wait", "after_model_call"]


class Worker:
    def __init__(self, log: Path):
        self.proc: subprocess.Popen | None = None
        self.log = log
        self.starts = 0

    def start(self, crash_at: str | None) -> None:
        env = {**os.environ, "SILICONOPS_ALLOW_SCRIPTED": "1"}
        env.pop("SILICONOPS_CRASH_AT", None)
        if crash_at:
            env["SILICONOPS_CRASH_AT"] = crash_at
        self.proc = subprocess.Popen([sys.executable, "-m", "siliconops.worker"], cwd=ROOT, env=env,
                                     stdout=open(self.log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
        self.starts += 1

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def kill9(self) -> None:
        if self.alive():
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()

    def stop(self) -> None:
        if self.alive():
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.kill9()


def invariants(inv_id: str) -> dict:
    with session_scope() as s:
        inv = s.get(Investigation, inv_id)
        jobs = s.scalars(select(Job).where(Job.investigation_id == inv_id)).all()
        turns = s.execute(select(Action.turn, func.count()).where(Action.investigation_id == inv_id).group_by(Action.turn)).all()
        props = s.scalars(select(PatchProposal).where(PatchProposal.investigation_id == inv_id)).all()
        refs = repo_for(inv.project_id)._git("for-each-ref", "--format=%(refname)", f"refs/siliconops/{inv_id}/").stdout.decode().split()
        keys = [j.job_key for j in jobs]
        return {
            "outcome": inv.outcome, "reason": inv.outcome_reason,
            "jobs": len(jobs), "duplicate_job_keys": len(keys) - len(set(keys)),
            "jobs_started_more_than_once": [j.id for j in jobs if j.submit_attempts > 1],
            "max_submit_attempts": max((j.submit_attempts for j in jobs), default=0),
            "turns_with_multiple_decisions": [t for t, n in turns if n > 1],
            "applied_proposals": sum(1 for p in props if p.status == "applied"), "patched_refs": len(refs),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--api", default=os.environ.get("SILICONOPS_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    token = os.environ["SILICONOPS_TOKEN"]
    c = httpx.Client(base_url=a.api, headers={"Authorization": f"Bearer {token}"}, timeout=60)
    rng = random.Random(a.seed)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "var" / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    drill_dir = ROOT / "var" / "drills"
    results = []
    for i in range(a.runs):
        kind = KINDS[i % len(KINDS)]
        for m in drill_dir.glob("*.crashed"):
            m.unlink()
        crash_at = kind if kind in ("after_job_submit", "after_patch_ref", "after_model_call") else None
        w = Worker(ROOT / "var" / "logs" / f"drill-{stamp}-{i}.log")
        w.start(crash_at)
        time.sleep(4)
        inv = c.post("/investigations", json={
            "project_id": "inferlab", "base_ref": "main", "candidate_ref": "release/1.3-loader", "use_memory": False,
            "symptom": "Throughput dropped between main and release/1.3-loader (restart drill).",
            "idempotency_key": f"drill-{stamp}-{i}", "provider": "scripted:throughput-plumbing"}).json()["id"]
        t0, killed, approved, crashes = time.time(), False, False, 0
        kill_after = rng.uniform(4, 12)
        while time.time() - t0 < 900:
            if not w.alive():
                crashes += 1
                w.start(None)                      # restart without the crash point
                time.sleep(3)
            st = c.get(f"/investigations/{inv}").json()
            if kind == "kill_during_job_wait" and not killed and st["status"] == "running_job" and time.time() - t0 > kill_after:
                w.kill9()
                killed, crashes = True, crashes + 1
                time.sleep(5)
                w.start(None)
            if st["status"] == "awaiting_approval" and st["pending_proposals"] and not approved:
                if kind == "kill_during_approval_wait" and not killed:
                    w.kill9()
                    killed, crashes = True, crashes + 1
                    time.sleep(10)
                    w.start(None)
                    time.sleep(4)
                p = st["pending_proposals"][0]
                r = c.post(f"/investigations/{inv}/decisions", json={"proposal_id": p["id"], "diff_sha256": p["diff_sha256"], "decision": "approve"})
                approved = r.status_code == 200
            if st["outcome"]:
                break
            time.sleep(1.5)
        w.stop()
        inv_checks = invariants(inv)
        ok = (inv_checks["outcome"] == "resolved" and inv_checks["duplicate_job_keys"] == 0 and not inv_checks["jobs_started_more_than_once"]
              and not inv_checks["turns_with_multiple_decisions"] and inv_checks["applied_proposals"] == 1 and inv_checks["patched_refs"] == 1
              and crashes >= 1)
        rec = {"run": i, "drill": kind, "investigation_id": inv, "worker_crashes": crashes, "worker_starts": w.starts,
               "seconds": round(time.time() - t0, 1), "passed": ok, **inv_checks}
        results.append(rec)
        print(json.dumps(rec), flush=True)
    summary = {"created_utc": stamp, "runs": len(results), "passed": sum(r["passed"] for r in results), "results": results}
    path = out_dir / f"restart-drills-{stamp}.json"
    path.write_text(json.dumps(summary, indent=2))
    print(f"\n{summary['passed']}/{summary['runs']} drills passed -> {path}")
    return 0 if summary["passed"] == summary["runs"] else 1


if __name__ == "__main__":
    sys.exit(main())
