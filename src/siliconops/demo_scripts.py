"""Scripted providers for plumbing tests and offline demos. These are NOT the agent: each script
already knows the answer and exists only to exercise the workflow, MCP tools, jobs, approvals,
verification and reporting without model calls. Registered only when SILICONOPS_ALLOW_SCRIPTED=1.
"""
from __future__ import annotations

import os
import re

from siliconops.agent import loop
from siliconops.llm.scripted import ScriptedProvider, tool_results
from siliconops.repos import repo_for


def _job_ids(messages: list[dict]) -> list[str]:
    return [r["job_id"] for r in tool_results(messages) if isinstance(r, dict) and r.get("job_id") and r.get("profile")]


def _evidence(messages: list[dict]) -> list[str]:
    return [r["evidence_id"] for r in tool_results(messages) if isinstance(r, dict) and r.get("evidence_id")]


def _revert_diff(path: str):
    def step(messages: list[dict]) -> dict:
        repo = repo_for("inferlab")
        text = messages[0]["content"][0]["text"]
        base = re.search(r"Base \(.*?\) = ([0-9a-f]{40})", text).group(1)
        cand = re.search(r"Candidate \(.*?\) = ([0-9a-f]{40})", text).group(1)
        diff = repo.diff(cand, base, [path])["diff"]
        ev = _evidence(messages)
        return {"tool": "propose_patch", "input": {
            "diff": diff, "base": "candidate", "summary": f"Restore the known-good {path}",
            "rationale": f"The regression is introduced in {path} {ev[:3]}; restore that file only.",
            "expected_benefit": "Throughput back to the known-good level with identical outputs.",
            "verification_profiles": ["throughput", "correctness"], "evidence_ids": ev[:3]}}
    return step


def throughput_script() -> ScriptedProvider:
    return ScriptedProvider([
        {"tool": "compare_commits", "input": {}},
        {"tool": "submit_validation", "input": {"profile": "throughput", "revision": "base", "params": {"batch_size": 8, "iterations": 3}}},
        {"tool": "submit_validation", "input": {"profile": "throughput", "revision": "candidate", "params": {"batch_size": 8, "iterations": 3}}},
        lambda m: {"tool": "compare_runs", "input": {"baseline_job_id": _job_ids(m)[0], "candidate_job_id": _job_ids(m)[1]}},
        {"tool": "read_source", "input": {"path": "inferlab/bench.py", "revision": "candidate", "start_line": 80, "end_line": 100}},
        lambda m: {"tool": "record_hypotheses", "input": {"hypotheses": [
            {"id": "H1", "statement": "decoding moved into the timed loop", "status": "supported", "evidence_ids": _evidence(m)[-2:]}]}},
        _revert_diff("inferlab/bench.py"),
        lambda m: {"tool": "conclude", "input": {
            "outcome": "diagnosed", "diagnosis": f"Scripted plumbing test conclusion citing {_evidence(m)[-1]}.",
            "root_cause": "image decoding inside the timed batch loop", "evidence_ids": _evidence(m)[-3:],
            "unresolved_questions": [], "confidence": "high"}},
    ], model_id="scripted/throughput-plumbing")


def register() -> None:
    if os.environ.get("SILICONOPS_ALLOW_SCRIPTED") == "1":
        loop.SCRIPTS["throughput-plumbing"] = throughput_script()
