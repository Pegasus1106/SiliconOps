"""Pure logic: run comparison, skill selection, context compaction, MCP schema."""
from __future__ import annotations

import json

import numpy as np
import pytest

from siliconops import analysis
from siliconops.agent.skills import load_skills, select_skill


def _res(passes, data=0.01, compute=6.0):
    return {"throughput": {"images_per_s": passes}, "stage_seconds": {"data": data, "compute": compute}}


def test_throughput_ratio_and_separation():
    t = analysis.compare_throughput(_res([32.0, 31.8, 32.1]), _res([28.0, 28.5, 27.9], data=2.4, compute=4.4))
    assert t["ratio"] == pytest.approx(28.133 / 31.967, rel=1e-3)
    assert t["passes_separated"] is True
    assert t["stage_seconds"]["data"]["delta"] == pytest.approx(2.39, abs=1e-3)


def test_overlapping_runs_are_not_reported_as_separated():
    assert analysis.compare_throughput(_res([30, 32, 31]), _res([31.5, 29.5, 30.5]))["passes_separated"] is False


def test_incompatible_runs_are_rejected():
    a = {"project_id": "p", "runner": {"image_id": "x", "cpus": 2, "memory_mb": 1}, "params": {"batch_size": 8}}
    assert analysis.incompatibility(a, {**a, "params": {"batch_size": 16}})
    assert analysis.incompatibility(a, {**a, "runner": {"image_id": "y", "cpus": 2, "memory_mb": 1}})
    assert analysis.incompatibility(a, dict(a)) is None


def test_logits_use_the_supplied_frozen_tolerance(tmp_path):
    ref = np.random.default_rng(0).normal(size=(4, 10)).astype(np.float32)
    np.save(tmp_path / "a.npy", ref)
    np.save(tmp_path / "b.npy", ref + 0.05)
    strict = analysis.compare_logits(tmp_path / "a.npy", tmp_path / "b.npy", 1e-4, 1e-3)
    loose = analysis.compare_logits(tmp_path / "a.npy", tmp_path / "b.npy", 5e-2 + 1e-6, 5e-2)
    assert not strict["within_tolerance"] and loose["within_tolerance"]
    assert strict["max_abs_error"] == pytest.approx(0.05, abs=1e-5)


def test_skill_selection_and_versioning():
    sk = load_skills()
    assert select_skill("throughput dropped by 12%").name == "investigate-throughput-regression"
    assert select_skill("model weights fail to load").name == "investigate-correctness-failure"
    assert all(len(s.sha256) == 64 and s.version for s in sk.values())
    with pytest.raises(KeyError):
        select_skill("x", requested="nonexistent")


def test_tool_specs_are_valid_converse_json_schemas():
    from siliconops.agent.loop import tool_specs

    for spec in tool_specs(load_skills()["investigate-throughput-regression"]):
        ts = spec["toolSpec"]
        assert ts["name"] and ts["description"] and ts["inputSchema"]["json"]["type"] == "object"
        json.dumps(ts)


def test_mcp_tool_list_has_control_fields_and_never_offers_shell():
    from siliconops.adapters.mcp_server import tool_list

    tools = {t.name: t for t in tool_list()}
    assert {"submit_validation", "compare_runs", "apply_patch", "search_memory"} <= set(tools)
    assert not {"conclude", "record_hypotheses", "run_shell"} & set(tools)
    for t in tools.values():
        assert "project_id" in t.input_schema["required"]
    assert {"proposal_id", "approval_id"} <= set(tools["apply_patch"].input_schema["required"])


def test_context_compaction_keeps_evidence_ids(s, investigation):
    from siliconops.agent.context import build_messages
    from siliconops.db.models import Action

    big = {"evidence_id": "E1", "_summary": "diff summary", "diff": "x" * 20000}
    for t in range(8):
        s.add(Action(investigation_id=investigation.id, action_key=f"{investigation.id}:{t}", turn=t, kind="tool_call",
                     tool="compare_commits", tool_use_id=f"tu{t}", args={}, status="done",
                     assistant_content=[{"toolUse": {"toolUseId": f"tu{t}", "name": "compare_commits", "input": {}}}],
                     result={**big, "evidence_id": f"E{t + 1}"}))
    s.flush()
    msgs = build_messages(s, investigation, char_budget=60000)
    assert len(json.dumps(msgs)) < 120000
    results = [b["toolResult"]["content"][0]["json"] for m in msgs if m["role"] == "user" for b in m["content"] if "toolResult" in b]
    assert [r["evidence_id"] for r in results] == [f"E{i}" for i in range(1, 9)]       # every evidence id survives
    assert "note" in results[0] and "diff" not in results[0]                             # old result compacted
    assert "diff" in results[-1]                                                         # recent result intact
    roles = [m["role"] for m in msgs]
    assert all(a != b for a, b in zip(roles, roles[1:]))                                 # strict alternation for Converse


def test_long_source_in_tool_results_is_sent_as_plain_text():
    from siliconops.agent.context import _result_block
    from siliconops.db.models import Action

    code = "\n".join(f'{i:4d}| x = d["k{i}"]' for i in range(1, 40))
    blk = _result_block(Action(tool_use_id="abcDEF123", result={"path": "a.py", "content": code, "evidence_id": "E1"}), compact=False)
    content = blk["toolResult"]["content"]
    assert content[0]["json"]["content"].startswith("(in the 'content' text block")
    assert content[1]["text"].endswith(code) and content[0]["json"]["path"] == "a.py"


def test_runs_of_different_profiles_are_not_compared():
    from siliconops.analysis import incompatibility

    job = {"project_id": "inferlab", "runner": {"image_id": "sha256:x", "cpus": 2, "memory_mb": 3072}, "params": {"batch_size": 8}}
    assert "different profiles" in incompatibility({**job, "profile": "correctness"}, {**job, "profile": "smoke"})
    assert incompatibility({**job, "profile": "correctness"}, {**job, "profile": "correctness"}) is None


def test_memory_tool_is_not_offered_when_memory_is_disabled():
    from types import SimpleNamespace

    from siliconops.agent.loop import tool_specs
    from siliconops.agent.skills import load_skills

    skill = load_skills()["investigate-correctness-failure"]
    names = lambda inv: {t["toolSpec"]["name"] for t in tool_specs(skill, inv)}  # noqa: E731
    assert "search_memory" not in names(SimpleNamespace(use_memory=False))
    assert "search_memory" in names(SimpleNamespace(use_memory=True))
