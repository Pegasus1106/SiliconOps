"""Approval binding, patch idempotency, budget ledger, memory lifecycle and compatibility."""
from __future__ import annotations

from datetime import timedelta

import pytest

from siliconops import budget, memory, services
from siliconops.common import utcnow
from siliconops.db.models import Approval, Memory, ModelCall, PatchProposal
from siliconops.llm.base import Usage
from siliconops.llm.pricing import Price
from siliconops.repos import repo_for
from siliconops.tools import ToolError


def _fix_diff(inv) -> str:
    return repo_for("inferlab").diff(inv.candidate_commit, inv.base_commit, ["inferlab/bench.py"])["diff"]


def _proposal(s, inv, diff=None, pid="prop_test"):
    diff = diff or _fix_diff(inv)
    p = PatchProposal(id=f"{pid}_{inv.id[-6:]}", proposal_key=f"{inv.id}:{pid}", investigation_id=inv.id, project_id="inferlab",
                      base_commit=inv.candidate_commit, diff=diff, diff_sha256=repo_for("inferlab").diff_hash(diff), files=["inferlab/bench.py"],
                      summary="restore", rationale="r", expected_benefit="e", verification_profiles=["throughput"], evidence_ids=["E1"],
                      status="pending", expires_at=utcnow() + timedelta(hours=1))
    s.add(p)
    s.flush()
    return p


def _decide(s, inv, p, **kw):
    args = dict(investigation_id=inv.id, proposal_id=p.id, diff_sha256=p.diff_sha256, base_commit=p.base_commit,
                decision="approve", decider="reviewer", comment=None)
    args.update(kw)
    return services.record_decision(s, **args)


# ---------------------------------------------------------------- approval binding
def test_approval_requires_the_exact_diff_hash(s, investigation):
    p = _proposal(s, investigation)
    with pytest.raises(services.DecisionError, match="hash"):
        _decide(s, investigation, p, diff_sha256="f" * 64)


def test_approval_requires_the_same_base_commit(s, investigation):
    p = _proposal(s, investigation)
    with pytest.raises(services.DecisionError, match="base commit"):
        _decide(s, investigation, p, base_commit=investigation.base_commit)


def test_expired_proposal_cannot_be_approved(s, investigation):
    p = _proposal(s, investigation)
    p.expires_at = utcnow() - timedelta(seconds=1)
    with pytest.raises(services.DecisionError, match="expired"):
        _decide(s, investigation, p)


def test_one_decision_per_proposal_and_identical_replay_is_idempotent(s, investigation):
    p = _proposal(s, investigation)
    first = _decide(s, investigation, p)
    again = _decide(s, investigation, p)
    assert again["approval_id"] == first["approval_id"] and again["replayed"]
    with pytest.raises(services.DecisionError, match="already has a decision"):
        _decide(s, investigation, p, decision="reject")


def test_tampered_stored_diff_is_not_applied(s, investigation):
    p = _proposal(s, investigation)
    rec = _decide(s, investigation, p)
    p.diff = p.diff.replace("decode", "DECODE", 1)          # someone edits the proposal after approval
    s.flush()
    with pytest.raises(ToolError, match="hash"):
        services.apply_approved_patch(s, investigation.id, p.id, rec["approval_id"])


def test_rejected_proposal_cannot_be_applied(s, investigation):
    p = _proposal(s, investigation)
    rec = _decide(s, investigation, p, decision="reject")
    with pytest.raises(ToolError, match="not approved"):
        services.apply_approved_patch(s, investigation.id, p.id, rec["approval_id"])


def test_approval_cannot_be_reused_for_another_proposal(s, investigation):
    p1 = _proposal(s, investigation, pid="prop_a")
    rec = _decide(s, investigation, p1)
    diff2 = p1.diff.replace("Decode", "Decode ")             # different proposal, same base
    p2 = _proposal(s, investigation, diff=diff2, pid="prop_b") if diff2 != p1.diff else _proposal(s, investigation, pid="prop_b")
    with pytest.raises(ToolError, match="does not belong"):
        services.apply_approved_patch(s, investigation.id, p2.id, rec["approval_id"])


def test_applying_twice_returns_the_same_patched_commit(s, investigation):
    p = _proposal(s, investigation)
    rec = _decide(s, investigation, p)
    a = services.apply_approved_patch(s, investigation.id, p.id, rec["approval_id"])
    b = services.apply_approved_patch(s, investigation.id, p.id, rec["approval_id"])
    assert a["patched_commit"] == b["patched_commit"] and b["replayed"]
    assert s.get(Approval, rec["approval_id"]).consumed_at is not None
    assert repo_for("inferlab").is_reachable(a["patched_commit"])
    repo_for("inferlab")._git("update-ref", "-d", f"refs/siliconops/{investigation.id}/{p.id}")


# ---------------------------------------------------------------- budget ledger
PRICE = Price("test-model", input_per_1k=0.001, output_per_1k=0.004, cache_read_per_1k=None, cache_write_per_1k=None,
              source="test", retrieved="2026-12-07")


@pytest.fixture
def fresh_budget(s):
    s.query(ModelCall).delete()
    budget.ensure_account(s).cap_usd = 0.05
    s.commit()
    yield
    s.query(ModelCall).delete()
    budget.ensure_account(s).cap_usd = 18.0
    s.commit()


def test_reservation_uses_worst_case_and_refuses_over_cap(s, fresh_budget):
    mc = budget.reserve(s, price=PRICE, provider="t", investigation_id=None, action_key="k1", est_input_tokens=1000,
                        max_output_tokens=1000, investigation_cap=None)
    assert mc.reserved_usd == pytest.approx(0.005)
    with pytest.raises(budget.BudgetExceeded):
        budget.reserve(s, price=PRICE, provider="t", investigation_id=None, action_key="k2", est_input_tokens=1000,
                       max_output_tokens=20000, investigation_cap=None)


def test_settle_replaces_reservation_with_actual_cost(s, fresh_budget):
    mc = budget.reserve(s, price=PRICE, provider="t", investigation_id=None, action_key="k", est_input_tokens=2000,
                        max_output_tokens=1000, investigation_cap=None)
    budget.settle(s, mc.id, PRICE, Usage(1500, 200), 100, "tool_use")
    assert budget.committed(s) == pytest.approx(1.5 * 0.001 + 0.2 * 0.004)


def test_failed_call_that_may_have_been_billed_keeps_the_reservation(s, fresh_budget):
    mc = budget.reserve(s, price=PRICE, provider="t", investigation_id=None, action_key="k", est_input_tokens=1000,
                        max_output_tokens=1000, investigation_cap=None)
    budget.fail(s, mc.id, "read timeout", billed_possible=True)
    assert budget.committed(s) == pytest.approx(0.005)
    mc2 = budget.reserve(s, price=PRICE, provider="t", investigation_id=None, action_key="k2", est_input_tokens=1000,
                         max_output_tokens=1000, investigation_cap=None)
    budget.fail(s, mc2.id, "throttled", billed_possible=False)
    assert budget.committed(s) == pytest.approx(0.005)


def test_investigation_cap_is_enforced_separately(s, fresh_budget, investigation):
    budget.reserve(s, price=PRICE, provider="t", investigation_id=investigation.id, action_key="a", est_input_tokens=1000,
                   max_output_tokens=1000, investigation_cap=0.006)
    with pytest.raises(budget.BudgetExceeded, match="investigation"):
        budget.reserve(s, price=PRICE, provider="t", investigation_id=investigation.id, action_key="b", est_input_tokens=1000,
                       max_output_tokens=1000, investigation_cap=0.006)


def test_unpriced_model_is_refused():
    from siliconops.llm.pricing import PriceMissing, price_for

    with pytest.raises(PriceMissing):
        price_for("some.unpriced-model-v9")


# ---------------------------------------------------------------- memory
@pytest.fixture(autouse=True)
def _clean_memories(request, db):
    if "memor" in request.node.name:
        from siliconops.db.session import session_scope

        with session_scope() as sess:
            sess.query(Memory).delete()
    yield


def _memory(s, inv, env, status="approved", diff=None, expires=timedelta(days=30)) -> Memory:
    m = memory.create_candidate(s, project_id="inferlab", investigation_id=f"src_{inv.id}_{status}_{len(str(env))}",
                                incident_family="investigate-throughput-regression",
                                symptoms="throughput dropped, decode in timed loop, data stage grew", environment=env,
                                source_commit=inv.candidate_commit, verified_cause="image decoding inside the timed batch loop",
                                resolution="restore preprocessing in setup", resolution_diff=diff, evidence=[{"id": "x/E4", "summary": "s"}])
    m.status = status
    m.expires_at = utcnow() + expires
    s.flush()
    return m


def test_only_approved_unexpired_memories_are_retrieved(s, investigation):
    env = investigation.pinned["environment"]
    _memory(s, investigation, env, status="candidate")
    _memory(s, investigation, env, status="rejected")
    _memory(s, investigation, {**env, "x": 1}, status="approved", expires=timedelta(days=-1))
    good = _memory(s, investigation, env, status="approved")
    res = memory.search(s, "inferlab", "throughput dropped decode", env, investigation.candidate_commit)
    ids = [m["memory_id"] for m in res["applicable"] + res["not_applicable"]]
    assert ids == [good.id]


def test_changed_environment_makes_a_memory_not_applicable(s, investigation):
    env = investigation.pinned["environment"]
    _memory(s, investigation, {**env, "runner_image_id": "sha256:older-image"})
    res = memory.search(s, "inferlab", "throughput dropped", env, investigation.candidate_commit)
    assert not res["applicable"]
    assert "environment changed: runner_image_id" in res["not_applicable"][0]["not_applicable_because"][0]


def test_memory_whose_patch_no_longer_applies_is_not_applicable(s, investigation):
    env = investigation.pinned["environment"]
    stale = "--- a/inferlab/bench.py\n+++ b/inferlab/bench.py\n@@ -1,1 +1,1 @@\n-this line does not exist\n+x\n"
    _memory(s, investigation, env, diff=stale)
    res = memory.search(s, "inferlab", "throughput dropped", env, investigation.candidate_commit)
    assert not res["applicable"] and "no longer applies" in res["not_applicable"][0]["not_applicable_because"][0]


def test_memory_review_transitions(s, investigation):
    m = _memory(s, investigation, investigation.pinned["environment"], status="candidate")
    with pytest.raises(memory.ReviewError):
        memory.review(s, m.id, "expire", "r", None)               # cannot expire a candidate
    memory.review(s, m.id, "approve", "r", "looks right")
    assert s.get(Memory, m.id).status == "approved"
    with pytest.raises(memory.ReviewError):
        memory.review(s, m.id, "approve", "r", None)              # no double approval


def test_memory_is_found_when_the_symptom_is_worded_differently(s, investigation):
    env = investigation.pinned["environment"]
    good = _memory(s, investigation, env, status="approved")
    query = "Throughput on release/1.3-loader is lower than main on the validation runner. Investigate the cause."
    res = memory.search(s, "inferlab", query, env, investigation.candidate_commit)
    assert [m["memory_id"] for m in res["applicable"]] == [good.id]
    assert memory.search(s, "inferlab", "kernel panic on boot", env, investigation.candidate_commit)["applicable"] == []
