"""Model-spend ledger with reservation before every call.

reserve():  under a row lock on the global budget account, charge the worst case
            (estimated input + full maxTokens output) against both the global cap and the
            investigation cap. If either would be exceeded, the call is refused.
settle():   replace the reservation with the cost of the actual usage.
fail():     release the reservation if the provider certainly did not bill the request;
            otherwise keep the full reservation as spent (conservative).

Reservations orphaned by a crashed worker keep counting against the cap until
`release_stale` is run deliberately.
"""
from __future__ import annotations

from datetime import timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from siliconops.common import utcnow
from siliconops.db.models import BudgetAccount, ModelCall
from siliconops.llm.base import Usage
from siliconops.llm.pricing import Price
from siliconops.settings import app_config


class BudgetExceeded(Exception):
    pass


def ensure_account(s: Session) -> BudgetAccount:
    acct = s.get(BudgetAccount, "global")
    cap = app_config().budgets.global_usd_cap
    if acct is None:
        acct = BudgetAccount(scope="global", cap_usd=cap)
        s.add(acct)
        s.flush()
    return acct


def committed(s: Session, investigation_id: str | None = None) -> float:
    """Settled spend + possibly-billed failures + outstanding reservations."""
    spent = select(func.coalesce(func.sum(ModelCall.cost_usd), 0.0)).where(ModelCall.status.in_(["settled", "failed"]))
    held = select(func.coalesce(func.sum(ModelCall.reserved_usd), 0.0)).where(ModelCall.status == "reserved")
    if investigation_id:
        spent = spent.where(ModelCall.investigation_id == investigation_id)
        held = held.where(ModelCall.investigation_id == investigation_id)
    return float(s.scalar(spent) or 0.0) + float(s.scalar(held) or 0.0)


def reserve(s: Session, *, price: Price, provider: str, investigation_id: str | None, action_key: str | None,
            est_input_tokens: int, max_output_tokens: int, investigation_cap: float | None) -> ModelCall:
    acct = s.scalar(select(BudgetAccount).where(BudgetAccount.scope == "global").with_for_update())
    if acct is None:
        ensure_account(s)
        s.commit()
        acct = s.scalar(select(BudgetAccount).where(BudgetAccount.scope == "global").with_for_update())
    amount = price.cost(est_input_tokens, max_output_tokens)
    total = committed(s)
    if total + amount > acct.cap_usd:
        s.rollback()
        raise BudgetExceeded(f"global model budget: ${total:.4f} committed + ${amount:.4f} reservation > cap ${acct.cap_usd:.2f}")
    if investigation_id and investigation_cap is not None:
        inv_total = committed(s, investigation_id)
        if inv_total + amount > investigation_cap:
            s.rollback()
            raise BudgetExceeded(f"investigation model budget: ${inv_total:.4f} + ${amount:.4f} > ${investigation_cap:.2f}")
    attempt = 1 + int(s.scalar(select(func.count()).select_from(ModelCall).where(ModelCall.action_key == action_key)) or 0) if action_key else 1
    mc = ModelCall(investigation_id=investigation_id, action_key=action_key, attempt=attempt, provider=provider, model_id=price.model_id,
                   status="reserved", reserved_usd=amount, price_ref=price.ref())
    s.add(mc)
    s.commit()                                       # the reservation is durable before the call is made
    return mc


def settle(s: Session, call_id: int, price: Price, usage: Usage, latency_ms: int, stop_reason: str) -> ModelCall:
    mc = s.get(ModelCall, call_id)
    mc.input_tokens, mc.output_tokens = usage.input_tokens, usage.output_tokens
    mc.cache_read_tokens, mc.cache_write_tokens = usage.cache_read_tokens, usage.cache_write_tokens
    mc.cost_usd = price.cost(usage.input_tokens, usage.output_tokens, usage.cache_read_tokens, usage.cache_write_tokens)
    mc.status, mc.latency_ms, mc.stop_reason, mc.settled_at = "settled", latency_ms, stop_reason, utcnow()
    s.commit()
    return mc


def fail(s: Session, call_id: int, error: str, billed_possible: bool) -> None:
    mc = s.get(ModelCall, call_id)
    mc.error = error[:2000]
    mc.settled_at = utcnow()
    if billed_possible:
        mc.status, mc.cost_usd = "failed", mc.reserved_usd   # unknown usage: assume the worst case was billed
    else:
        mc.status, mc.cost_usd = "released", 0.0
    s.commit()


def release_stale(s: Session, older_than: timedelta) -> int:
    """Operator action: treat reservations from crashed workers as billed at their reserved amount."""
    rows = s.scalars(select(ModelCall).where(ModelCall.status == "reserved", ModelCall.created_at < utcnow() - older_than)).all()
    for mc in rows:
        mc.status, mc.cost_usd, mc.error, mc.settled_at = "failed", mc.reserved_usd, "stale reservation (worker lost)", utcnow()
    s.commit()
    return len(rows)


def summary(s: Session) -> dict:
    acct = ensure_account(s)
    total = committed(s)
    settled_q = select(func.coalesce(func.sum(ModelCall.cost_usd), 0.0)).where(ModelCall.status == "settled")
    return {"cap_usd": acct.cap_usd, "committed_usd": round(total, 6), "settled_usd": round(float(s.scalar(settled_q) or 0), 6),
            "remaining_usd": round(acct.cap_usd - total, 6),
            "calls": int(s.scalar(select(func.count()).select_from(ModelCall)) or 0)}
