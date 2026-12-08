"""SiliconOps command line.

User commands talk to the API (SILICONOPS_URL, SILICONOPS_TOKEN):
    siliconops investigate --project inferlab --base main --candidate release/1.3-loader --symptom "..." [--watch]
    siliconops watch <inv>        siliconops show <inv>        siliconops report <inv>
    siliconops proposal <inv> [<proposal>]
    siliconops approve <inv> <proposal> --sha <diff_sha256> [--comment ...]     siliconops reject ...
    siliconops cancel <inv>       siliconops memories [--status candidate]     siliconops review-memory <id> approve
Admin commands act on the database directly:
    siliconops admin init         siliconops admin create-user NAME --roles requester,approver --projects inferlab
    siliconops admin budget
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
import time
import uuid

import httpx

from siliconops.settings import ROOT


def _client() -> httpx.Client:
    token = os.environ.get("SILICONOPS_TOKEN")
    if not token:
        raise SystemExit("set SILICONOPS_TOKEN (create one with `siliconops admin create-user`)")
    return httpx.Client(base_url=os.environ.get("SILICONOPS_URL", "http://127.0.0.1:8080"),
                        headers={"Authorization": f"Bearer {token}"}, timeout=60)


def _check(r: httpx.Response) -> dict | list | str:
    if r.status_code >= 400:
        raise SystemExit(f"HTTP {r.status_code}: {r.text}")
    return r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text


def _print_event(e: dict) -> None:
    d = e["data"]
    t = e["type"]
    at = e["at"][11:19]
    if t == "decision":
        args = json.dumps(d.get("args"), default=str)
        print(f"{at}  turn {d['turn']:>2}  {d.get('tool') or d['kind']:<18} {args[:150]}"
              + (f"\n                    note: {d['note'][:200]}" if d.get("note") else "")
              + f"   [{d.get('tokens_in', 0)}+{d.get('tokens_out', 0)} tok ${d.get('cost_usd', 0):.4f}]")
    elif t == "tool_finished":
        print(f"{at}           -> {d.get('evidence_id') or ''} {('ERROR ' + d['error'][:200]) if d.get('error') else (d.get('summary') or '')[:200]}")
    elif t == "action_blocked":
        print(f"{at}           -> BLOCKED: {'; '.join(d['reasons'])}")
    elif t == "job_finished":
        print(f"{at}           -> {d['evidence_id']} {d['summary']}")
    elif t == "proposal_created":
        print(f"{at}  ** proposal {d['proposal_id']} awaiting approval (diff sha256 {d['diff_sha256']}) files: {d['files']}")
    else:
        print(f"{at}  [{t}] " + json.dumps(d, default=str)[:220])


def cmd_watch(c: httpx.Client, inv: str, follow: bool = True) -> None:
    after = 0
    while True:
        for e in _check(c.get(f"/investigations/{inv}/events", params={"after": after})):
            _print_event(e)
            after = e["id"]
        st = _check(c.get(f"/investigations/{inv}"))
        if st["outcome"] or not follow:
            print(f"\noutcome: {st['outcome']} - {st['outcome_reason']}" if st["outcome"] else f"\nstatus: {st['status']}")
            return
        if st["status"] == "awaiting_approval" and st["pending_proposals"]:
            p = st["pending_proposals"][0]
            print(f"\nwaiting for approval: siliconops proposal {inv} {p['id']}\n"
                  f"                      siliconops approve {inv} {p['id']} --sha {p['diff_sha256']}")
            return
        time.sleep(2)


def admin(argv: list[str]) -> int:
    from sqlalchemy import select

    from siliconops import budget
    from siliconops.db.models import ApiUser
    from siliconops.db.session import session_scope

    ap = argparse.ArgumentParser(prog="siliconops admin")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("init")
    u = sp.add_parser("create-user")
    u.add_argument("name")
    u.add_argument("--roles", default="requester")
    u.add_argument("--projects", default="inferlab")
    sp.add_parser("budget")
    a = ap.parse_args(argv)
    if a.cmd == "init":
        env = ROOT / ".env"
        lines = env.read_text().splitlines() if env.exists() else []
        if not any(line.startswith("SILICONOPS_INTERNAL_TOKEN=") for line in lines):
            lines.append(f"SILICONOPS_INTERNAL_TOKEN={secrets.token_urlsafe(32)}")
            env.write_text("\n".join(lines) + "\n")
            env.chmod(0o600)
            print("wrote SILICONOPS_INTERNAL_TOKEN to .env")
        with session_scope() as s:
            acct = budget.ensure_account(s)
            print(f"global model budget cap: ${acct.cap_usd:.2f}")
        return 0
    if a.cmd == "create-user":
        token = secrets.token_urlsafe(32)
        with session_scope() as s:
            if s.scalar(select(ApiUser).where(ApiUser.id == a.name)):
                raise SystemExit(f"user {a.name} exists")
            s.add(ApiUser(id=a.name, token_sha256=hashlib.sha256(token.encode()).hexdigest(), roles=a.roles.split(","),
                          projects=a.projects.split(",")))
        print(f"created {a.name} roles={a.roles} projects={a.projects}\ntoken (shown once): {token}")
        return 0
    with session_scope() as s:
        print(json.dumps(budget.summary(s), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "admin":
        return admin(argv[1:])
    ap = argparse.ArgumentParser(prog="siliconops")
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("investigate")
    i.add_argument("--project", required=True)
    i.add_argument("--base", required=True)
    i.add_argument("--candidate", required=True)
    i.add_argument("--symptom", required=True)
    i.add_argument("--profiles", default=None)
    i.add_argument("--no-memory", action="store_true")
    i.add_argument("--key", default=None, help="idempotency key (default: random)")
    i.add_argument("--max-cost", type=float, default=None)
    i.add_argument("--watch", action="store_true")
    for name in ("watch", "show", "cancel"):
        sp.add_parser(name).add_argument("inv")
    r = sp.add_parser("report")
    r.add_argument("inv")
    r.add_argument("--json", action="store_true")
    p = sp.add_parser("proposal")
    p.add_argument("inv")
    p.add_argument("proposal", nargs="?")
    for name in ("approve", "reject"):
        d = sp.add_parser(name)
        d.add_argument("inv")
        d.add_argument("proposal")
        d.add_argument("--sha", required=True, help="diff sha256 of the proposal you reviewed")
        d.add_argument("--comment", default=None)
    m = sp.add_parser("memories")
    m.add_argument("--project", default="inferlab")
    m.add_argument("--status", default="candidate")
    rv = sp.add_parser("review-memory")
    rv.add_argument("memory")
    rv.add_argument("action", choices=["approve", "reject", "supersede", "expire"])
    rv.add_argument("--comment", default=None)
    rv.add_argument("--supersedes", default=None)
    a = ap.parse_args(argv)
    c = _client()
    if a.cmd == "investigate":
        body = {"project_id": a.project, "base_ref": a.base, "candidate_ref": a.candidate, "symptom": a.symptom,
                "idempotency_key": a.key or uuid.uuid4().hex, "use_memory": not a.no_memory,
                "budget": {"max_model_cost_usd": a.max_cost} if a.max_cost else {}}
        if a.profiles:
            body["permitted_profiles"] = a.profiles.split(",")
        res = _check(c.post("/investigations", json=body))
        print(json.dumps(res, indent=2))
        if a.watch:
            cmd_watch(c, res["id"])
    elif a.cmd == "watch":
        cmd_watch(c, a.inv)
    elif a.cmd == "show":
        print(json.dumps(_check(c.get(f"/investigations/{a.inv}")), indent=2))
    elif a.cmd == "cancel":
        print(json.dumps(_check(c.post(f"/investigations/{a.inv}/cancel")), indent=2))
    elif a.cmd == "report":
        print(_check(c.get(f"/investigations/{a.inv}/report", params={"format": "json" if a.json else "md"})))
    elif a.cmd == "proposal":
        pid = a.proposal or (_check(c.get(f"/investigations/{a.inv}"))["pending_proposals"] or [{}])[0].get("id")
        if not pid:
            raise SystemExit("no pending proposal")
        p = _check(c.get(f"/investigations/{a.inv}/proposals/{pid}"))
        print(f"proposal {p['id']} ({p['status']}) on base {p['base_commit'][:12]}\nsummary: {p['summary']}\nrationale: {p['rationale']}\n"
              f"expected benefit: {p['expected_benefit']}\nverification: {p['verification_profiles']}  evidence: {p['evidence_ids']}\n"
              f"diff sha256: {p['diff_sha256']}\n\n{p['diff']}")
    elif a.cmd in ("approve", "reject"):
        print(json.dumps(_check(c.post(f"/investigations/{a.inv}/decisions", json={
            "proposal_id": a.proposal, "diff_sha256": a.sha, "decision": a.cmd, "comment": a.comment})), indent=2))
        cmd_watch(c, a.inv)
    elif a.cmd == "memories":
        print(json.dumps(_check(c.get("/memories", params={"project_id": a.project, "status": a.status})), indent=2))
    elif a.cmd == "review-memory":
        print(json.dumps(_check(c.post(f"/memories/{a.memory}/review", json={"action": a.action, "comment": a.comment,
                                                                             "supersedes_id": a.supersedes})), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
