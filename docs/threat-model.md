# Threat model and execution boundary

Scope: a single owner, one trusted fixture repository, local Docker runner. Not a multi-tenant service.

## What the model can do

The model can only **request** one typed action per turn from a fixed registry. Application code decides
whether it runs. The model has:

- no shell, no arbitrary executable, no network tool, no file-write tool;
- no way to apply a patch (applying is a workflow step gated on a recorded human approval);
- no way to change budgets, profiles, tolerances, repositories or its own procedure.

## Controls, and where they are enforced

| Risk | Control | Enforced in | Tested by |
|---|---|---|---|
| Arbitrary command execution | Registered profiles only; `argv` fixed in server config; parameters typed and range-checked | `runner.validate_params`, `policy.check` | `tests/test_safety.py` |
| Path traversal / unexpected repositories | Repositories resolved server-side by project; refs allow-listed; paths validated; commits must be reachable from allowed refs | `repos.py` | `test_refs_are_allow_listed`, `test_repository_paths_are_confined` |
| Patch applied without consent, or a different patch applied | Approval stored per proposal (unique), bound to diff SHA-256 and base commit; hash re-verified against stored diff at apply time; patched commit written to `refs/siliconops/...` only | `services.record_decision`, `services.apply_approved_patch`, workflow update validator | `test_approval_requires_the_exact_diff_hash`, `test_tampered_stored_diff_is_not_applied`, live API checks |
| Stale / replayed approval | Workflow update rejected unless it matches the pending proposal; one decision per proposal; expiry | workflow validator, DB constraint | `test_one_decision_per_proposal...`, `test_expired_proposal_cannot_be_approved` |
| Prompt injection via repository content, logs, docs, memory | All tool output is data; nothing in it can authorize a tool, profile, destination or approval; policy is code | `policy.py`, system prompt states it | `test_injected_instructions_in_repository_content_have_no_authority` |
| Overspend | Global and per-investigation caps; worst-case reservation under a row lock before each call; unknown-billing failures keep the reservation; unpriced models refused | `budget.py`, `llm/pricing.py` | `test_reservation_uses_worst_case...`, `test_unpriced_model_is_refused` |
| Runaway compute | Per-profile timeouts, CPU/memory/pid limits, compute budget per investigation | `runner.py`, `policy.py` | `test_compute_budget_blocks_new_jobs` |
| Job sees credentials or network | Containers run with `--network none`, read-only root and source, `--cap-drop ALL`, `no-new-privileges`, uid 10001, only `/out` writable; no AWS or SiliconOps credentials passed | `runner._start` | manual inspection of `docker inspect` |
| Cross-project access | Every API route and MCP call checks the caller's project scope, including events, artifacts and reports | `api/app.py`, `tools/base.run_tool`, `mcp_server.handle` | `test_principal_without_project_access_is_refused`, live API checks |
| Duplicate side effects after crashes | Unique keys on investigations, actions, jobs, proposals, approvals; deterministic container names and patch refs | DB schema, `runner.submit`, `repos.apply_patch` | `evals/restart_drill.py` |
| Unsupported conclusions | Diagnoses must cite existing evidence ids; outcome decided by code from measurements | `tools/engineering._conclude`, `services.classify` | `test_diagnosis_must_cite_existing_evidence` |

## Known limits

- **Containers are not a complete boundary for hostile code.** The fixture repository is trusted. Before
  accepting arbitrary repositories, run jobs in a stronger isolation tier (VM per job, gVisor/Firecracker).
- The Docker socket is available to the SiliconOps worker (it starts jobs). The worker process is trusted;
  model-controlled data never reaches Docker arguments except validated profile parameters.
- The MCP server over stdio inherits the spawning process's trust; network transport would need real
  authentication (not implemented).
- An ambiguous model-call failure (timeout after the request was sent) may be billed twice when the
  activity retries. Both attempts are recorded and counted against the cap at their reserved amount.
- The local budget ledger uses a price table; AWS billing is authoritative and can lag by hours. The cap
  ($18) sits below the account credit ($20) to absorb that, and an AWS Budget alert is recommended.
