# Architecture

```
 CLI / HTTP client ──► FastAPI (auth, project scope, idempotent create, decisions, SSE events)
                          │ start workflow / Update(submit_decision) / cancel
                          ▼
                 Temporal: Investigation workflow (deterministic)
     ┌──────────────────────┼─────────────────────────────────────────────┐
     ▼                      ▼                                             ▼
 decide activity       execute activity                       approval → apply → verify activities
 (context from DB,     (policy gate, then tool call           (hash-bound approval, patch ref,
  budget reserve,       through the MCP server)                deterministic verification jobs)
  Bedrock Converse)            │
                               ▼
                    MCP server (stdio) ── same server an external MCP client uses
                               │
            ┌──────────────────┼──────────────────────────────┐
            ▼                  ▼                              ▼
      git repository     isolated job runner            PostgreSQL + artifact store
      (allow-listed      (Docker: no network, ro,       (investigations, actions, model calls,
       refs, patch refs)  limits, deterministic names)    jobs, evidence, proposals, approvals,
                                                          memories, events, budget)
```

## One investigation

1. **API** authenticates the caller, resolves the project's refs to commits (server-side), selects a
   procedure (skill) from the symptom, and inserts the investigation under a unique
   `(project, idempotency_key)`. It starts a workflow whose id is the investigation id.
2. **prepare** pins the environment fingerprint (runner image id, limits, frozen tolerance) and the
   procedure's SHA-256, and runs a memory search (recorded as evidence when used).
3. **decide** rebuilds the conversation from the `actions` table, reserves the worst-case cost,
   calls the model once with the procedure's allowed tools, settles the cost and stores the decision.
   A stored decision for that turn is returned on retry without another model call.
4. **execute** checks the action against policy (tool registry, procedure allow-list, profile
   permissions, tool/compute/proposal budgets) and runs it through the MCP server. Results become
   evidence records (`E1`, `E2`, ...). Validation jobs are submitted under the action key; the
   workflow waits for them with a heartbeating activity that a restarted worker resumes.
5. **propose_patch** validates that the diff applies to the pinned base and stores it with its hash.
   The workflow waits (durable timer) for a Workflow Update carrying a decision for that exact
   proposal id, diff hash and base commit.
6. **apply** re-verifies the hash against the stored diff and writes the patched commit to
   `refs/siliconops/<investigation>/<proposal>`; it never moves a branch.
7. **verify** runs the proposal's profiles on the patched commit and the known-good commit and decides
   pass/fail in code: correctness against the frozen tolerance always, throughput ratio where relevant.
8. The model is shown the verification result and concludes. **finalize** classifies the outcome
   (`resolved` / `failed` / `inconclusive` / `cancelled`) from recorded data, writes the report, and
   creates a memory *candidate* for resolved investigations, which a reviewer must approve.

## State, context and memory

| Kind | Where | Lifetime |
|---|---|---|
| Execution state | Temporal history (ids, small results) + PostgreSQL rows | one investigation |
| Working context | rebuilt per turn from `actions` + `evidence`; older results compacted to summaries | one turn |
| Long-term memory | `memories` (candidate → approved → superseded/expired), compatibility-checked | across sessions |

Large outputs (logs, results, logits, reports) live in `var/artifacts` with SHA-256 in the
`artifacts` table; Temporal history and prompts carry ids and summaries only.

## Why these choices

- **Temporal** gives durable waits (human approval can take a day), retries with heartbeats, and
  cancellation without a hand-written job scheduler. Workflow code holds no I/O, so replay is safe.
- **MCP** keeps tools reusable: the agent and any MCP-capable client call the same server, so tool
  behaviour and authorization are defined once.
- **One agent with explicit stages** is easier to inspect and test than several conversing agents;
  the procedure file defines the stages and tool allow-list.
- **PostgreSQL full-text search** is enough for memory retrieval at this size; the compatibility
  check (environment fingerprint + `git apply --check`) matters more than embedding similarity.
