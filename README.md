# SiliconOps: Hardware Engineering Investigation Agent

SiliconOps is an AI agent that investigates hardware validation and performance failures the way an
engineer would. Give it a known-good revision and a failing one. It reproduces the failure in an
isolated runner, reads the code and the diff, records hypotheses backed by evidence, and proposes a
fix. A human approves that exact diff before anything is applied. SiliconOps then re-validates
correctness and performance on a disposable revision and writes a report with every measurement,
decision and dollar spent.

**Stack:** Python · Amazon Bedrock (Converse tool calling) · Model Context Protocol (MCP) · Temporal ·
PostgreSQL · Docker · FastAPI · SQLAlchemy/Alembic · pytest

## Highlights

- **Resolves real incidents with a real model.** Mistral Large 3 on Amazon Bedrock resolved all three
  incident types in the target system (throughput regression, numerical precision, missing asset).
  Every patch a reviewer approved passed verification (5 of 5).
- **Measured cost.** A resolved investigation costs **$0.02–$0.10** in model spend ($0.058 on average)
  and takes **1.7–5.1 minutes** end to end, including human review. Each model call is priced from the AWS
  Price List API and reserved against a hard budget before it is made.
- **Human oversight built in.** An approval is bound to the proposal id, the SHA-256 of the diff and
  the base commit. A stale, edited or reused approval is refused, and an approved patch is written to
  its own ref without ever moving a branch.
- **Survives crashes.** The agent runs as a durable Temporal workflow. It passed **10 of 10**
  worker-kill drills across 5 crash points with no duplicate jobs, no repeated model decisions, and no
  patch applied twice.
- **Long-term memory with guardrails.** Resolved investigations become memory candidates that a person
  must approve. A memory is reused only if the runner environment and tolerance still match and its
  patch still applies, and the agent still re-measures before relying on it.
- **Improved from failure analysis.** The first real-model runs failed in specific, measurable ways.
  Each failure was reproduced, fixed in the system, and covered by a test (see
  [Iterating on real-model failures](#iterating-on-real-model-failures)).

## Results

These are the real-model investigations of the inferlab benchmark, after the fixes described below.
"Resolved" means a human-approved patch was applied and passed automated verification.

| Incident | Outcome | Model calls | Model cost | What happened |
|---|---|---|---|---|
| Throughput regression (`release/1.3-loader`) | resolved | 16 | $0.080 | Reproduced −14.4% and traced it to image decoding moved into the timed loop. Patched: 31.63 vs 32.0 img/s, logits identical |
| Throughput regression, repeat run | resolved | 19 | $0.097 | First proposal left the old function in place and was rejected; the corrected one passed |
| Precision change (`release/1.3-precision`) | resolved | 17 | $0.056 | Found bfloat16 and a loosened tolerance (max error 0.22, 1 top-1 flip). First proposal edited the wrong YAML lines and was rejected; the fix restores float32 and the frozen tolerance |
| Missing asset (`release/1.3-assets`) | resolved | 8 | $0.021 | Reproduced the `weights_missing` failure and pointed the config back to the only published, checksummed weights file |
| Throughput, new session with approved memory | resolved | 10 | $0.034 | Retrieved the approved finding, re-measured the regression (−15.0%), then proposed the verified fix |
| Throughput, runner changed to 1 CPU | inconclusive | 12 | $0.043 | Memory correctly marked not applicable (CPU count changed). Regression not reproduced (−2.1%). The model still proposed a fix; the reviewer rejected it and the agent concluded inconclusive |

In these runs a reviewer rejected 3 of 8 proposals with a written reason, and the agent used that
feedback in its next step. The full report from the first throughput run is in
[docs/examples/throughput-regression-report.md](docs/examples/throughput-regression-report.md).

## How it works

```mermaid
flowchart LR
    U["Engineer<br/>CLI or HTTP API"] --> API["FastAPI<br/>auth, project scope"]
    API --> WF["Temporal workflow<br/>durable investigation"]
    WF -->|decide| LLM["Amazon Bedrock<br/>tool calling"]
    WF -->|execute| POL["Policy gate<br/>allow-lists, budgets"]
    POL --> MCP["MCP server<br/>typed tools"]
    MCP --> GIT[("Git repository")]
    MCP --> RUN["Docker runner<br/>no network, read-only"]
    MCP --> DB[("PostgreSQL<br/>evidence, memory, budget")]
    WF -->|propose_patch| H{"Human approves<br/>exact diff hash"}
    H -->|approved| VER["Apply to disposable ref<br/>re-validate"]
    VER --> REP["Report and<br/>memory candidate"]
```

1. **Request.** The API authenticates the caller, resolves refs to commits on the server, picks a
   versioned procedure (skill) from the symptom, and starts one workflow per investigation.
2. **Decide.** Each turn rebuilds the model's context from the database, reserves the worst-case
   cost, and makes one Bedrock call that offers only the tools the procedure allows.
3. **Execute.** A policy gate checks the requested action against the tool registry, the procedure,
   the permitted validation profiles and the budgets. Allowed engineering actions run through the
   agent's own MCP server, and every result becomes a numbered evidence record (`E1`, `E2`, ...).
4. **Approve.** `propose_patch` checks that the diff applies and that the changed Python still parses,
   then waits for a human decision on that exact hash.
5. **Verify.** The patch runs on a disposable commit next to the known-good one. Code decides pass or
   fail: correctness against the project's frozen tolerance, and throughput at 90% or more of the
   known-good revision.
6. **Report.** The outcome comes from recorded data, not from the model's opinion. The report lists the
   diagnosis with citations, measurements, the approval history, verification, tokens, dollars,
   compute and wall-clock time.

## Engineering details

| Area | Implementation |
|---|---|
| Agent | Single tool-calling agent driven by versioned procedures (`skills/*/SKILL.md`) that set its steps, allowed tools and required evidence |
| Tools | 13 typed tools with pydantic-validated arguments. The 11 engineering tools (search, read source, diff, code context, device status, submit and get jobs, compare runs, artifacts, memory, propose patch) are served by the agent's own MCP server over stdio, which any MCP client can also use; `record_hypotheses` and `conclude` run in the agent |
| Context | Rebuilt each turn from the action log; older results are compacted to summaries, and source code is sent as plain text. The model sees how many turns, tool calls and compute seconds it has left |
| Policy | Tool registry, procedure allow-lists, profile permissions, and tool, compute and proposal budgets, all enforced in code before a tool runs. A repeated failed action is blocked, a repeated read returns the earlier result, and three turns without progress end the investigation |
| Durability | Temporal activities with stable idempotency keys. A stored decision is never re-billed, a job is never submitted twice, and job waits send heartbeats so a restarted worker takes over |
| Isolation | Jobs run in Docker with no network, a read-only root and source tree, all capabilities dropped, CPU, memory and pid limits, and a non-root user |
| Cost control | Prices come from the AWS Price List API, and a model without a price entry is refused. A worst-case reservation is taken under a row lock before every call, with a per-investigation cap ($0.60) and a global cap ($18) |
| Memory | PostgreSQL full-text search over human-approved findings. Each memory is fingerprinted by runner image, CPUs, memory and tolerance, and its recorded patch is re-checked with `git apply --check` |
| API | FastAPI with bearer tokens, per-project scoping, idempotent creation, server-sent events, and approval endpoints protected against replay |

## Iterating on real-model failures

The first real-model runs reproduced regressions correctly but failed to deliver a working fix. Each
failure was diagnosed from the recorded actions, fixed, and covered by a regression test:

- **Corrupted code in tool arguments.** Patches came back with quotes replaced by `「」`, `“”` or
  backticks. Replaying the exact recorded context showed that the full pydantic tool schema caused it
  (9 of 9 samples corrupted). The simplified schema now sent to the model produced clean code in 4 of
  4 samples, and the full limits are still enforced on every call.
- **Unreliable unified diffs.** The agent now edits line ranges, and the server builds the diff. Edits
  are accepted only for lines the agent has actually read, and a patch is refused if the resulting
  Python no longer parses.
- **Loops.** Identical repeated calls are skipped, and three turns without progress stop the
  investigation instead of using up the turn budget.
- **Stopping early.** An agent that concludes "diagnosed" without trying a fix is asked once to
  propose a patch or escalate.
- **Missed memories.** Memory search matched only when every query term was present, so the same
  incident described in different words was missed. It now ranks on any matching term.

Eight Bedrock models were tried, three in full investigations and five on a replayed patch-writing
turn. Mistral Large 3 was the lowest-cost model that worked; see
[docs/model-selection.md](docs/model-selection.md#models-tried).

## Quick start

Requirements: Python 3.12+, Docker, and an AWS account with Bedrock access for real-model runs.

```bash
make setup infra fixtures init     # venv, PostgreSQL + Temporal, runner image, fixture repo, secrets
.venv/bin/siliconops admin create-user you --roles requester,approver,memory_reviewer --projects inferlab
make worker                        # terminal 1
make api                           # terminal 2

export SILICONOPS_TOKEN=<token printed by create-user>
.venv/bin/siliconops investigate --project inferlab --base main --candidate release/1.3-loader \
    --symptom "Throughput dropped between main and release/1.3-loader. Investigate, reproduce, propose a fix." --watch
.venv/bin/siliconops proposal <inv> <proposal>                        # review the diff
.venv/bin/siliconops approve <inv> <proposal> --sha <diff_sha256>     # approve exactly that diff
.venv/bin/siliconops report <inv>
```

Set `SILICONOPS_MODEL_ID` and `AWS_PROFILE` in `.env` for Bedrock. A model also needs a price entry in
`config/pricing.yaml` ([docs/model-selection.md](docs/model-selection.md)); without one, the agent
refuses to call it.

## Testing

```bash
make test      # 71 tests: denied actions, approval binding, budget ledger, memory, context, patch validation
make drills    # 10 worker-kill drills with a scripted model ($0): during a job wait, after job submission,
               # after patch application, during the approval wait, and after a model call
```

## Project layout

```
src/siliconops/
  agent/       loop, policy, context builder, skills loader
  workflows/   Temporal workflow and activities
  tools/       typed engineering tools
  adapters/    MCP server and client
  llm/         Bedrock provider, pricing, scripted provider for tests
  api/         FastAPI application
  runner.py    isolated Docker job runner
  repos.py     git access, patch checks, patched refs
  memory.py    long-term memory search and review
  report.py    Markdown and JSON reports
skills/        versioned investigation procedures
fixtures/      the target system (inferlab) and its regression history
evals/         restart drills
deploy/        Docker Compose and runner image
docs/          architecture, threat model, model selection, runbook, example report
```

Design documents: [architecture](docs/architecture.md) · [threat model](docs/threat-model.md) ·
[model selection and cost](docs/model-selection.md) · [inferlab runbook](docs/projects/inferlab/runbook.md)

## Roadmap

- An evaluation corpus of about 30 incidents with train and test splits and automatic scorers, to
  measure resolve rate, cost and false fixes across models and procedure versions.
- OpenTelemetry tracing, Prometheus metrics and Grafana dashboards.
- Kubernetes deployment and CI.
- LSP-backed code navigation (clangd), an ACP interface, and Verilator-based RTL simulation jobs.
- A policy check that blocks `propose_patch` until the procedure's required evidence exists. In the
  1-CPU run the model proposed a fix for a regression it had not reproduced, and the reviewer caught it.

## Scope

The target system is a CPU ResNet18 benchmark with three seeded regressions, built to exercise the
full investigate, approve and verify loop with real measurements. The results above are individual
runs, not a statistical evaluation, which is what the evaluation corpus is for.
