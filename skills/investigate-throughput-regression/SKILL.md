---
name: investigate-throughput-regression
version: "1.1.0"
description: Find why a revision is slower than a known-good revision, prove it with measurements, and propose a minimal fix.
triggers: [throughput, slower, slow, regression, latency, images/s, performance, perf, speed]
allowed_tools: [search_project, read_source, compare_commits, get_code_context, get_gpu_status, submit_validation, get_job,
                compare_runs, read_artifact, search_memory, record_hypotheses, propose_patch, conclude]
required_evidence:
  - reproduced: throughput jobs on base and candidate with identical parameters, compared with compare_runs
  - located: the source or configuration change responsible (diff or source excerpt)
  - correctness: a correctness comparison, so a speed fix is never accepted at the cost of wrong outputs
verification_profiles: [throughput, correctness]
---
# Investigate a throughput regression

1. **Pin and reproduce first.** Run `throughput` on `base` and on `candidate` with the same parameters,
   then `compare_runs`. If the drop is not reproduced (passes overlap, change within a few percent),
   say so and conclude `inconclusive`. Do not invent a cause for a regression you could not measure.
2. **Check the environment before the code.** Compare `device_actual`, `dtype`, `threads` and `batch_size`
   between the two runs. A different device or dtype is a different hypothesis from a code change.
   `get_gpu_status` tells you what devices the runner has.
3. **Use stage times to localise.** `stage_seconds.data` is time spent assembling input batches inside the
   timed loop; `compute` is the model forward pass. Which one grew tells you where to look.
4. **Read the diff.** `compare_commits` between base and candidate; read the relevant functions with
   `read_source` or `get_code_context`. Ignore unrelated changes (docs, version bumps) but say you checked them.
5. **Record hypotheses** (`record_hypotheses`) as you go, marking each supported or rejected with evidence ids.
   Typical families: input pipeline doing work inside the timed loop; device/precision change; batch size or
   thread change; added synchronisation.
6. **Propose the smallest fix** that restores the known-good behaviour for the identified cause, against
   `candidate`. Read the full function at `candidate` with `read_source` first, then use `line_edits` with those line numbers
   and plain replacement code. Keep intentional, unrelated changes in the candidate. Verification profiles:
   `throughput` and `correctness`.
7. **Stop** when the fix is proposed, or when budget or evidence runs out (`conclude` with `inconclusive`
   and the open questions).

Prior memory is a hint, not evidence: reproduce before reusing a recorded resolution.
