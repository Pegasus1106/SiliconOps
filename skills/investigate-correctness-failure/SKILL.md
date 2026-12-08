---
name: investigate-correctness-failure
version: "1.1.0"
description: Explain why a revision fails validation (wrong outputs, crash, missing asset), prove it, and propose a minimal fix.
triggers: [correctness, accuracy, wrong, mismatch, tolerance, nan, fails, failing, error, crash, missing, weights, load, exception, test]
allowed_tools: [search_project, read_source, compare_commits, get_code_context, get_gpu_status, submit_validation, get_job,
                compare_runs, read_artifact, search_memory, record_hypotheses, propose_patch, conclude]
required_evidence:
  - reproduced: the failing behaviour on candidate and the passing behaviour on base, from validation jobs
  - located: the source or configuration change responsible
  - frozen_tolerance: numerical correctness judged against the project's frozen tolerance, never the candidate's own config
verification_profiles: [smoke, correctness]
---
# Investigate a correctness or validation failure

1. **Reproduce.** Start with `smoke` on `candidate`; it classifies asset, device and configuration failures
   by error code (`weights_missing`, `weights_corrupt`, `device_unavailable`, `config_invalid`). If smoke
   passes, run `correctness` on `base` and `candidate` and `compare_runs`.
2. **Trust the project's tolerance.** `compare_runs` judges logits against the frozen project tolerance.
   If the candidate's configuration changed its own tolerance, treat that as part of the problem, not as
   a justification.
3. **Read the diff** between base and candidate and the code paths the error points to. Use
   `search_project` (including `logs`) for the error text and for how assets are expected to be laid out
   (project runbook and README).
4. **Record hypotheses** with evidence ids: wrong precision/dtype, loosened tolerance, changed asset path,
   device selection, changed preprocessing.
5. **Propose the smallest fix** against `candidate`, reading the affected lines at `candidate` with `read_source`
   first and then using `line_edits` with those line numbers and plain replacement code. Do not "fix" a correctness failure by
   loosening a tolerance. Verification profiles: `smoke` and `correctness` (add `throughput` only if the
   change could affect speed).
6. **Stop** when the fix is proposed, or conclude `inconclusive`/`escalate` with the open questions, for
   example when the fix needs an asset or decision outside the repository.
