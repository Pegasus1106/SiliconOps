"""Run comparison: pure functions over job records, unit-tested.

Throughput: ratio of mean per-pass images/s, plus whether the two sets of passes overlap.
With only a few passes this is a coarse signal, and the output says so.
Correctness: candidate logits against the baseline's, using the *project's frozen* tolerance,
never the tolerance in the candidate's own configuration.
"""
from __future__ import annotations

import statistics
from pathlib import Path

import numpy as np

COMPARABLE_KEYS = ("batch_size", "num_images", "threads")


def environment_differences(a: dict, b: dict) -> dict:
    keys = ("device_requested", "device_actual", "dtype", "threads", "batch_size", "num_images", "torch_version", "inferlab_version")
    return {k: {"baseline": a.get(k), "candidate": b.get(k)} for k in keys if a.get(k) != b.get(k)}


def incompatibility(base_job: dict, cand_job: dict) -> str | None:
    if base_job["project_id"] != cand_job["project_id"]:
        return "jobs belong to different projects"
    if base_job["runner"].get("image_id") != cand_job["runner"].get("image_id"):
        return "jobs ran on different runner images"
    if (base_job["runner"].get("cpus"), base_job["runner"].get("memory_mb")) != (cand_job["runner"].get("cpus"), cand_job["runner"].get("memory_mb")):
        return "jobs ran with different resource limits"
    if base_job.get("profile") != cand_job.get("profile"):
        return (f"different profiles ({base_job.get('profile')} vs {cand_job.get('profile')}); "
                "run the same profile on both revisions")
    if base_job["params"] != cand_job["params"]:
        return f"different profile parameters: {base_job['params']} vs {cand_job['params']}"
    return None


def compare_throughput(base: dict, cand: dict) -> dict:
    a, b = base["throughput"]["images_per_s"], cand["throughput"]["images_per_s"]
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    ratio = mb / ma if ma else None
    separated = max(b) < min(a) or min(b) > max(a)
    sa, sb = base.get("stage_seconds", {}), cand.get("stage_seconds", {})
    stages = {k: {"baseline": round(sa.get(k, 0.0), 3), "candidate": round(sb.get(k, 0.0), 3),
                  "delta": round(sb.get(k, 0.0) - sa.get(k, 0.0), 3)} for k in sorted(set(sa) | set(sb))}
    return {
        "baseline_mean_images_per_s": round(ma, 2), "candidate_mean_images_per_s": round(mb, 2),
        "ratio": round(ratio, 4) if ratio else None, "change_pct": round((ratio - 1) * 100, 1) if ratio else None,
        "baseline_passes": [round(x, 2) for x in a], "candidate_passes": [round(x, 2) for x in b],
        "passes_separated": separated,
        "uncertainty_note": f"{len(a)} vs {len(b)} timed passes; 'passes_separated' means no pass overlaps the other run's range",
        "stage_seconds": stages,
        "latency_ms": {"baseline": base.get("latency_ms"), "candidate": cand.get("latency_ms")},
    }


def compare_logits(base_path: Path, cand_path: Path, atol: float, rtol: float) -> dict:
    ref, got = np.load(base_path), np.load(cand_path)
    if ref.shape != got.shape:
        return {"comparable": False, "reason": f"logits shapes differ: {ref.shape} vs {got.shape}"}
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    bound = atol + rtol * np.abs(ref.astype(np.float64))
    outside = diff > bound
    flips = np.nonzero(got.argmax(1) != ref.argmax(1))[0]
    return {
        "comparable": True, "tolerance_source": "project (frozen)", "atol": atol, "rtol": rtol,
        "max_abs_error": float(diff.max()), "mean_abs_error": float(diff.mean()),
        "elements_outside_tolerance": int(outside.sum()), "inputs_outside_tolerance": int(outside.any(axis=1).sum()),
        "num_inputs": int(ref.shape[0]), "top1_flips": int(flips.size), "top1_flip_indices": [int(i) for i in flips[:10]],
        "within_tolerance": bool(not outside.any()),
    }
