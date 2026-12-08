"""Benchmark entry point.

    python -m inferlab.bench --mode throughput --batch-size 8 --iterations 5 --out /out

Modes
  smoke        load the model and run one batch
  throughput   timed passes over the fixed input set; reports per-pass images/s and stage times
  correctness  one pass in fixed order; saves logits for comparison against a reference run

Always writes <out>/results.json (also on failure, with status=error and an error code)
and exits 0 on success, 2 on a classified configuration/asset error, 1 on anything else.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

SCHEMA = "inferlab.results/1"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def run(args: argparse.Namespace) -> dict:
    import torch
    import torchvision

    from inferlab import __version__
    from inferlab.config import load_config
    from inferlab.data import make_encoded_images, preprocess_all
    from inferlab.model import load_model, resolve_device

    cfg = load_config(args.config)
    batch_size = args.batch_size or cfg["bench"]["batch_size"]
    threads = args.threads or cfg["bench"]["threads"] or int(os.environ.get("SOPS_CPUS", "0") or 0) or torch.get_num_threads()
    torch.set_num_threads(threads)
    torch.manual_seed(0)

    res: dict = {
        "schema": SCHEMA, "mode": args.mode, "status": "ok",
        "inferlab_version": __version__, "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
        "python": platform.python_version(), "machine": platform.machine(),
        "device_requested": cfg["device"], "dtype": cfg["model"]["dtype"], "threads": threads,
        "batch_size": batch_size, "num_images": cfg["data"]["num_images"], "iterations": args.iterations,
        "config_sha256": _sha256_file(Path(args.config)) if Path(args.config).exists() else None,
    }

    device = resolve_device(cfg["device"])
    res["device_actual"] = device.type
    t0 = time.perf_counter()
    model = load_model(cfg["model"]["weights"], cfg["model"]["dtype"], device)
    res["stage_seconds"] = {"model_load": time.perf_counter() - t0}
    dtype = next(model.parameters()).dtype

    d = cfg["data"]
    encoded = make_encoded_images(d["num_images"], d["source_size"], d["seed"])
    t0 = time.perf_counter()
    tensors = preprocess_all(encoded, d["resize"], d["crop"])
    res["stage_seconds"]["setup_preprocess"] = time.perf_counter() - t0

    batches = [list(range(i, min(i + batch_size, len(tensors)))) for i in range(0, len(tensors), batch_size)]

    def get_batch(idx: list[int]) -> "torch.Tensor":
        return torch.stack([tensors[i] for i in idx]).to(device=device, dtype=dtype)

    if args.mode == "smoke":
        with torch.inference_mode():
            out = model(get_batch(batches[0]))
        res["smoke"] = {"output_shape": list(out.shape), "finite": bool(torch.isfinite(out.float()).all())}
        return res

    with torch.inference_mode():
        for b in batches[: cfg["bench"]["warmup_batches"]]:
            model(get_batch(b))

    passes = 1 if args.mode == "correctness" else args.iterations
    per_pass, batch_ms, data_s, compute_s = [], [], 0.0, 0.0
    logits_chunks = []
    with torch.inference_mode():
        for p in range(passes):
            t_pass = time.perf_counter()
            for b in batches:
                t_a = time.perf_counter()
                x = get_batch(b)
                t_b = time.perf_counter()
                y = model(x)
                if device.type != "cpu":
                    getattr(torch, device.type).synchronize()
                t_c = time.perf_counter()
                data_s += t_b - t_a
                compute_s += t_c - t_b
                batch_ms.append((t_c - t_a) * 1000.0)
                if p == 0:
                    logits_chunks.append(y.float().cpu())
            per_pass.append(len(tensors) / (time.perf_counter() - t_pass))

    logits = torch.cat(logits_chunks).numpy()
    res["stage_seconds"].update({"data": data_s, "compute": compute_s})
    res["throughput"] = {
        "images_per_s": per_pass,
        "mean": statistics.fmean(per_pass),
        "stdev": statistics.stdev(per_pass) if len(per_pass) > 1 else 0.0,
    }
    res["latency_ms"] = {"p50": _percentile(batch_ms, 50), "p95": _percentile(batch_ms, 95), "batches": len(batch_ms)}

    import numpy as np

    out_dir = Path(args.out)
    np.save(out_dir / "logits.npy", logits)
    res["correctness"] = {
        "logits_file": "logits.npy", "logits_sha256": _sha256_file(out_dir / "logits.npy"),
        "finite": bool(np.isfinite(logits).all()), "top1": [int(i) for i in logits.argmax(1)],
        "atol": cfg["correctness"]["atol"], "rtol": cfg["correctness"]["rtol"],
    }
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "throughput", "correctness"], required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rc = 0
    try:
        res = run(args)
    except Exception as e:  # noqa: BLE001
        code = getattr(e, "code", None)
        rc = 2 if code else 1
        res = {"schema": SCHEMA, "mode": args.mode, "status": "error",
               "error": {"code": code or "unhandled_exception", "type": type(e).__name__, "message": str(e)[:2000],
                         "traceback_tail": traceback.format_exc()[-3000:]}}
    res["wall_seconds"] = time.time() - started
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res.get(k) for k in ("mode", "status", "device_actual", "throughput", "error")}, default=str))
    return rc


if __name__ == "__main__":
    sys.exit(main())
