# inferlab

A small, reproducible image-classification inference benchmark (ResNet18, fixed synthetic
inputs). It is the validation target that SiliconOps investigates.

```bash
python -m inferlab.bench --mode smoke       --out out/
python -m inferlab.bench --mode throughput  --batch-size 8 --iterations 5 --out out/
python -m inferlab.bench --mode correctness --out out/
```

`out/results.json` records the effective device and dtype, per-pass throughput, stage
timings (`data` = assembling batches, `compute` = model forward), batch latency
percentiles, and, for correctness runs, the logits file and its SHA256.

Error codes in `results.json`: `weights_missing`, `weights_corrupt`, `device_unavailable`,
`config_invalid`; anything else is `unhandled_exception`.

Inputs are synthetic: results support performance and numerical-equivalence checks, not
classification-accuracy claims.
