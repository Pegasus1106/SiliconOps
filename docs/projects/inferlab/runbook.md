# inferlab validation runbook

Owner: validation team. Applies to the `inferlab` benchmark run by SiliconOps.

## Environment

- Validation runner: container image `siliconops/runner`, CPU only, 2 CPUs and 3 GB per job, no network.
- Model weights are provisioned read-only at `/weights/resnet18-f37072fd.pth`
  (ResNet18 ImageNet weights, SHA256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`).
  No other weight files are published. Asset layout changes need a provisioning change first.
- The input set is 64 deterministic synthetic 1024x1024 images, resized to 256 and centre-cropped to 224.

## Acceptance limits (frozen)

- Numerical correctness: logits must match the known-good revision within `atol=1e-4`, `rtol=1e-3`,
  evaluated in float32. A revision may not loosen these limits in its own `config.yaml`;
  the project limits always apply.
- Throughput: within 10% of the known-good revision at batch size 8 on the same runner.

## Performance expectations

The timed loop should only assemble already-preprocessed tensors and run the model.
Decoding and resizing belong to setup (`stage_seconds.setup_preprocess`), outside the timed loop.
On the standard runner, ResNet18 float32 at batch 8 runs at roughly 30 images/s.

## Precision

Reduced precision (bfloat16/float16) is not approved for validation runs: on the CPU runner it is
slower than float32 and changes outputs beyond the frozen tolerance.
