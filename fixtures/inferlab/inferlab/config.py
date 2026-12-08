"""Configuration loading for the inference benchmark."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "model": {"arch": "resnet18", "weights": "/weights/resnet18-f37072fd.pth", "dtype": "float32"},
    "device": "cpu",
    "data": {"num_images": 64, "source_size": 1024, "resize": 256, "crop": 224, "seed": 1234},
    "bench": {"batch_size": 8, "warmup_batches": 2, "threads": 0},
    "correctness": {"atol": 1.0e-4, "rtol": 1.0e-3},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    p = Path(path)
    raw = yaml.safe_load(p.read_text()) if p.exists() else {}
    return _merge(DEFAULTS, raw or {})
