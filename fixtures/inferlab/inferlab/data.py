"""Deterministic input set.

Images are generated from a fixed seed and stored as PNG-encoded bytes, the way a real
pipeline would hold files read from disk. `decode_and_preprocess` turns one encoded image
into a normalised CHW float tensor using standard ImageNet evaluation preprocessing.
"""
from __future__ import annotations

import io

import numpy as np
import torch
from PIL import Image

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def make_encoded_images(num_images: int, size: int, seed: int) -> list[bytes]:
    """`size` is the source resolution (square), like camera images read from disk."""
    rng = np.random.default_rng(seed)
    out = []
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    for _ in range(num_images):
        c0, c1 = rng.uniform(0, 255, 3), rng.uniform(0, 255, 3)
        ang = rng.uniform(0, np.pi)
        t = (np.cos(ang) * xx + np.sin(ang) * yy)[..., None]
        img = c0 * (1 - t) + c1 * t
        fx, fy = rng.uniform(2, 9, 2)
        img += 25 * np.sin(2 * np.pi * (fx * xx + fy * yy))[..., None]
        arr = np.clip(img, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, "RGB").save(buf, format="PNG")
        out.append(buf.getvalue())
    return out


def decode_and_preprocess(encoded: bytes, resize: int, crop: int) -> torch.Tensor:
    with Image.open(io.BytesIO(encoded)) as im:
        im = im.convert("RGB").resize((resize, resize), Image.BILINEAR)
        left = (resize - crop) // 2
        im = im.crop((left, left, left + crop, left + crop))
        arr = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return (t - MEAN) / STD


def preprocess_all(encoded: list[bytes], resize: int, crop: int) -> list[torch.Tensor]:
    return [decode_and_preprocess(e, resize, crop) for e in encoded]
