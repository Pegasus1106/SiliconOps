"""Model construction and device/dtype selection."""
from __future__ import annotations

from pathlib import Path

import torch
import torchvision

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


class AssetError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise AssetError("device_unavailable", "device 'cuda' requested but CUDA is not available")
    if requested == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise AssetError("device_unavailable", "device 'mps' requested but MPS is not available")
    return torch.device(requested)


def load_model(weights: str, dtype: str, device: torch.device) -> torch.nn.Module:
    path = Path(weights)
    if not path.is_file():
        raise AssetError("weights_missing", f"model weights not found: {weights}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = torchvision.models.resnet18(weights=None)
        model.load_state_dict(state)
    except Exception as e:  # noqa: BLE001 - classify any load failure as a corrupt asset
        raise AssetError("weights_corrupt", f"could not load weights from {weights}: {type(e).__name__}") from e
    if dtype not in DTYPES:
        raise AssetError("config_invalid", f"unsupported dtype {dtype!r}")
    return model.eval().to(device=device, dtype=DTYPES[dtype])
