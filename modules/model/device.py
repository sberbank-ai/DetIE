# coding: utf-8
"""Device selection for machines without CUDA (Apple Silicon: MPS, otherwise CPU).

Override with the DETIE_DEVICE environment variable, e.g. DETIE_DEVICE=cpu.
"""
import os
from typing import Optional

import torch


def get_device(preferred: Optional[str] = None) -> torch.device:
    name = preferred or os.environ.get("DETIE_DEVICE")
    if name:
        return torch.device(name)
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def lightning_accelerator(device: torch.device) -> str:
    """Trainer(accelerator=...) name for a torch device."""
    return {"cuda": "gpu", "mps": "mps", "cpu": "cpu"}[device.type]
