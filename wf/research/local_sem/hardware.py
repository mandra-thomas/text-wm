"""Detect the machine that will run a job and map it onto a frozen profile.

Profiles use the roster's own `gpu_min_gb`. A smaller or quantized checkpoint is
never substituted for the pinned revision.
"""
from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DeviceInfo:
    backend: str          # "cuda", "mps", or "cpu"
    name: str
    memory_gb: float | None
    count: int

    def as_dict(self) -> dict:
        return asdict(self)


def detect_device() -> DeviceInfo:
    forced = os.environ.get("LOCAL_SEM_DEVICE", "").strip().lower()
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and (forced in ("", "cuda")) and torch.cuda.is_available():
        idx = int(os.environ.get("LOCAL_SEM_CUDA_INDEX", "0"))
        props = torch.cuda.get_device_properties(idx)
        mem = getattr(props, "total_memory", None) or getattr(props, "total_mem", 0)
        return DeviceInfo("cuda", torch.cuda.get_device_name(idx), mem / (1024 ** 3), torch.cuda.device_count())
    if torch is not None and forced in ("", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return DeviceInfo("mps", platform.processor() or "mps", None, 1)
    return DeviceInfo("cpu", platform.processor() or platform.machine(), None, 0)


def profile_for(memory_gb: float | None, backend: str) -> dict:
    """Conservative batch and context settings. Memory is the visible device memory."""
    if backend != "cuda" or memory_gb is None:
        return {
            "name": "cpu-only",
            "batch_size": 1,
            "max_new_tokens": 64,
            "dtype": None,
            "allow_models": [],
            "reason": "no CUDA device; pinned checkpoints are not run on CPU or on an unmeasured GPU",
        }
    # bf16 weights plus KV cache. The roster's gpu_min_gb already encodes the floor.
    if memory_gb < 24:
        return {
            "name": "below-24gb",
            "batch_size": 1,
            "max_new_tokens": 64,
            "dtype": "bfloat16",
            "allow_models": [],
            "reason": "visible memory is below the 24 GB floor of the 7B–9B roster",
        }
    allow = ["qwen3-8b", "llama3.1-8b", "qwen3.5-9b", "mistral-7b-v0.3", "olmo2-7b"]
    name = "24gb"
    batch = 1
    if memory_gb >= 40:
        name = "40gb"
        batch = 2
    if memory_gb >= 80:
        name = "80gb"
        batch = 2
        allow = allow + ["qwen3.8-27b", "gemma4-31b-it"]
    return {
        "name": name,
        "batch_size": batch,
        "max_new_tokens": 64,
        "dtype": "bfloat16",
        "allow_models": allow,
        "reason": "full pinned checkpoint, no quantization",
    }


def model_allowed(tag: str, info: DeviceInfo, gpu_min_gb: int) -> tuple[bool, str]:
    prof = profile_for(info.memory_gb, info.backend)
    if info.backend != "cuda":
        return False, prof["reason"]
    if info.memory_gb is None or info.memory_gb + 0.5 < gpu_min_gb:
        return False, f"visible memory {info.memory_gb} GB is below {tag}'s gpu_min_gb {gpu_min_gb}"
    if tag not in prof["allow_models"]:
        return False, f"{tag} is outside profile {prof['name']}"
    return True, prof["name"]
