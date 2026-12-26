"""Hardware-safe precision and single-GPU placement helpers for Cairn Motif-4B."""

from __future__ import annotations

from typing import Any


def has_native_bf16() -> bool:
    """Return True ONLY on GPUs with native hardware bf16 Tensor Cores (Ampere sm_80+).

    PyTorch 2.x's `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`,
    which returns True on Tesla T4 (sm_75) and silently triggers slow software-emulated bf16!
    """
    import torch

    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        major, _ = torch.cuda.get_device_capability(0)
        return major >= 8


def single_gpu_device_map() -> dict[str, int] | None:
    """Pin the model to GPU 0 so Accelerate `device_map='auto'` cannot shard across 2xT4."""
    import torch

    if torch.cuda.is_available():
        return {"": 0}
    return None


def resolve_amp_and_compute_dtype() -> tuple[Any, bool]:
    """Return `(dtype, native_bf16)` safely for CUDA or CPU execution."""
    import torch

    native_bf16 = has_native_bf16()
    if not torch.cuda.is_available():
        return torch.float32, False
    return (torch.bfloat16 if native_bf16 else torch.float16), native_bf16
