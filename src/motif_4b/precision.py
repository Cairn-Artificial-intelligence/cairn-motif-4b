"""Hardware-safe precision and single-GPU placement helpers for Cairn Motif-4B."""

from __future__ import annotations

import math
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
    """Return `(dtype, native_bf16)` safely for inference (CUDA FP16 on T4, BF16 on sm_80+)."""
    import torch

    native_bf16 = has_native_bf16()
    if not torch.cuda.is_available():
        return torch.float32, False
    return (torch.bfloat16 if native_bf16 else torch.float16), native_bf16


def resolve_qwen35_train_dtype() -> tuple[Any, bool]:
    """Return `(train_dtype, use_grad_scaler)` for Qwen3.5-4B SFT/OPSD training.

    On Tesla T4 (sm_75), native FP16 + GradScaler overflows inside GatedDeltaNet +
    chunked LM-head backward (>65,504), producing `gnorm=nan` and silently skipping every
    optimizer step (verified in `colab_smoke_fp16/smoke.log`). `torch.bfloat16` without
    GradScaler provides FP32 exponent range (1e38) and yielded clean finite `gnorm=0.315`
    across the 40-step Colab `motif-4b-v2` run.
    """
    import torch

    if not torch.cuda.is_available():
        return torch.float32, False
    return torch.bfloat16, False


def check_finite_grad_norm(
    gnorm: float,
    nan_streak: int,
    *,
    step: int,
    stage: str,
    max_streak: int = 2,
) -> int:
    """Track consecutive non-finite gradient norms and abort to protect GPU quota."""
    if math.isfinite(gnorm):
        return 0
    new_streak = nan_streak + 1
    if new_streak >= max_streak:
        raise RuntimeError(
            f"Non-finite {stage} grad_norm={gnorm!r} for {new_streak} consecutive steps "
            f"(latest at step {step}); aborting immediately to protect GPU quota."
        )
    return new_streak
