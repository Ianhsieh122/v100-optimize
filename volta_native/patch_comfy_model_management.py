"""Targeted ComfyUI comfy.model_management capability hooks for Tesla V100 (sm_70)."""

from __future__ import annotations

import functools
import sys
from typing import Any

import torch


def _resolve_sm70_cuda_device(mm: Any, device: Any) -> bool:
    """Return True iff *device* resolves to an NVIDIA CUDA sm_70 (V100) device."""
    if not torch.cuda.is_available():
        return False
    if hasattr(mm, "is_nvidia") and not mm.is_nvidia():
        return False

    if device is None:
        if (hasattr(mm, "cpu_mode") and mm.cpu_mode()) or (
            hasattr(mm, "mps_mode") and mm.mps_mode()
        ):
            return False
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        dev_idx = torch.cuda.current_device() if device.index is None else device.index
    elif isinstance(device, int) and not isinstance(device, bool):
        dev_idx = device
    elif isinstance(device, str):
        try:
            parsed = torch.device(device)
        except Exception:
            return False
        if parsed.type != "cuda":
            return False
        dev_idx = torch.cuda.current_device() if parsed.index is None else parsed.index
    else:
        return False

    if dev_idx < 0 or dev_idx >= torch.cuda.device_count():
        return False

    import volta_native

    return bool(volta_native.is_sm70_device(dev_idx))


def install_comfy_model_management_patches(mm: Any = None) -> bool:
    """Patch comfy.model_management BF16/FP8/NVFP4 capability probes for sm_70 only.

    Idempotent per module object. Returns False if comfy.model_management is not
    yet loaded or has not finished defining its capability functions.
    """
    if mm is None:
        mm = sys.modules.get("comfy.model_management")
    if mm is None:
        return False
    if getattr(mm, "_volta_native_patched", False):
        return True

    # comfy/model_management.py imports comfy.quant_ops (which imports comfy_kitchen)
    # near the top of the file, long before should_use_bf16 / supports_fp8_compute
    # are defined. Wait until those definitions exist.
    if not (hasattr(mm, "should_use_bf16") and hasattr(mm, "supports_fp8_compute")):
        return False

    orig_should_use_bf16 = mm.should_use_bf16
    orig_supports_fp8 = mm.supports_fp8_compute
    orig_supports_nvfp4 = getattr(mm, "supports_nvfp4_compute", None)

    @functools.wraps(orig_should_use_bf16)
    def _volta_should_use_bf16(
        device: Any = None,
        model_params: int = 0,
        prioritize_performance: bool = True,
        manual_cast: bool = False,
    ) -> bool:
        import volta_native

        if (
            volta_native.is_enabled()
            and not getattr(mm, "FORCE_FP32", False)
            and not (hasattr(mm, "cpu_mode") and mm.cpu_mode())
            and not (hasattr(mm, "mps_mode") and mm.mps_mode())
            and _resolve_sm70_cuda_device(mm, device)
        ):
            return True
        return orig_should_use_bf16(
            device=device,
            model_params=model_params,
            prioritize_performance=prioritize_performance,
            manual_cast=manual_cast,
        )

    @functools.wraps(orig_supports_fp8)
    def _volta_supports_fp8_compute(device: Any = None) -> bool:
        import volta_native

        if volta_native.is_enabled() and _resolve_sm70_cuda_device(mm, device):
            return True
        return orig_supports_fp8(device)

    mm.should_use_bf16 = _volta_should_use_bf16
    mm.supports_fp8_compute = _volta_supports_fp8_compute

    originals: dict[str, Any] = {
        "should_use_bf16": orig_should_use_bf16,
        "supports_fp8_compute": orig_supports_fp8,
    }

    if orig_supports_nvfp4 is not None:

        @functools.wraps(orig_supports_nvfp4)
        def _volta_supports_nvfp4_compute(device: Any = None) -> bool:
            import volta_native

            if volta_native.is_enabled() and _resolve_sm70_cuda_device(mm, device):
                return True
            return orig_supports_nvfp4(device)

        mm.supports_nvfp4_compute = _volta_supports_nvfp4_compute
        originals["supports_nvfp4_compute"] = orig_supports_nvfp4

    mm._volta_native_originals = originals
    mm._volta_native_patched = True

    import volta_native

    if volta_native.is_logging():
        sys.stderr.write("[volta_native] patched comfy.model_management capability probes for sm_70\n")

    return True
