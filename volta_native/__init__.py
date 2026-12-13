"""volta-native: Zero-Edit BF16, FP8, NVFP4 & FlashAttention Compute Runtime for NVIDIA Tesla V100 (sm_70)."""

from __future__ import annotations

import os
import threading
from typing import Dict

_INIT_LOCK = threading.Lock()
_LOADED_C = False
_ENABLED = False


def _ensure_loaded() -> None:
    global _LOADED_C, _ENABLED
    if _LOADED_C:
        return
    with _INIT_LOCK:
        if _LOADED_C:
            return
        import sys
        import torch  # noqa: F401
        import volta_native._C  # noqa: F401
        from .patch_torch import install_torch_patches

        install_torch_patches()
        if "comfy_kitchen" in sys.modules:
            from .patch_comfy_kitchen import install_comfy_kitchen_patches

            install_comfy_kitchen_patches()
        _LOADED_C = True
        disabled = os.environ.get("VOLTA_NATIVE_DISABLE", "0") == "1"
        _ENABLED = not disabled
        strict = os.environ.get("VOLTA_NATIVE_STRICT", "0") == "1"
        log = os.environ.get("VOLTA_NATIVE_LOG", "0") == "1"
        torch.ops.volta_native.set_config(_ENABLED, strict, log)


def enable() -> None:
    """Enable volta-native kernel dispatch on sm_70 devices."""
    global _ENABLED
    _ensure_loaded()
    import torch

    strict = os.environ.get("VOLTA_NATIVE_STRICT", "0") == "1"
    log = os.environ.get("VOLTA_NATIVE_LOG", "0") == "1"
    torch.ops.volta_native.set_config(True, strict, log)
    _ENABLED = True


def disable() -> None:
    """Disable volta-native kernel dispatch (pass all ops through to stock PyTorch)."""
    global _ENABLED
    _ensure_loaded()
    import torch

    strict = os.environ.get("VOLTA_NATIVE_STRICT", "0") == "1"
    log = os.environ.get("VOLTA_NATIVE_LOG", "0") == "1"
    torch.ops.volta_native.set_config(False, strict, log)
    _ENABLED = False


def is_enabled() -> bool:
    return _ENABLED


def strict_mode(enabled: bool = True) -> None:
    """Toggle strict zero-fallback mode."""
    _ensure_loaded()
    import torch

    log = os.environ.get("VOLTA_NATIVE_LOG", "0") == "1"
    torch.ops.volta_native.set_config(_ENABLED, bool(enabled), log)


def get_stats() -> Dict[str, int]:
    """Return atomic C++ dispatch and passthrough telemetry counters."""
    _ensure_loaded()
    import torch

    vals = torch.ops.volta_native.get_stats()
    keys = (
        "bf16_mm_calls",
        "bf16_addmm_calls",
        "bf16_bmm_calls",
        "fp8_scaled_mm_calls",
        "nvfp4_mm_calls",
        "sdpa_calls",
        "passthrough_non_sm70_calls",
        "passthrough_other_dtype_calls",
        "fallback_calls",
        "fp8_quant_calls",
        "fp8_dequant_calls",
        "nvfp4_quant_calls",
        "nvfp4_dequant_calls",
    )
    return dict(zip(keys, vals))


def reset_stats() -> None:
    """Reset all C++ telemetry counters to zero."""
    _ensure_loaded()
    import torch

    torch.ops.volta_native.reset_stats()


def is_sm70_device(device_idx: int) -> bool:
    _ensure_loaded()
    import torch

    return bool(torch.ops.volta_native.is_sm70_device(int(device_idx)))
