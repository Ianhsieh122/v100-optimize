"""volta-native: Zero-Edit BF16, FP8, NVFP4 & FlashAttention Compute Runtime for NVIDIA Tesla V100 (sm_70)."""

from __future__ import annotations

import os
import threading
from typing import Dict

_INIT_LOCK = threading.Lock()
_LOADED_C = False
_ENABLED = False
_STRICT = False
_LOG = False
_SM70_CACHE: Dict[int, bool] = {}


def _ensure_loaded() -> None:
    global _LOADED_C, _ENABLED, _STRICT, _LOG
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
        ck_mod = sys.modules.get("comfy_kitchen")
        if (
            ck_mod is not None
            and hasattr(ck_mod, "registry")
            and hasattr(ck_mod, "list_backends")
            and hasattr(ck_mod, "scaled_mm_nvfp4")
        ):
            from .patch_comfy_kitchen import install_comfy_kitchen_patches

            install_comfy_kitchen_patches()
        cmm_mod = sys.modules.get("comfy.model_management")
        if (
            cmm_mod is not None
            and hasattr(cmm_mod, "should_use_bf16")
            and hasattr(cmm_mod, "supports_fp8_compute")
        ):
            from .patch_comfy_model_management import install_comfy_model_management_patches

            install_comfy_model_management_patches(cmm_mod)
        _LOADED_C = True
        disabled = os.environ.get("VOLTA_NATIVE_DISABLE", "0") == "1"
        _ENABLED = not disabled
        _STRICT = os.environ.get("VOLTA_NATIVE_STRICT", "0") == "1"
        _LOG = os.environ.get("VOLTA_NATIVE_LOG", "0") == "1"
        torch.ops.volta_native.set_config(_ENABLED, _STRICT, _LOG)


def enable() -> None:
    """Enable volta-native kernel dispatch on sm_70 devices."""
    global _ENABLED
    _ensure_loaded()
    import torch

    _ENABLED = True
    torch.ops.volta_native.set_config(True, _STRICT, _LOG)


def disable() -> None:
    """Disable volta-native kernel dispatch (pass all ops through to stock PyTorch)."""
    global _ENABLED
    _ensure_loaded()
    import torch

    _ENABLED = False
    torch.ops.volta_native.set_config(False, _STRICT, _LOG)


def is_enabled() -> bool:
    return _ENABLED


def strict_mode(enabled: bool = True) -> None:
    """Toggle strict zero-fallback mode."""
    global _STRICT
    _ensure_loaded()
    import torch

    _STRICT = bool(enabled)
    torch.ops.volta_native.set_config(_ENABLED, _STRICT, _LOG)


def is_strict() -> bool:
    return _STRICT


def set_logging(enabled: bool = True) -> None:
    """Toggle dispatch logging."""
    global _LOG
    _ensure_loaded()
    import torch

    _LOG = bool(enabled)
    torch.ops.volta_native.set_config(_ENABLED, _STRICT, _LOG)


def is_logging() -> bool:
    return _LOG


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
    idx = int(device_idx)
    cached = _SM70_CACHE.get(idx)
    if cached is not None:
        return cached
    _ensure_loaded()
    import torch

    res = bool(torch.ops.volta_native.is_sm70_device(idx))
    _SM70_CACHE[idx] = res
    return res


def clear_caches() -> None:
    """Release persistent per-device scratch workspaces and cached scale buffers."""
    if not _LOADED_C:
        return
    import torch

    torch.ops.volta_native.clear_caches()
