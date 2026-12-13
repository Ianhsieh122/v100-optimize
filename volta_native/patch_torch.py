"""Targeted PyTorch capability hooks for Tesla V100 (sm_70) without global arch spoofing."""

from __future__ import annotations

import functools
import torch

_PATCHED = False
_ORIG_IS_BF16_SUPPORTED = None


def _is_sm70(device=None) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        idx = torch.cuda.current_device() if device is None else torch._utils._get_device_index(device, optional=True)
        return torch.cuda.get_device_capability(idx) == (7, 0)
    except Exception:
        return False


def install_torch_patches() -> None:
    global _PATCHED, _ORIG_IS_BF16_SUPPORTED
    if _PATCHED:
        return
    _ORIG_IS_BF16_SUPPORTED = torch.cuda.is_bf16_supported

    @functools.wraps(_ORIG_IS_BF16_SUPPORTED)
    def _volta_is_bf16_supported(including_emulation: bool = True) -> bool:
        import volta_native

        if volta_native.is_enabled() and _is_sm70():
            return True
        return _ORIG_IS_BF16_SUPPORTED(including_emulation=including_emulation)

    torch.cuda.is_bf16_supported = _volta_is_bf16_supported
    _PATCHED = True
