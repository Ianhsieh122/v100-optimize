"""Lightweight (<5ms) lazy startup hook loaded via volta_native.pth."""

from __future__ import annotations

import builtins
import os
import sys

_ACTIVATED = False
_ACTIVATING = False
_CK_ACTIVATED = False
_CK_ACTIVATING = False
_CMM_ACTIVATED = False
_CMM_ACTIVATING = False
_ORIG_IMPORT = builtins.__import__


def _maybe_restore_import() -> None:
    if _ACTIVATED and _CK_ACTIVATED and _CMM_ACTIVATED:
        builtins.__import__ = _ORIG_IMPORT


def _activate_comfy_kitchen_if_ready() -> None:
    global _CK_ACTIVATED, _CK_ACTIVATING
    if _CK_ACTIVATED or _CK_ACTIVATING or "comfy_kitchen" not in sys.modules:
        return
    ck_mod = sys.modules["comfy_kitchen"]
    if (
        not hasattr(ck_mod, "registry")
        or not hasattr(ck_mod, "list_backends")
        or not hasattr(ck_mod, "scaled_mm_nvfp4")
    ):
        return
    _CK_ACTIVATING = True
    try:
        from volta_native.patch_comfy_kitchen import install_comfy_kitchen_patches

        if install_comfy_kitchen_patches():
            _CK_ACTIVATED = True
            _maybe_restore_import()
    except Exception:
        pass
    finally:
        _CK_ACTIVATING = False


def _activate_comfy_model_management_if_ready() -> None:
    global _CMM_ACTIVATED, _CMM_ACTIVATING
    if _CMM_ACTIVATED or _CMM_ACTIVATING or "comfy.model_management" not in sys.modules:
        return
    mm_mod = sys.modules["comfy.model_management"]
    if not hasattr(mm_mod, "should_use_bf16") or not hasattr(mm_mod, "supports_fp8_compute"):
        return
    _CMM_ACTIVATING = True
    try:
        from volta_native.patch_comfy_model_management import (
            install_comfy_model_management_patches,
        )

        if install_comfy_model_management_patches(mm_mod):
            _CMM_ACTIVATED = True
            _maybe_restore_import()
    except Exception:
        pass
    finally:
        _CMM_ACTIVATING = False


def _activate_if_ready() -> None:
    global _ACTIVATED, _ACTIVATING
    if _ACTIVATED or _ACTIVATING:
        return
    if os.environ.get("VOLTA_NATIVE_DISABLE", "0") == "1":
        return
    if "torch" not in sys.modules:
        return
    torch_mod = sys.modules["torch"]
    # Wait until torch is fully initialized (has __version__ and ops)
    if not hasattr(torch_mod, "__version__") or not hasattr(torch_mod, "ops"):
        return
    _ACTIVATING = True
    try:
        import volta_native

        volta_native.enable()
        _ACTIVATED = True
        _activate_comfy_kitchen_if_ready()
        _activate_comfy_model_management_if_ready()
    except Exception:
        # Never crash unrelated Python processes
        pass
    finally:
        _ACTIVATING = False


def _volta_lazy_import(name, globals=None, locals=None, fromlist=(), level=0):
    mod = _ORIG_IMPORT(name, globals, locals, fromlist, level)
    if not _ACTIVATED and not _ACTIVATING:
        if name == "torch" or name.startswith("torch."):
            _activate_if_ready()
    if _ACTIVATED and not _CK_ACTIVATED and not _CK_ACTIVATING:
        if name == "comfy_kitchen" or name.startswith("comfy_kitchen.") or "comfy_kitchen" in sys.modules:
            _activate_comfy_kitchen_if_ready()
    if _ACTIVATED and not _CMM_ACTIVATED and not _CMM_ACTIVATING:
        if "comfy.model_management" in sys.modules:
            _activate_comfy_model_management_if_ready()
    return mod


if os.environ.get("VOLTA_NATIVE_DISABLE", "0") != "1":
    if "torch" in sys.modules:
        _activate_if_ready()
    if not (_ACTIVATED and _CK_ACTIVATED and _CMM_ACTIVATED):
        builtins.__import__ = _volta_lazy_import
