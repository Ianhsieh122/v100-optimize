"""Lightweight (<5ms) lazy startup hook loaded via volta_native.pth."""

from __future__ import annotations

import builtins
import os
import sys

_ACTIVATED = False
_ACTIVATING = False
_CK_ACTIVATED = False
_ORIG_IMPORT = builtins.__import__


def _activate_comfy_kitchen_if_ready() -> None:
    global _CK_ACTIVATED
    if _CK_ACTIVATED or "comfy_kitchen" not in sys.modules:
        return
    ck_mod = sys.modules["comfy_kitchen"]
    if not hasattr(ck_mod, "registry") or not hasattr(ck_mod, "list_backends"):
        return
    try:
        from volta_native.patch_comfy_kitchen import install_comfy_kitchen_patches

        if install_comfy_kitchen_patches():
            _CK_ACTIVATED = True
            if _ACTIVATED:
                builtins.__import__ = _ORIG_IMPORT
    except Exception:
        pass


def _activate_if_ready() -> None:
    global _ACTIVATED, _ACTIVATING
    if _ACTIVATED or _ACTIVATING:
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
    if _ACTIVATED and not _CK_ACTIVATED:
        if name == "comfy_kitchen" or name.startswith("comfy_kitchen."):
            _activate_comfy_kitchen_if_ready()
    return mod


if os.environ.get("VOLTA_NATIVE_DISABLE", "0") != "1":
    if "torch" in sys.modules:
        _activate_if_ready()
    else:
        builtins.__import__ = _volta_lazy_import
