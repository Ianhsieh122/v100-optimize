"""Register high-priority `volta_sm70` backend in comfy_kitchen with strict per-device sm_70 guard."""

from __future__ import annotations

import sys
import types
import torch

_CK_PATCHED = False


def _sm70_only_rule(kwargs):
    from comfy_kitchen.constraints import ValidationResult
    import volta_native

    if not volta_native.is_enabled():
        return ValidationResult.fail("__volta__", "volta_native is disabled")
    x = kwargs.get("x")
    if x is None or not isinstance(x, torch.Tensor) or not x.is_cuda:
        return ValidationResult.fail("x", "requires CUDA tensor on sm_70")
    dev_idx = x.device.index
    if not volta_native.is_sm70_device(dev_idx):
        return ValidationResult.fail("x", f"device cuda:{dev_idx} is not sm_70")
    scale = kwargs.get("scale")
    if isinstance(scale, torch.Tensor) and (not scale.is_cuda or scale.device.index != dev_idx):
        return ValidationResult.fail("scale", f"must reside on cuda:{dev_idx}")
    return ValidationResult.ok()


def _quantize_per_tensor_fp8(
    x: torch.Tensor,
    scale: torch.Tensor,
    output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    return torch.ops.volta_native.quantize_per_tensor_fp8(x, scale, output_type)


def _dequantize_per_tensor_fp8(
    x: torch.Tensor,
    scale: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return torch.ops.volta_native.dequantize_per_tensor_fp8(x, scale, output_type)


def install_comfy_kitchen_patches() -> bool:
    global _CK_PATCHED
    if _CK_PATCHED:
        return True
    try:
        import comfy_kitchen as ck  # noqa: F401
        from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint
        from comfy_kitchen.registry import registry
    except ImportError:
        return False

    mod = types.ModuleType("volta_native._ck_backend")
    mod.quantize_per_tensor_fp8 = _quantize_per_tensor_fp8
    mod.dequantize_per_tensor_fp8 = _dequantize_per_tensor_fp8

    fp_dtypes = frozenset({torch.float32, torch.float16, torch.bfloat16})
    fp8_dtypes = frozenset({torch.float8_e4m3fn, torch.float8_e5m2})

    capabilities = {
        "quantize_per_tensor_fp8": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=fp_dtypes),
                "scale": ParamConstraint(dtypes=frozenset({torch.float32})),
                "output_type": ParamConstraint(dtypes=fp8_dtypes),
            },
            default_devices=frozenset({"cuda"}),
            call_rules=(_sm70_only_rule,),
        ),
        "dequantize_per_tensor_fp8": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=fp8_dtypes),
                "scale": ParamConstraint(dtypes=frozenset({torch.float32})),
                "output_type": ParamConstraint(dtypes=fp_dtypes),
            },
            default_devices=frozenset({"cuda"}),
            call_rules=(_sm70_only_rule,),
        ),
    }

    registry.register("volta_sm70", mod, capabilities)
    prio = [p for p in registry._priority if p != "volta_sm70"]
    registry.set_priority(["volta_sm70", *prio])
    _CK_PATCHED = True
    return True
