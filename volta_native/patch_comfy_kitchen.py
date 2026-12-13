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

    primary = None
    primary_name = "x"
    for key in ("x", "qx", "a"):
        val = kwargs.get(key)
        if val is not None:
            primary = val
            primary_name = key
            break

    if primary is None or not isinstance(primary, torch.Tensor) or not primary.is_cuda:
        return ValidationResult.fail(primary_name, "requires CUDA tensor on sm_70")
    dev_idx = primary.device.index
    if not volta_native.is_sm70_device(dev_idx):
        return ValidationResult.fail(primary_name, f"device cuda:{dev_idx} is not sm_70")

    for key in (
        "x", "qx", "a", "b", "scale", "per_tensor_scale", "block_scales",
        "tensor_scale_a", "tensor_scale_b", "block_scale_a", "block_scale_b",
        "bias", "alpha",
    ):
        val = kwargs.get(key)
        if isinstance(val, torch.Tensor):
            if not val.is_cuda or val.device.index != dev_idx:
                return ValidationResult.fail(key, f"must reside on cuda:{dev_idx}")
    return ValidationResult.ok()


def _log_ck_op(op_name: str) -> None:
    import volta_native

    if volta_native.is_logging():
        sys.stderr.write(f"[volta_native] comfy_kitchen.volta_sm70.{op_name}\n")


def _quantize_per_tensor_fp8(
    x: torch.Tensor,
    scale: torch.Tensor,
    output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    _log_ck_op("quantize_per_tensor_fp8")
    return torch.ops.volta_native.quantize_per_tensor_fp8(x, scale, output_type)


def _dequantize_per_tensor_fp8(
    x: torch.Tensor,
    scale: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    _log_ck_op("dequantize_per_tensor_fp8")
    return torch.ops.volta_native.dequantize_per_tensor_fp8(x, scale, output_type)


def _quantize_nvfp4(
    x: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    epsilon: float = 0.0,
    pad_16x: bool = False,
    hi_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(per_tensor_scale, torch.nn.Parameter):
        per_tensor_scale = per_tensor_scale.data
    _log_ck_op("quantize_nvfp4")
    return torch.ops.volta_native.quantize_nvfp4(x, per_tensor_scale, float(epsilon), bool(pad_16x), bool(hi_first))


def _dequantize_nvfp4(
    qx: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    block_scales: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
    hi_first: bool = True,
) -> torch.Tensor:
    if isinstance(per_tensor_scale, torch.nn.Parameter):
        per_tensor_scale = per_tensor_scale.data
    _log_ck_op("dequantize_nvfp4")
    return torch.ops.volta_native.dequantize_nvfp4(qx, per_tensor_scale, block_scales, output_type, bool(hi_first))


def _scaled_mm_nvfp4(
    a: torch.Tensor,
    b: torch.Tensor,
    tensor_scale_a: torch.Tensor,
    tensor_scale_b: torch.Tensor,
    block_scale_a: torch.Tensor,
    block_scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(a, torch.nn.Parameter):
        a = a.data
    if isinstance(b, torch.nn.Parameter):
        b = b.data
    if isinstance(tensor_scale_a, torch.nn.Parameter):
        tensor_scale_a = tensor_scale_a.data
    if isinstance(tensor_scale_b, torch.nn.Parameter):
        tensor_scale_b = tensor_scale_b.data
    if isinstance(block_scale_a, torch.nn.Parameter):
        block_scale_a = block_scale_a.data
    if isinstance(block_scale_b, torch.nn.Parameter):
        block_scale_b = block_scale_b.data
    if isinstance(bias, torch.nn.Parameter):
        bias = bias.data
    if isinstance(alpha, torch.nn.Parameter):
        alpha = alpha.data
    if out_dtype is None:
        out_dtype = torch.bfloat16
    _log_ck_op("scaled_mm_nvfp4")
    return torch.ops.volta_native.nvfp4_gemm(
        a, b, tensor_scale_a, tensor_scale_b, block_scale_a, block_scale_b,
        bias, out_dtype, alpha, True,
    )


def install_comfy_kitchen_patches() -> bool:
    global _CK_PATCHED
    if _CK_PATCHED:
        return True
    try:
        import comfy_kitchen as ck  # noqa: F401
        from comfy_kitchen.constraints import ExactDims, FunctionConstraints, ParamConstraint
        from comfy_kitchen.registry import registry
        from comfy_kitchen.tensor.base import QuantizedTensor, dequantize_args, register_layout_op
        from comfy_kitchen.tensor.fp8 import TensorCoreFP8Layout
        from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout, _slice_to_original_shape
    except ImportError:
        return False

    mod = types.ModuleType("volta_native._ck_backend")
    mod.quantize_per_tensor_fp8 = _quantize_per_tensor_fp8
    mod.dequantize_per_tensor_fp8 = _dequantize_per_tensor_fp8
    mod.quantize_nvfp4 = _quantize_nvfp4
    mod.dequantize_nvfp4 = _dequantize_nvfp4
    mod.scaled_mm_nvfp4 = _scaled_mm_nvfp4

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
        "quantize_nvfp4": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=fp_dtypes, shape_rules=(ExactDims(2),)),
                "per_tensor_scale": ParamConstraint(dtypes=frozenset({torch.float32})),
            },
            default_devices=frozenset({"cuda"}),
            call_rules=(_sm70_only_rule,),
        ),
        "dequantize_nvfp4": FunctionConstraints(
            params={
                "qx": ParamConstraint(dtypes=frozenset({torch.uint8}), shape_rules=(ExactDims(2),)),
                "per_tensor_scale": ParamConstraint(dtypes=frozenset({torch.float32})),
                "block_scales": ParamConstraint(dtypes=frozenset({torch.float8_e4m3fn})),
                "output_type": ParamConstraint(dtypes=fp_dtypes),
            },
            default_devices=frozenset({"cuda"}),
            call_rules=(_sm70_only_rule,),
        ),
        "scaled_mm_nvfp4": FunctionConstraints(
            params={
                "a": ParamConstraint(dtypes=frozenset({torch.uint8}), shape_rules=(ExactDims(2),)),
                "b": ParamConstraint(dtypes=frozenset({torch.uint8}), shape_rules=(ExactDims(2),)),
                "tensor_scale_a": ParamConstraint(dtypes=frozenset({torch.float32})),
                "tensor_scale_b": ParamConstraint(dtypes=frozenset({torch.float32})),
                "block_scale_a": ParamConstraint(dtypes=frozenset({torch.float8_e4m3fn})),
                "block_scale_b": ParamConstraint(dtypes=frozenset({torch.float8_e4m3fn})),
                "out_dtype": ParamConstraint(dtypes=fp_dtypes),
            },
            default_devices=frozenset({"cuda"}),
            call_rules=(_sm70_only_rule,),
        ),
    }

    registry.register("volta_sm70", mod, capabilities)
    prio = [p for p in registry._priority if p != "volta_sm70"]
    registry.set_priority(["volta_sm70", *prio])

    orig_nvfp4_supports = TensorCoreNVFP4Layout.supports_fast_matmul.__func__

    @classmethod
    def _volta_nvfp4_supports_fast_matmul(cls) -> bool:
        import volta_native

        if volta_native.is_enabled() and torch.cuda.is_available():
            if volta_native.is_sm70_device(torch.cuda.current_device()):
                return True
        return orig_nvfp4_supports(cls)

    TensorCoreNVFP4Layout.supports_fast_matmul = _volta_nvfp4_supports_fast_matmul

    orig_fp8_supports = TensorCoreFP8Layout.supports_fast_matmul.__func__

    @classmethod
    def _volta_fp8_supports_fast_matmul(cls) -> bool:
        import volta_native

        if volta_native.is_enabled() and torch.cuda.is_available():
            if volta_native.is_sm70_device(torch.cuda.current_device()):
                return True
        return orig_fp8_supports(cls)

    TensorCoreFP8Layout.supports_fast_matmul = _volta_fp8_supports_fast_matmul

    @register_layout_op(torch.ops.aten.addmm.default, TensorCoreNVFP4Layout)
    def _volta_handle_nvfp4_addmm(qt, args, kwargs):
        import volta_native

        bias, a, b = args[0], args[1], args[2]
        beta = kwargs.get("beta", 1)
        alpha = kwargs.get("alpha", 1)
        if (
            beta == 1
            and alpha == 1
            and isinstance(a, QuantizedTensor)
            and isinstance(b, QuantizedTensor)
            and a._qdata.dim() == 2
            and b._qdata.dim() == 2
            and not getattr(a._params, "transposed", False)
            and getattr(b._params, "transposed", False)
            and a._qdata.is_cuda
            and volta_native.is_enabled()
            and volta_native.is_sm70_device(a._qdata.device.index)
        ):
            a_qdata, scale_a, block_scale_a = TensorCoreNVFP4Layout.get_plain_tensors(a)
            b_qdata, scale_b, block_scale_b = TensorCoreNVFP4Layout.get_plain_tensors(b)
            out_dtype = kwargs.get("out_dtype", a._params.orig_dtype)
            result = ck.scaled_mm_nvfp4(
                a_qdata,
                b_qdata,
                tensor_scale_a=scale_a,
                tensor_scale_b=scale_b,
                block_scale_a=block_scale_a,
                block_scale_b=block_scale_b,
                bias=bias,
                out_dtype=out_dtype,
            )
            return _slice_to_original_shape(result, a._params.orig_shape[0], b._params.orig_shape[1])
        if (
            isinstance(a, QuantizedTensor)
            and isinstance(b, QuantizedTensor)
            and a._qdata.is_cuda
            and volta_native.is_enabled()
            and volta_native.is_sm70_device(a._qdata.device.index)
            and torch.ops.volta_native.is_strict_mode()
        ):
            raise RuntimeError(
                "VOLTA_NATIVE_STRICT: TensorCoreNVFP4Layout aten::addmm attempted eager dequantize fallback on sm_70"
            )
        return torch.addmm(*dequantize_args(args), **kwargs)

    _CK_PATCHED = True
    return True
