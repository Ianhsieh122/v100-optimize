"""Register high-priority `volta_sm70` backend in comfy_kitchen with strict per-device sm_70 guard."""

from __future__ import annotations

import sys
import types
import torch

_CK_PATCHED = False
_OK_RESULT = None


def _sm70_only_rule(kwargs):
    global _OK_RESULT
    import volta_native

    if not volta_native._ENABLED:
        from comfy_kitchen.constraints import ValidationResult
        return ValidationResult.fail("__volta__", "volta_native is disabled")

    primary = kwargs.get("x")
    if primary is None:
        primary = kwargs.get("qx")
    if primary is None:
        primary = kwargs.get("a")

    if primary is None or not isinstance(primary, torch.Tensor) or not primary.is_cuda:
        from comfy_kitchen.constraints import ValidationResult
        return ValidationResult.fail("x", "requires CUDA tensor on sm_70")
    dev_idx = primary.device.index
    if not volta_native.is_sm70_device(dev_idx):
        from comfy_kitchen.constraints import ValidationResult
        return ValidationResult.fail("x", f"device cuda:{dev_idx} is not sm_70")

    for val in kwargs.values():
        if isinstance(val, torch.Tensor):
            if not val.is_cuda or val.device.index != dev_idx:
                from comfy_kitchen.constraints import ValidationResult
                return ValidationResult.fail("tensor", f"must reside on cuda:{dev_idx}")
    if _OK_RESULT is None:
        from comfy_kitchen.constraints import ValidationResult
        _OK_RESULT = ValidationResult.ok()
    return _OK_RESULT


def _log_ck_op(op_name: str) -> None:
    import volta_native

    if volta_native._LOG:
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


_NVFP4_GEMM_OP = None
_PARAM_TYPE = torch.nn.Parameter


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
    global _NVFP4_GEMM_OP
    if _NVFP4_GEMM_OP is None:
        _NVFP4_GEMM_OP = torch.ops.volta_native.nvfp4_gemm.default
    if type(bias) is _PARAM_TYPE:
        bias = bias.data
    if type(tensor_scale_b) is _PARAM_TYPE:
        tensor_scale_b = tensor_scale_b.data
    if out_dtype is None:
        out_dtype = torch.bfloat16
    if bias is not None and bias.dim() == 1 and 0 < (b.shape[0] - bias.numel()) < 16:
        bias = torch.nn.functional.pad(bias, (0, b.shape[0] - bias.numel()))
    _log_ck_op("scaled_mm_nvfp4")
    return _NVFP4_GEMM_OP(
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
        same_sm70_device = (
            isinstance(a, QuantizedTensor)
            and isinstance(b, QuantizedTensor)
            and a._qdata.is_cuda
            and b._qdata.is_cuda
            and a._qdata.device == b._qdata.device
            and volta_native.is_enabled()
            and volta_native.is_sm70_device(a._qdata.device.index)
        )
        bias_same_device = True
        if isinstance(bias, QuantizedTensor):
            bias_same_device = bias._qdata.is_cuda and (
                not same_sm70_device or bias._qdata.device == a._qdata.device
            )
        elif isinstance(bias, torch.Tensor):
            bias_same_device = bias.is_cuda and (
                not same_sm70_device or bias.device == a._qdata.device
            )
        if (
            same_sm70_device
            and bias_same_device
            and beta == 1
            and alpha == 1
            and a._qdata.dim() == 2
            and b._qdata.dim() == 2
            and not getattr(a._params, "transposed", False)
            and getattr(b._params, "transposed", False)
        ):
            a_qdata, scale_a, block_scale_a = TensorCoreNVFP4Layout.get_plain_tensors(a)
            b_qdata, scale_b, block_scale_b = TensorCoreNVFP4Layout.get_plain_tensors(b)
            out_dtype = kwargs.get("out_dtype", a._params.orig_dtype)
            orig_m = a._params.orig_shape[0]
            orig_n = b._params.orig_shape[1]
            pad_n = b_qdata.shape[0]

            fused_bias = None
            post_bias = None
            if bias is not None:
                if (
                    isinstance(bias, torch.Tensor)
                    and not isinstance(bias, QuantizedTensor)
                    and bias.dim() == 1
                    and bias.dtype in (torch.float32, torch.float16, torch.bfloat16)
                    and bias.numel() in (orig_n, pad_n)
                ):
                    if bias.numel() == pad_n:
                        fused_bias = bias
                    else:
                        fused_bias = torch.nn.functional.pad(bias, (0, pad_n - bias.numel()))
                else:
                    post_bias = bias

            result = ck.scaled_mm_nvfp4(
                a_qdata,
                b_qdata,
                tensor_scale_a=scale_a,
                tensor_scale_b=scale_b,
                block_scale_a=block_scale_a,
                block_scale_b=block_scale_b,
                bias=fused_bias,
                out_dtype=out_dtype,
            )
            result = _slice_to_original_shape(result, orig_m, orig_n)
            if post_bias is not None:
                if isinstance(post_bias, QuantizedTensor):
                    post_bias = post_bias.dequantize()
                result = (result + post_bias).to(result.dtype)
            return result
        if (
            same_sm70_device
            and bias_same_device
            and torch.ops.volta_native.is_strict_mode()
        ):
            raise RuntimeError(
                "VOLTA_NATIVE_STRICT: TensorCoreNVFP4Layout aten::addmm attempted eager dequantize fallback on sm_70"
            )
        return torch.addmm(*dequantize_args(args), **kwargs)

    _CK_PATCHED = True
    return True
