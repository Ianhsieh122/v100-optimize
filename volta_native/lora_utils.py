"""QLoRA & LoRA fine-tuning layers for Tesla V100 (sm_70): frozen FP8 / NVFP4 base + trainable Virtual-BF16 LoRA."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import volta_native

_FP8_E4M3_MAX = 448.0
_NVFP4_E2M1_MAX = 6.0


def _is_volta_active(tensor: torch.Tensor) -> bool:
    if not tensor.is_cuda or not volta_native.is_enabled():
        return False
    dev_idx = tensor.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    return volta_native.is_sm70_device(dev_idx)


def _eager_dequantize_fp8(qdata: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return (qdata.float() * scale.float()).to(out_dtype)


def _try_import_ck_tensors():
    try:
        from comfy_kitchen.tensor.base import QuantizedTensor
        from comfy_kitchen.tensor.fp8 import TensorCoreFP8Layout
        from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout

        return QuantizedTensor, TensorCoreFP8Layout, TensorCoreNVFP4Layout
    except ImportError:
        return None, None, None


def _fit_bias_to_n(
    bias: Optional[torch.Tensor],
    pad_n: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Return a 1D bias of length pad_n for fused NVFP4 epilogue, or None if not fusable."""
    if bias is None or bias.dim() != 1 or bias.device != device:
        return None
    if bias.numel() == pad_n:
        return bias
    if bias.numel() < pad_n:
        return F.pad(bias, (0, pad_n - bias.numel()))
    return None


def _eager_dequantize_nvfp4(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    block_scale: torch.Tensor,
    out_dtype: torch.dtype,
    orig_out: int,
    orig_in: int,
) -> torch.Tensor:
    try:
        from comfy_kitchen.backends import eager as ck_eager
    except ImportError as exc:
        raise ImportError(
            "Eager (non-sm_70 / CPU) NVFP4 dequantization requires 'comfy-kitchen'. "
            "Install it with: pip install 'volta-native[comfy]'"
        ) from exc

    w = ck_eager.dequantize_nvfp4(qdata, scale, block_scale, out_dtype, True)
    return w[:orig_out, :orig_in]


class _FrozenFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        weight_qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        use_volta = _is_volta_active(x_2d)
        if use_volta:
            amax = torch.amax(x_2d.abs()).float()
            scale_a = (amax / _FP8_E4M3_MAX).clamp(min=1e-12)
            x_q = torch.ops.volta_native.quantize_per_tensor_fp8(
                x_2d, scale_a, torch.float8_e4m3fn
            )
            out = torch._scaled_mm(
                x_q,
                weight_qdata.t(),
                scale_a,
                weight_scale,
                bias=bias,
                out_dtype=torch.bfloat16,
            )
        else:
            w_bf = _eager_dequantize_fp8(weight_qdata, weight_scale, torch.bfloat16)
            out = F.linear(x_2d.to(torch.bfloat16), w_bf, bias)

        ctx.save_for_backward(weight_qdata, weight_scale)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else torch.bfloat16
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        weight_qdata, weight_scale = ctx.saved_tensors
        grad_x = None
        grad_bias = None

        if ctx.needs_input_grad[0]:
            if _is_volta_active(grad_out):
                # Zero-copy FP8 backward: compute dX directly against frozen FP8 weight (no 2x BF16 weight copy!)
                amax = torch.amax(grad_out.abs()).float()
                scale_g = (amax / _FP8_E4M3_MAX).clamp(min=1e-30)
                grad_q = torch.ops.volta_native.quantize_per_tensor_fp8(
                    grad_out, scale_g, torch.float8_e4m3fn
                )
                grad_x = torch._scaled_mm(
                    grad_q,
                    weight_qdata,
                    scale_g,
                    weight_scale,
                    out_dtype=torch.bfloat16,
                )
            else:
                w_bf = _eager_dequantize_fp8(weight_qdata, weight_scale, torch.bfloat16)
                grad_x = torch.mm(grad_out.to(torch.bfloat16), w_bf)

        if ctx.has_bias and ctx.needs_input_grad[3]:
            grad_bias = grad_out.sum(dim=0).to(ctx.bias_dtype)

        return grad_x, None, None, grad_bias


class _FrozenNVFP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        weight_qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_block_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        orig_out: int,
        orig_in: int,
    ) -> torch.Tensor:
        M, K = x_2d.shape
        use_volta = _is_volta_active(x_2d)
        if use_volta:
            pad_16x = (M % 16 != 0) or (K % 16 != 0)
            amax = torch.amax(x_2d.abs()).float()
            scale_a = (amax / (_FP8_E4M3_MAX * _NVFP4_E2M1_MAX)).clamp(min=1e-12)
            qa, bsa = torch.ops.volta_native.quantize_nvfp4(
                x_2d, scale_a, 0.0, pad_16x, True
            )
            pad_out = weight_qdata.shape[0]
            fused_bias = _fit_bias_to_n(bias, pad_out, x_2d.device)
            out = torch.ops.volta_native.nvfp4_gemm(
                qa,
                weight_qdata,
                scale_a,
                weight_scale,
                bsa,
                weight_block_scale,
                fused_bias,
                torch.bfloat16,
                None,
                True,
            )
            if out.shape[0] != M or out.shape[1] != orig_out:
                out = out[:M, :orig_out]
            if bias is not None and fused_bias is None:
                out = out + bias
        else:
            w_bf = _eager_dequantize_nvfp4(
                weight_qdata, weight_scale, weight_block_scale, torch.bfloat16, orig_out, orig_in
            )
            out = F.linear(x_2d.to(torch.bfloat16), w_bf, bias)

        ctx.save_for_backward(weight_qdata, weight_scale, weight_block_scale)
        ctx.orig_out = orig_out
        ctx.orig_in = orig_in
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else torch.bfloat16
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        weight_qdata, weight_scale, weight_block_scale = ctx.saved_tensors
        grad_x = None
        grad_bias = None

        if ctx.needs_input_grad[0]:
            if _is_volta_active(grad_out):
                # Zero-copy NVFP4 backward: tiled on-the-fly SMEM dequant (no 3.6x BF16 weight copy!)
                grad_x = torch.ops.volta_native.nvfp4_bwd_dx(
                    grad_out.to(torch.bfloat16),
                    weight_qdata,
                    weight_scale,
                    weight_block_scale,
                    ctx.orig_in,
                    True,
                )
            else:
                w_bf = _eager_dequantize_nvfp4(
                    weight_qdata,
                    weight_scale,
                    weight_block_scale,
                    torch.bfloat16,
                    ctx.orig_out,
                    ctx.orig_in,
                )
                grad_x = torch.mm(grad_out.to(torch.bfloat16), w_bf)

        if ctx.has_bias and ctx.needs_input_grad[4]:
            grad_bias = grad_out.sum(dim=0).to(ctx.bias_dtype)

        return grad_x, None, None, None, grad_bias, None, None


def _normalize_quant_mode(quant_mode: str) -> str:
    q = quant_mode.strip()
    if q in ("fp8", "FP8", "e4m3fn", "TensorCoreFP8Layout"):
        return "fp8"
    if q in ("nvfp4", "NVFP4", "fp4", "TensorCoreNVFP4Layout"):
        return "nvfp4"
    raise ValueError(f"Unsupported quant_mode={quant_mode!r}; expected 'fp8' or 'nvfp4'")


class VoltaLoRALinear(nn.Module):
    """Frozen FP8 / NVFP4 base linear layer paired with trainable Virtual-BF16 LoRA adapters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 16.0,
        quant_mode: str = "fp8",
        bias: bool = False,
        dropout: float = 0.0,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.quant_mode = _normalize_quant_mode(quant_mode)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        dev = torch.device(device) if device is not None else None

        # Frozen quantized base buffers (no gradient tracking, minimal VRAM footprint)
        if self.quant_mode == "fp8":
            self.register_buffer(
                "weight_qdata",
                torch.zeros(out_features, in_features, dtype=torch.float8_e4m3fn, device=dev),
            )
            self.register_buffer(
                "weight_scale",
                torch.ones((), dtype=torch.float32, device=dev),
            )
            self.register_buffer("weight_block_scale", None)
        else:
            pad_out = ((out_features + 15) // 16) * 16
            pad_in = ((in_features + 15) // 16) * 16
            scale_rows = ((pad_out + 127) // 128) * 128
            scale_cols = (((pad_in // 16) + 3) // 4) * 4
            self.register_buffer(
                "weight_qdata",
                torch.zeros(pad_out, pad_in // 2, dtype=torch.uint8, device=dev),
            )
            self.register_buffer(
                "weight_scale",
                torch.ones((), dtype=torch.float32, device=dev),
            )
            self.register_buffer(
                "weight_block_scale",
                torch.zeros(scale_rows, scale_cols, dtype=torch.float8_e4m3fn, device=dev),
            )

        if bias:
            self.register_buffer(
                "bias",
                torch.zeros(out_features, dtype=torch.bfloat16, device=dev),
            )
        else:
            self.register_buffer("bias", None)

        # Trainable Virtual-BF16 LoRA adapters (no GradScaler needed on V100)
        self.lora_A = nn.Parameter(
            torch.empty(rank, in_features, dtype=torch.bfloat16, device=dev)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_features, rank, dtype=torch.bfloat16, device=dev)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @torch.no_grad()
    def load_base_weight(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        """Quantize and store a dense [out_features, in_features] weight or QuantizedTensor."""
        QuantizedTensor, TensorCoreFP8Layout, TensorCoreNVFP4Layout = _try_import_ck_tensors()

        if QuantizedTensor is not None and isinstance(weight, QuantizedTensor):
            if self.quant_mode == "fp8" and weight._layout_cls == "TensorCoreFP8Layout":
                qd, sc = TensorCoreFP8Layout.get_plain_tensors(weight)
                self.weight_qdata = qd.detach().clone()
                self.weight_scale = sc.detach().to(dtype=torch.float32).clone()
            elif self.quant_mode == "nvfp4" and weight._layout_cls == "TensorCoreNVFP4Layout":
                qd, sc, bsc = TensorCoreNVFP4Layout.get_plain_tensors(weight)
                self.weight_qdata = qd.detach().clone()
                self.weight_scale = sc.detach().to(dtype=torch.float32).clone()
                self.weight_block_scale = bsc.detach().clone()
            else:
                weight = weight.dequantize()
                self.load_base_weight(weight, bias=bias)
                return
        else:
            if weight.shape != (self.out_features, self.in_features):
                raise ValueError(
                    f"Expected weight shape {(self.out_features, self.in_features)}, got {tuple(weight.shape)}"
                )
            w = weight.detach()
            if self.quant_mode == "fp8":
                amax = torch.amax(w.abs()).float()
                scale = (amax / _FP8_E4M3_MAX).clamp(min=1e-12)
                if _is_volta_active(w):
                    qdata = torch.ops.volta_native.quantize_per_tensor_fp8(
                        w, scale, torch.float8_e4m3fn
                    )
                else:
                    qdata = (w.float() / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
                        torch.float8_e4m3fn
                    )
                self.weight_qdata = qdata
                self.weight_scale = scale.to(device=w.device, dtype=torch.float32)
            else:
                amax = torch.amax(w.abs()).float()
                scale = (amax / (_FP8_E4M3_MAX * _NVFP4_E2M1_MAX)).clamp(min=1e-12)
                pad_16x = (self.out_features % 16 != 0) or (self.in_features % 16 != 0)
                if _is_volta_active(w):
                    qd, bsc = torch.ops.volta_native.quantize_nvfp4(
                        w, scale, 0.0, pad_16x, True
                    )
                else:
                    try:
                        from comfy_kitchen.backends import eager as ck_eager
                    except ImportError as exc:
                        raise ImportError(
                            "Eager (non-sm_70 / CPU) NVFP4 quantization requires 'comfy-kitchen'. "
                            "Install it with: pip install 'volta-native[comfy]'"
                        ) from exc

                    qd, bsc = ck_eager.quantize_nvfp4(w, scale, 0.0, pad_16x, True)
                self.weight_qdata = qd
                self.weight_scale = scale.to(device=w.device, dtype=torch.float32)
                self.weight_block_scale = bsc

        if bias is not None:
            self.bias = bias.detach().to(device=self.weight_qdata.device, dtype=torch.bfloat16).clone()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        quant_mode: str = "fp8",
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> "VoltaLoRALinear":
        mod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            rank=rank,
            alpha=alpha,
            quant_mode=quant_mode,
            bias=(linear.bias is not None),
            dropout=dropout,
            device=linear.weight.device,
        )
        mod.load_base_weight(linear.weight, bias=linear.bias)
        return mod

    @classmethod
    def from_quantized_tensor(
        cls,
        qweight,
        bias: Optional[torch.Tensor] = None,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> "VoltaLoRALinear":
        out_features, in_features = qweight.shape
        mod = cls(
            in_features=in_features,
            out_features=out_features,
            rank=rank,
            alpha=alpha,
            quant_mode=qweight._layout_cls,
            bias=(bias is not None),
            dropout=dropout,
            device=qweight._qdata.device,
        )
        mod.load_base_weight(qweight, bias=bias)
        return mod

    def base_weight_nbytes(self) -> int:
        total = self.weight_qdata.numel() * self.weight_qdata.element_size()
        total += self.weight_scale.numel() * self.weight_scale.element_size()
        if self.weight_block_scale is not None:
            total += self.weight_block_scale.numel() * self.weight_block_scale.element_size()
        return total

    def dense_bf16_nbytes(self) -> int:
        return self.out_features * self.in_features * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)

        if self.quant_mode == "fp8":
            y_base = _FrozenFP8LinearFn.apply(
                x_2d, self.weight_qdata, self.weight_scale, self.bias
            )
        else:
            y_base = _FrozenNVFP4LinearFn.apply(
                x_2d,
                self.weight_qdata,
                self.weight_scale,
                self.weight_block_scale,
                self.bias,
                self.out_features,
                self.in_features,
            )

        lora_hidden = F.linear(self.dropout(x_2d), self.lora_A)
        lora_out = F.linear(lora_hidden, self.lora_B) * self.scaling
        out = y_base + lora_out
        return out.reshape(*orig_shape[:-1], self.out_features)
