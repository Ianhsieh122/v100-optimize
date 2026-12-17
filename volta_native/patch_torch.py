"""Targeted PyTorch capability hooks for Tesla V100 (sm_70) without global arch spoofing."""

from __future__ import annotations

import functools
import sys
import torch
import torch.nn.functional as F

_PATCHED = False
_ORIG_IS_BF16_SUPPORTED = None
_ORIG_SDPA = None


def _is_sm70(device=None) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        idx = torch.cuda.current_device() if device is None else torch._utils._get_device_index(device, optional=True)
        return torch.cuda.get_device_capability(idx) == (7, 0)
    except Exception:
        return False


class _VoltaFlashAttnFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool, scale):
        out, lse = torch.ops.volta_native.flash_attn_fwd(q, k, v, is_causal, scale)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.is_causal = is_causal
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = torch.ops.volta_native.flash_attn_bwd(
            grad_out, q, k, v, out, lse, ctx.is_causal, ctx.scale
        )
        return dq, dk, dv, None, None


def _volta_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    import volta_native

    if not volta_native.is_enabled():
        return _ORIG_SDPA(
            query, key, value,
            attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
        )

    if not (query.is_cuda and key.is_cuda and value.is_cuda):
        return _ORIG_SDPA(
            query, key, value,
            attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
        )

    dev_q = query.device.index
    if dev_q is None:
        dev_q = torch.cuda.current_device()
    if (
        dev_q != key.device.index
        or dev_q != value.device.index
        or not volta_native.is_sm70_device(dev_q)
    ):
        torch.ops.volta_native.record_sdpa_event(0)
        return _ORIG_SDPA(
            query, key, value,
            attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
        )

    if (
        query.dtype not in (torch.bfloat16, torch.float16)
        or key.dtype != query.dtype
        or value.dtype != query.dtype
    ):
        torch.ops.volta_native.record_sdpa_event(1)
        return _ORIG_SDPA(
            query, key, value,
            attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
        )

    if is_causal and attn_mask is not None:
        return _ORIG_SDPA(
            query, key, value,
            attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
        )

    squeezed_3d = False
    q, k, v = query, key, value
    if q.dim() == 3 and k.dim() == 3 and v.dim() == 3:
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        squeezed_3d = True

    if q.dim() == 4 and k.dim() == 4 and v.dim() == 4:
        b, h_q, s_q, d_q = q.shape
        b_k, h_k, s_k, d_k = k.shape
        b_v, h_v, s_v, d_v = v.shape

        if h_k == h_v and h_q != h_k and not enable_gqa:
            return _ORIG_SDPA(
                query, key, value,
                attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
            )

        supported = (
            attn_mask is None
            and dropout_p == 0.0
            and b == b_k == b_v
            and s_q > 0 and s_k > 0 and s_k == s_v
            and d_q == d_k == d_v and d_q in (64, 96, 128)
            and h_k == h_v and h_k > 0 and (h_q == h_k or (enable_gqa and h_q % h_k == 0))
        )
        if supported:
            needs_grad = torch.is_grad_enabled() and (
                q.requires_grad or k.requires_grad or v.requires_grad
            )
            if needs_grad:
                out = _VoltaFlashAttnFunction.apply(q, k, v, bool(is_causal), scale)
            else:
                out = torch.ops.volta_native.flash_attn_fwd_infer(q, k, v, bool(is_causal), scale)
            return out.squeeze(0) if squeezed_3d else out

    if torch.ops.volta_native.is_strict_mode():
        raise RuntimeError(
            "VOLTA_NATIVE_STRICT: F.scaled_dot_product_attention attempted fallback on sm_70"
        )
    if volta_native.is_logging():
        sys.stderr.write(
            f"[volta_native] sdpa fallback on sm_70 (shape={tuple(q.shape)}, dtype={q.dtype}, "
            f"has_mask={attn_mask is not None}, dropout_p={dropout_p}, enable_gqa={enable_gqa})\n"
        )
    torch.ops.volta_native.record_sdpa_event(2)
    return _ORIG_SDPA(
        query, key, value,
        attn_mask=attn_mask, dropout_p=dropout_p,
        is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
    )


def install_torch_patches() -> None:
    global _PATCHED, _ORIG_IS_BF16_SUPPORTED, _ORIG_SDPA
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

    _ORIG_SDPA = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = functools.wraps(_ORIG_SDPA)(_volta_sdpa)

    _PATCHED = True
