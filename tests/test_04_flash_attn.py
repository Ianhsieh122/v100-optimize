import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import volta_native
from volta_native.telemetry import ZeroFallbackGuard
from conftest import cosine_sim


def _fp32_sdpa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    qf = q.float()
    kf = k.float()
    vf = v.float()
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(
            qf, kf, vf, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 96, 128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("seqlen", [127, 512, 2048])
def test_sdpa_forward_parity_dtypes_dims_seqlens(v100_device, dtype, head_dim, is_causal, seqlen):
    torch.manual_seed(101)
    B, H = 2, 4
    q = torch.randn(B, H, seqlen, head_dim, device=v100_device, dtype=dtype)
    k = torch.randn(B, H, seqlen, head_dim, device=v100_device, dtype=dtype)
    v = torch.randn(B, H, seqlen, head_dim, device=v100_device, dtype=dtype)

    ref = _fp32_sdpa_ref(q, k, v, is_causal=is_causal)
    with ZeroFallbackGuard(expect_sdpa_ops=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

    assert out.dtype == dtype
    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    cos = cosine_sim(out, ref)
    min_cos = 0.999 if dtype == torch.bfloat16 else 0.9995
    assert cos >= min_cos, f"dtype={dtype} D={head_dim} causal={is_causal} S={seqlen} cos={cos}"
    max_abs = (out.float() - ref).abs().max().item()
    tol = 3e-2 if dtype == torch.bfloat16 else 1e-2
    assert max_abs <= tol, f"max_abs={max_abs} > {tol}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seqlen", [4096, 8192])
@pytest.mark.parametrize("is_causal", [False, True])
def test_sdpa_forward_long_seqlen(v100_device, dtype, seqlen, is_causal):
    torch.manual_seed(202)
    B, H, D = 1, 2, 128
    q = torch.randn(B, H, seqlen, D, device=v100_device, dtype=dtype)
    k = torch.randn(B, H, seqlen, D, device=v100_device, dtype=dtype)
    v = torch.randn(B, H, seqlen, D, device=v100_device, dtype=dtype)

    ref = _fp32_sdpa_ref(q, k, v, is_causal=is_causal)
    with ZeroFallbackGuard(expect_sdpa_ops=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

    assert torch.isfinite(out).all()
    cos = cosine_sim(out, ref)
    assert cos >= (0.999 if dtype == torch.bfloat16 else 0.9995), f"S={seqlen} cos={cos}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_causal", [False, True])
def test_sdpa_cross_attn_strides_and_custom_scale(v100_device, dtype, is_causal):
    torch.manual_seed(303)
    for sq, skv in [(127, 193), (257, 129)]:
        B, H, D = 2, 4, 64
        # [B, S, H, D].transpose(1, 2) non-contiguous strides
        q = torch.randn(B, sq, H, D, device=v100_device, dtype=dtype).transpose(1, 2)
        k = torch.randn(B, skv, H, D, device=v100_device, dtype=dtype).transpose(1, 2)
        v = torch.randn(B, skv, H, D, device=v100_device, dtype=dtype).transpose(1, 2)
        scale = 0.08

        ref = _fp32_sdpa_ref(q, k, v, is_causal=is_causal, scale=scale)
        with ZeroFallbackGuard(expect_sdpa_ops=True):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale)

        assert torch.isfinite(out).all()
        assert cosine_sim(out, ref) >= (0.999 if dtype == torch.bfloat16 else 0.9995)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("heads", [(32, 8), (8, 1)])
def test_sdpa_gqa_and_mqa(v100_device, dtype, is_causal, heads):
    torch.manual_seed(404)
    h_q, h_kv = heads
    B, S, D = 1, 257, 128
    q = torch.randn(B, h_q, S, D, device=v100_device, dtype=dtype)
    k = torch.randn(B, h_kv, S, D, device=v100_device, dtype=dtype)
    v = torch.randn(B, h_kv, S, D, device=v100_device, dtype=dtype)

    ref = _fp32_sdpa_ref(q, k, v, is_causal=is_causal, enable_gqa=True)
    with ZeroFallbackGuard(expect_sdpa_ops=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)

    assert torch.isfinite(out).all()
    assert cosine_sim(out, ref) >= (0.999 if dtype == torch.bfloat16 else 0.9995)


def test_sdpa_bf16_extreme_outlier_no_overflow(v100_device):
    """Verify max|Q|=500.0, max|K|=500.0 overflows naive FP16 Q@K^T (>65504), while volta-native BF16 is exact."""
    torch.manual_seed(505)
    B, H, S, D = 1, 4, 256, 128
    q = torch.randn(B, H, S, D, device=v100_device, dtype=torch.bfloat16)
    k = torch.randn(B, H, S, D, device=v100_device, dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, device=v100_device, dtype=torch.bfloat16)
    # Inject outlier rows with max|Q|=500.0 and max|K|=500.0
    q[:, :, 0, :] = 500.0
    q[:, :, 64, :] = -500.0
    k[:, :, 0, :] = 500.0
    k[:, :, 65, :] = -500.0

    # Confirm naive FP16 Q @ K^T overflows 65504 -> Inf/NaN
    fp16_qk = torch.matmul(q.half(), k.half().transpose(-1, -2))
    assert torch.isinf(fp16_qk).any() or torch.isnan(fp16_qk).any(), "Expected FP16 Q@K^T to overflow on 500.0"

    ref = _fp32_sdpa_ref(q, k, v, is_causal=False)
    with ZeroFallbackGuard(expect_sdpa_ops=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)

    assert not torch.isnan(out).any() and not torch.isinf(out).any()
    cos = cosine_sim(out, ref)
    assert cos >= 0.999, f"Outlier BF16 cos={cos}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 96, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_sdpa_backward_gradcheck(v100_device, dtype, head_dim, is_causal):
    torch.manual_seed(606)
    B, H, S = 2, 4, 127
    q = torch.randn(B, H, S, head_dim, device=v100_device, dtype=dtype, requires_grad=True)
    k = torch.randn(B, H, S, head_dim, device=v100_device, dtype=dtype, requires_grad=True)
    v = torch.randn(B, H, S, head_dim, device=v100_device, dtype=dtype, requires_grad=True)
    grad_out = torch.randn_like(q)

    q_ref = q.detach().float().requires_grad_(True)
    k_ref = k.detach().float().requires_grad_(True)
    v_ref = v.detach().float().requires_grad_(True)

    with ZeroFallbackGuard(expect_sdpa_ops=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        out.backward(grad_out)

    out_ref = _fp32_sdpa_ref(q_ref, k_ref, v_ref, is_causal=is_causal)
    out_ref.backward(grad_out.float())

    min_cos = 0.995 if dtype == torch.bfloat16 else 0.998
    for name, g, g_ref in [("dQ", q.grad, q_ref.grad), ("dK", k.grad, k_ref.grad), ("dV", v.grad, v_ref.grad)]:
        assert g is not None
        assert torch.isfinite(g).all(), f"{name} has NaN/Inf"
        cos = cosine_sim(g, g_ref)
        assert cos >= min_cos, f"{dtype} D={head_dim} causal={is_causal} {name} cos={cos}"


def test_sdpa_backward_gqa_and_small_bf16_grad(v100_device):
    torch.manual_seed(707)
    B, H_q, H_kv, S, D = 1, 8, 2, 133, 128
    q = torch.randn(B, H_q, S, D, device=v100_device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H_kv, S, D, device=v100_device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H_kv, S, D, device=v100_device, dtype=torch.bfloat16, requires_grad=True)
    # Small 1e-12 upstream gradient where unscaled FP16 dS would underflow
    grad_out = torch.randn_like(q) * 1e-12

    q_ref = q.detach().float().requires_grad_(True)
    k_ref = k.detach().float().requires_grad_(True)
    v_ref = v.detach().float().requires_grad_(True)

    with ZeroFallbackGuard(expect_sdpa_ops=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        out.backward(grad_out)

    out_ref = _fp32_sdpa_ref(q_ref, k_ref, v_ref, is_causal=True, enable_gqa=True)
    out_ref.backward(grad_out.float())

    for name, g, g_ref in [("dQ", q.grad, q_ref.grad), ("dK", k.grad, k_ref.grad), ("dV", v.grad, v_ref.grad)]:
        assert g is not None and torch.isfinite(g).all()
        assert g.abs().max().item() > 0.0, f"{name} underflowed to zero!"
        cos = cosine_sim(g, g_ref)
        assert cos >= 0.995, f"GQA small grad {name} cos={cos}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sdpa_peak_vram_reduction(v100_device, dtype):
    """Verify >= 30% lower peak VRAM vs PyTorch math fallback at S=4096."""
    torch.manual_seed(808)
    B, H, S, D = 1, 16, 4096, 128
    q = torch.randn(B, H, S, D, device=v100_device, dtype=dtype)
    k = torch.randn(B, H, S, D, device=v100_device, dtype=dtype)
    v = torch.randn(B, H, S, D, device=v100_device, dtype=dtype)

    torch.cuda.synchronize(v100_device)
    torch.cuda.reset_peak_memory_stats(v100_device)
    with ZeroFallbackGuard(expect_sdpa_ops=True):
        out_v = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    torch.cuda.synchronize(v100_device)
    volta_peak = torch.cuda.max_memory_allocated(v100_device)
    del out_v

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(v100_device)
    volta_native.disable()
    try:
        with sdpa_kernel(SDPBackend.MATH):
            out_m = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        torch.cuda.synchronize(v100_device)
        math_peak = torch.cuda.max_memory_allocated(v100_device)
        del out_m
    finally:
        volta_native.enable()

    ratio = volta_peak / math_peak
    print(f"\n[{dtype}] volta_peak={volta_peak/1e6:.1f} MB, math_peak={math_peak/1e6:.1f} MB, ratio={ratio:.3f}")
    assert volta_peak <= 0.70 * math_peak, f"Expected >=30% VRAM reduction, got ratio={ratio:.3f}"


def test_sdpa_fallback_strict_and_disable(v100_device):
    torch.manual_seed(909)
    q = torch.randn(1, 2, 64, 64, device=v100_device, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    mask = torch.zeros(1, 1, 64, 64, device=v100_device, dtype=torch.bfloat16)

    # Fallback on attn_mask / dropout_p > 0 when strict=False
    volta_native.reset_stats()
    _ = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    _ = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)
    stats = volta_native.get_stats()
    assert stats["fallback_calls"] == 2
    assert stats["sdpa_calls"] == 0

    # Strict mode raises on fallback
    volta_native.strict_mode(True)
    try:
        with pytest.raises(RuntimeError, match="VOLTA_NATIVE_STRICT"):
            _ = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    finally:
        volta_native.strict_mode(False)

    # Disable bypasses cleanly
    volta_native.reset_stats()
    volta_native.disable()
    try:
        _ = F.scaled_dot_product_attention(q, k, v)
        assert volta_native.get_stats()["sdpa_calls"] == 0
    finally:
        volta_native.enable()


def test_sdpa_mixed_gpu_passthrough_safety(non_sm70_device):
    if non_sm70_device is None:
        pytest.skip("No non-sm_70 GPU detected")
    torch.manual_seed(1010)
    volta_native.reset_stats()
    for dt in (torch.bfloat16, torch.float16):
        q = torch.randn(1, 4, 128, 64, device=non_sm70_device, dtype=dt, requires_grad=True)
        k = torch.randn(1, 4, 128, 64, device=non_sm70_device, dtype=dt, requires_grad=True)
        v = torch.randn(1, 4, 128, 64, device=non_sm70_device, dtype=dt, requires_grad=True)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out.sum().backward()
        ref = _fp32_sdpa_ref(q, k, v, is_causal=True)
        assert cosine_sim(out, ref) >= 0.999

    stats = volta_native.get_stats()
    assert stats["sdpa_calls"] == 0
    assert stats["fallback_calls"] == 0
    assert stats["passthrough_non_sm70_calls"] >= 2


def test_sdpa_zero_edit_pth_subprocess(v100_device):
    script = f"""
import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

dev = torch.device("cuda:{v100_device.index}")
for dt in (torch.bfloat16, torch.float16):
    q = torch.randn(1, 4, 256, 128, device=dev, dtype=dt, requires_grad=True)
    k = torch.randn(1, 4, 256, 128, device=dev, dtype=dt, requires_grad=True)
    v = torch.randn(1, 4, 256, 128, device=dev, dtype=dt, requires_grad=True)
    _ = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y.sum().backward()
        torch.cuda.synchronize()
    names = [e.key for e in prof.key_averages() if e.device_time_total > 0]
    assert any("volta_flash_attn_fwd_kernel" in n for n in names), f"Missing fwd kernel in {{names}}"
    assert any("volta_flash_attn_bwd_dq_kernel" in n for n in names), f"Missing bwd_dq kernel in {{names}}"
    assert any("volta_flash_attn_bwd_dkv_kernel" in n for n in names), f"Missing bwd_dkv kernel in {{names}}"
    assert not any("sgemm" in n.lower() for n in names), f"Unexpected SGEMM fallback in {{names}}"
print("ZERO_EDIT_SDPA_OK")
"""
    env = os.environ.copy()
    env["VOLTA_NATIVE_STRICT"] = "1"
    out = subprocess.check_output([sys.executable, "-c", script], env=env, text=True)
    assert "ZERO_EDIT_SDPA_OK" in out


@pytest.mark.parametrize("head_dim", [64, 96, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_bwd_bf16_deterministic(v100_device, head_dim, is_causal):
    """C1 regression: BF16 FlashAttention backward must be bitwise deterministic across repeated runs."""
    torch.manual_seed(1101)
    B, H, S = 2, 4, 256
    q = torch.randn(B, H, S, head_dim, device=v100_device, dtype=torch.bfloat16)
    k = torch.randn(B, H, S, head_dim, device=v100_device, dtype=torch.bfloat16)
    v = torch.randn(B, H, S, head_dim, device=v100_device, dtype=torch.bfloat16)
    grad_out = torch.randn(B, H, S, head_dim, device=v100_device, dtype=torch.bfloat16)
    out, lse = torch.ops.volta_native.flash_attn_fwd(q, k, v, is_causal, None)

    dq0, dk0, dv0 = torch.ops.volta_native.flash_attn_bwd(
        grad_out, q, k, v, out, lse, is_causal, None
    )
    assert torch.isfinite(dq0).all() and torch.isfinite(dk0).all() and torch.isfinite(dv0).all()
    for _ in range(19):
        dq, dk, dv = torch.ops.volta_native.flash_attn_bwd(
            grad_out, q, k, v, out, lse, is_causal, None
        )
        assert torch.equal(dq, dq0), f"Non-deterministic dQ (D={head_dim}, causal={is_causal})"
        assert torch.equal(dk, dk0), f"Non-deterministic dK (D={head_dim}, causal={is_causal})"
        assert torch.equal(dv, dv0), f"Non-deterministic dV (D={head_dim}, causal={is_causal})"


def test_misaligned_head_and_batch_stride(v100_device):
    """C4 regression: 4D views with stride(0)%8!=0 or stride(1)%8!=0 must not fault with misaligned uint4."""
    torch.manual_seed(1102)
    B, H, S, D = 2, 3, 64, 64
    # Construct storage where stride(3)=1, stride(2)=64 (%8==0), but stride(1) and stride(0) are NOT multiples of 8.
    head_stride = S * D + 2  # % 8 == 2 (4 bytes, not 16-byte aligned)
    batch_stride = H * head_stride + 2
    total = B * batch_stride + 16
    buf_q = torch.randn(total, device=v100_device, dtype=torch.bfloat16)
    buf_k = torch.randn(total, device=v100_device, dtype=torch.bfloat16)
    buf_v = torch.randn(total, device=v100_device, dtype=torch.bfloat16)
    stride = (batch_stride, head_stride, D, 1)
    q = buf_q.as_strided((B, H, S, D), stride).requires_grad_(True)
    k = buf_k.as_strided((B, H, S, D), stride).requires_grad_(True)
    v = buf_v.as_strided((B, H, S, D), stride).requires_grad_(True)

    ref = _fp32_sdpa_ref(q.detach(), k.detach(), v.detach(), is_causal=False)
    with ZeroFallbackGuard(expect_sdpa_ops=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out.sum().backward()
    torch.cuda.synchronize(v100_device)
    assert torch.isfinite(out).all()
    assert cosine_sim(out, ref) >= 0.999
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_bwd_rejects_bad_D_and_mismatches(v100_device):
    """G4 regression: flash_attn_bwd must validate D, shapes, dtypes, and lse instead of returning garbage."""
    B, H, S = 1, 2, 64
    q_bad_d = torch.randn(B, H, S, 80, device=v100_device, dtype=torch.bfloat16)
    lse = torch.zeros(B, H, S, device=v100_device, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="head_dim"):
        torch.ops.volta_native.flash_attn_bwd(q_bad_d, q_bad_d, q_bad_d, q_bad_d, q_bad_d, lse, False, None)

    q = torch.randn(B, H, S, 64, device=v100_device, dtype=torch.bfloat16)
    grad_fp16 = torch.randn(B, H, S, 64, device=v100_device, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="dtype mismatch"):
        torch.ops.volta_native.flash_attn_bwd(grad_fp16, q, q, q, q, lse, False, None)

    bad_lse = torch.zeros(B, H, S + 1, device=v100_device, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="lse shape mismatch"):
        torch.ops.volta_native.flash_attn_bwd(q, q, q, q, q, bad_lse, False, None)
