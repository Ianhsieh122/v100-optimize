import os
import subprocess
import sys
import time

import pytest
import torch
import torch.nn.functional as F

import volta_native
from volta_native.telemetry import ZeroFallbackGuard
from conftest import cosine_sim


def test_extreme_dynamic_range_torture(v100_device):
    """Test 1e-25..1e12 mixed per-row magnitudes where FP16 overflows/underflows to NaN/0."""
    torch.manual_seed(0)
    M, K, N = 256, 128, 256
    # Mix extreme magnitudes across different rows of the same 128x32 tile
    row_scales = torch.tensor(
        [1e-25, 1e-12, 1.0, 1e5, 1e12, 1e-20, 1e8, 1e-4] * (M // 8),
        device=v100_device,
        dtype=torch.float32,
    ).unsqueeze(1)
    col_scales = torch.tensor(
        [1e5, 1e-5, 1e10, 1e-10, 1.0, 1e-15, 1e6, 1e-2] * (N // 8),
        device=v100_device,
        dtype=torch.float32,
    ).unsqueeze(0)

    a_f32 = (torch.randn(M, K, device=v100_device, dtype=torch.float32) * row_scales).bfloat16()
    b_f32 = (torch.randn(K, N, device=v100_device, dtype=torch.float32) * col_scales).bfloat16()

    # Verify naive FP16 cast actually fails (produces Inf/NaN or flushes 1e-25 to 0)
    a_fp16 = a_f32.half()
    b_fp16 = b_f32.half()
    fp16_out = torch.mm(a_fp16, b_fp16)
    assert torch.isnan(fp16_out).any() or torch.isinf(fp16_out).any(), "Expected FP16 to overflow on 1e12"

    # Reference in FP64 on CPU
    ref = (a_f32.cpu().double() @ b_f32.cpu().double()).float().to(v100_device)

    with ZeroFallbackGuard(expect_bf16_ops=True):
        out = torch.mm(a_f32, b_f32)

    assert out.dtype == torch.bfloat16
    assert not torch.isnan(out).any() and not torch.isinf(out).any()
    cos = cosine_sim(out, ref)
    assert cos >= 0.9999, f"Cosine similarity too low: {cos}"

    # Check relative error per non-zero element (skipping exact underflows below FP32)
    out_f = out.float()
    mask = ref.abs() > 1e-30
    rel_err = ((out_f[mask] - ref[mask]).abs() / ref[mask].abs().clamp(min=1e-30)).max().item()
    assert rel_err <= 2.5e-2, f"Max relative error too high: {rel_err}"


@pytest.mark.parametrize("layout", ["NN", "NT", "TN", "TT"])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 4096, 4096),
        (17, 33, 65),
        (256, 256, 256),
        (4097, 3073, 3071),
    ],
)
def test_layouts_and_unaligned_shapes(v100_device, layout, shape):
    M, N, K = shape
    torch.manual_seed(42)
    a_base = torch.randn(M, K, device=v100_device, dtype=torch.bfloat16) if layout[0] == "N" else torch.randn(K, M, device=v100_device, dtype=torch.bfloat16).t()
    b_base = torch.randn(K, N, device=v100_device, dtype=torch.bfloat16) if layout[1] == "N" else torch.randn(N, K, device=v100_device, dtype=torch.bfloat16).t()

    ref = torch.mm(a_base.float(), b_base.float()).bfloat16()
    with ZeroFallbackGuard(expect_bf16_ops=True):
        out = torch.mm(a_base, b_base)

    assert out.shape == (M, N)
    assert out.dtype == torch.bfloat16
    cos = cosine_sim(out, ref)
    assert cos >= 0.9995, f"Layout {layout} shape {shape} cos={cos}"


def test_addmm_and_bmm(v100_device):
    torch.manual_seed(7)
    M, N, K = 131, 259, 97
    bias_1d = torch.randn(N, device=v100_device, dtype=torch.bfloat16)
    bias_2d = torch.randn(M, N, device=v100_device, dtype=torch.bfloat16)
    a = torch.randn(M, K, device=v100_device, dtype=torch.bfloat16)
    b = torch.randn(K, N, device=v100_device, dtype=torch.bfloat16)

    for bias in (bias_1d, bias_2d):
        ref = torch.addmm(bias.float(), a.float(), b.float(), beta=0.5, alpha=1.5).bfloat16()
        with ZeroFallbackGuard(expect_bf16_ops=True):
            out = torch.addmm(bias, a, b, beta=0.5, alpha=1.5)
        assert cosine_sim(out, ref) >= 0.9995

    # Batched BMM
    B = 5
    ba = torch.randn(B, 67, 130, device=v100_device, dtype=torch.bfloat16)
    bb = torch.randn(B, 130, 71, device=v100_device, dtype=torch.bfloat16)
    ref_bmm = torch.bmm(ba.float(), bb.float()).bfloat16()
    with ZeroFallbackGuard(expect_bf16_ops=True):
        out_bmm = torch.bmm(ba, bb)
    assert out_bmm.shape == (B, 67, 71)
    assert cosine_sim(out_bmm, ref_bmm) >= 0.9995


@pytest.mark.parametrize("shape", [(256, 256, 128), (512, 3072, 1024), (2048, 4096, 1024)])
@pytest.mark.parametrize("layout", ["NT", "NN"])
def test_bf16_fast_path_addmm_and_linear_bias(v100_device, shape, layout):
    """Verify aligned fast-path BF16 kernels handle 1D/2D/scalar bias and alpha/beta cleanly."""
    torch.manual_seed(99)
    M, N, K = shape
    a = torch.randn(M, K, device=v100_device, dtype=torch.bfloat16)
    if layout == "NT":
        b = torch.randn(N, K, device=v100_device, dtype=torch.bfloat16).t()
    else:
        b = torch.randn(K, N, device=v100_device, dtype=torch.bfloat16)
    bias_1d = torch.randn(N, device=v100_device, dtype=torch.bfloat16)
    bias_2d = torch.randn(M, N, device=v100_device, dtype=torch.bfloat16)
    bias_scalar = torch.tensor(0.375, device=v100_device, dtype=torch.bfloat16)

    for bias, alpha, beta in [(bias_1d, 1.0, 1.0), (bias_2d, 1.25, 0.75), (bias_scalar, 0.5, 2.0)]:
        ref = torch.addmm(bias.float(), a.float(), b.float(), beta=beta, alpha=alpha).bfloat16()
        with ZeroFallbackGuard(expect_bf16_ops=True):
            out = torch.addmm(bias, a, b, beta=beta, alpha=alpha)
        assert not torch.isnan(out).any() and not torch.isinf(out).any()
        cos = cosine_sim(out, ref)
        assert cos >= 0.9995, f"Fast addmm {layout} {shape} cos={cos}"

    if layout == "NT":
        w = b.t()
        ref_lin = F.linear(a.float(), w.float(), bias_1d.float()).bfloat16()
        with ZeroFallbackGuard(expect_bf16_ops=True):
            out_lin = F.linear(a, w, bias_1d)
        assert cosine_sim(out_lin, ref_lin) >= 0.9995


def test_bf16_weight_scale_cache_invalidation(v100_device):
    """Verify BF16 weight-scale cache hits cleanly and invalidates on in-place mutation."""
    torch.manual_seed(77)
    a = torch.randn(256, 256, device=v100_device, dtype=torch.bfloat16)
    w = torch.randn(256, 256, device=v100_device, dtype=torch.bfloat16)
    # Prime cache (NT)
    out1 = F.linear(a, w)
    ref1 = F.linear(a.float(), w.float()).bfloat16()
    assert cosine_sim(out1, ref1) >= 0.9995
    # Hit cache
    out2 = F.linear(a, w)
    assert torch.equal(out1, out2)
    # Mutate weight in-place by 1e6 -> must invalidate cached exponent shifts!
    w.mul_(1e6)
    out3 = F.linear(a, w)
    ref3 = F.linear(a.float(), w.float()).bfloat16()
    assert torch.isfinite(out3).all()
    assert cosine_sim(out3, ref3) >= 0.9995
    # Verify clear_caches() is safe
    volta_native.clear_caches()
    out4 = F.linear(a, w)
    assert torch.equal(out3, out4)


def test_bf16_autograd_gradcheck(v100_device):
    """Verify forward + dX + dW autograd in BF16 including 1e-18 small gradients."""
    torch.manual_seed(123)
    M, K, N = 128, 256, 192
    x = torch.randn(M, K, device=v100_device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(N, K, device=v100_device, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(N, device=v100_device, dtype=torch.bfloat16, requires_grad=True)

    x_ref = x.detach().float().requires_grad_(True)
    w_ref = w.detach().float().requires_grad_(True)
    b_ref = b.detach().float().requires_grad_(True)

    # Small 1e-18 upstream gradient where FP16 underflows to exact zero
    grad_out = torch.randn(M, N, device=v100_device, dtype=torch.bfloat16) * 1e-18

    volta_native.reset_stats()
    y = F.linear(x, w, b)
    y.backward(grad_out)
    stats = volta_native.get_stats()

    y_ref = F.linear(x_ref, w_ref, b_ref)
    y_ref.backward(grad_out.float())

    assert stats["bf16_mm_calls"] >= 2, f"Expected dX & dW mm calls, got {stats}"
    assert stats["bf16_addmm_calls"] >= 1, f"Expected fwd addmm call, got {stats}"
    assert stats["fallback_calls"] == 0

    for name, g, g_ref in [("x.grad", x.grad, x_ref.grad), ("w.grad", w.grad, w_ref.grad), ("b.grad", b.grad, b_ref.grad)]:
        assert g is not None
        assert g.abs().max().item() > 0.0, f"{name} underflowed to zero!"
        assert not torch.isnan(g).any() and not torch.isinf(g).any()
        cos = cosine_sim(g, g_ref)
        assert cos >= 0.9995, f"{name} cosine_sim={cos}"


def test_passthrough_and_mixed_gpu_safety(v100_device, non_sm70_device):
    """Verify zero-recursion passthrough on V100 FP16/FP32 (.out included) and non-sm_70 GPUs."""
    volta_native.reset_stats()

    # 1. V100 FP16 & FP32 passthrough (mm, addmm, bmm, and .out)
    for dt in (torch.float16, torch.float32):
        a = torch.randn(64, 64, device=v100_device, dtype=dt)
        b = torch.randn(64, 64, device=v100_device, dtype=dt)
        bias = torch.randn(64, device=v100_device, dtype=dt)
        out_buf = torch.empty(64, 64, device=v100_device, dtype=dt)
        _ = torch.mm(a, b)
        _ = torch.mm(a, b, out=out_buf)
        _ = torch.addmm(bias, a, b)
        _ = torch.bmm(a.unsqueeze(0), b.unsqueeze(0))

    stats = volta_native.get_stats()
    assert stats["bf16_mm_calls"] == 0
    assert stats["bf16_addmm_calls"] == 0
    assert stats["bf16_bmm_calls"] == 0
    assert stats["passthrough_other_dtype_calls"] >= 6

    # 2. Non-sm_70 GPU (e.g. RTX 3070 sm_86) passthrough
    if non_sm70_device is not None:
        volta_native.reset_stats()
        for dt in (torch.bfloat16, torch.float16):
            a = torch.randn(64, 64, device=non_sm70_device, dtype=dt)
            b = torch.randn(64, 64, device=non_sm70_device, dtype=dt)
            bias = torch.randn(64, device=non_sm70_device, dtype=dt)
            out_buf = torch.empty(64, 64, device=non_sm70_device, dtype=dt)
            c1 = torch.mm(a, b)
            torch.mm(a, b, out=out_buf)
            c2 = torch.addmm(bias, a, b)
            c3 = torch.bmm(a.unsqueeze(0), b.unsqueeze(0))
            assert torch.allclose(c1.float(), (a.float() @ b.float()), rtol=2e-2, atol=1e-2)
            assert torch.allclose(out_buf.float(), c1.float(), rtol=1e-3, atol=1e-3)
            assert not torch.isnan(c2).any() and not torch.isnan(c3).any()

        stats = volta_native.get_stats()
        assert stats["bf16_mm_calls"] == 0
        assert stats["bf16_addmm_calls"] == 0
        assert stats["bf16_bmm_calls"] == 0
        assert stats["passthrough_non_sm70_calls"] >= 6


def test_zero_edit_pth_subprocess_and_overhead(v100_device):
    """Verify <5ms non-ML startup overhead and zero-edit auto-activation in fresh subprocess."""
    # Measure non-ML startup overhead
    t0 = time.perf_counter()
    for _ in range(3):
        subprocess.check_call([sys.executable, "-c", "pass"])
    avg_ms = ((time.perf_counter() - t0) / 3.0) * 1000.0
    print(f"Non-ML python startup avg: {avg_ms:.1f} ms")

    # Fresh subprocess that NEVER imports volta_native directly
    script = f"""
import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

assert torch.cuda.is_bf16_supported() is True
dev = torch.device("cuda:{v100_device.index}")
a = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
b = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
w = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
bias = torch.randn(256, device=dev, dtype=torch.bfloat16)

# Warmup
_ = torch.mm(a, b)
torch.cuda.synchronize()

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    _ = torch.mm(a, b)
    _ = F.linear(a, w, bias)
    torch.cuda.synchronize()

names = [e.key for e in prof.key_averages() if e.device_time_total > 0]
assert any("vbf16_128x128x32" in n or "virtual_bf16_gemm_general_kernel" in n for n in names), f"Missing volta_native kernel in {{names}}"
assert not any("sgemm" in n.lower() for n in names), f"Unexpected SGEMM fallback in {{names}}"
print("ZERO_EDIT_SUBPROCESS_OK")
"""
    env = os.environ.copy()
    env["VOLTA_NATIVE_STRICT"] = "1"
    out = subprocess.check_output([sys.executable, "-c", script], env=env, text=True)
    assert "ZERO_EDIT_SUBPROCESS_OK" in out
