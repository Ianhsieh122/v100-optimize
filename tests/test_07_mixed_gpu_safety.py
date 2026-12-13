"""Suite B: Mixed-GPU safety on non-sm_70 GPUs (cuda:2 RTX 3070 sm_86) and interleaved streams (tests/test_07)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import comfy_kitchen as ck
from comfy_kitchen.backends import eager as ck_eager
from comfy_kitchen.registry import registry
import volta_native
from volta_native.telemetry import ZeroFallbackGuard
from conftest import cosine_sim


def test_bf16_non_sm70_passthrough(non_sm70_device):
    """BF16 mm/addmm/bmm/linear on cuda:2 (RTX 3070 sm_86) bypass volta_native cleanly."""
    if non_sm70_device is None:
        pytest.skip("No non-sm_70 GPU detected")

    torch.manual_seed(701)
    assert not volta_native.is_sm70_device(non_sm70_device.index)
    assert torch.cuda.get_device_capability(non_sm70_device) != (7, 0)

    a = torch.randn(128, 128, device=non_sm70_device, dtype=torch.bfloat16)
    b = torch.randn(128, 128, device=non_sm70_device, dtype=torch.bfloat16)
    bias = torch.randn(128, device=non_sm70_device, dtype=torch.bfloat16)
    ba = torch.randn(2, 64, 64, device=non_sm70_device, dtype=torch.bfloat16)
    bb = torch.randn(2, 64, 64, device=non_sm70_device, dtype=torch.bfloat16)

    with ZeroFallbackGuard(expect_zero_volta_ops=True) as stats:
        y_mm = torch.mm(a, b)
        y_addmm = torch.addmm(bias, a, b)
        y_bmm = torch.bmm(ba, bb)
        y_lin = F.linear(a, b.t(), bias)

    assert stats["passthrough_non_sm70_calls"] >= 3
    assert cosine_sim(y_mm, a.float() @ b.float()) >= 0.9999
    assert cosine_sim(y_addmm, bias.float() + a.float() @ b.float()) >= 0.9999
    assert cosine_sim(y_bmm, torch.bmm(ba.float(), bb.float())) >= 0.9999
    assert cosine_sim(y_lin, F.linear(a.float(), b.t().float(), bias.float())) >= 0.9999


def test_fp8_and_nvfp4_non_sm70_passthrough(non_sm70_device):
    """FP8 & NVFP4 ops on cuda:2 never route to volta_sm70 or volta_native kernels."""
    if non_sm70_device is None:
        pytest.skip("No non-sm_70 GPU detected")

    torch.manual_seed(702)
    x = torch.randn(128, 128, device=non_sm70_device, dtype=torch.bfloat16)
    s = torch.tensor(1.0, device=non_sm70_device, dtype=torch.float32)

    for op_name, kwargs in (
        ("quantize_per_tensor_fp8", {"x": x, "scale": s, "output_type": torch.float8_e4m3fn}),
        ("quantize_nvfp4", {"x": x, "per_tensor_scale": s}),
    ):
        assert registry.get_capable_backend(op_name, kwargs) != "volta_sm70"

    with ZeroFallbackGuard(expect_zero_volta_ops=True) as stats:
        x_fp8 = x.to(torch.float8_e4m3fn)
        w_fp8 = x.to(torch.float8_e4m3fn).t()
        # Stock PyTorch _scaled_mm only supports sm_89+; on RTX 3070 (sm_86) passing through raises RuntimeError
        with pytest.raises((RuntimeError, NotImplementedError)):
            _ = torch._scaled_mm(x_fp8, w_fp8, s, s, out_dtype=torch.bfloat16)

        with torch.cuda.device(non_sm70_device):
            try:
                qa, bsa = ck.quantize_nvfp4(x, s)
                dq = ck.dequantize_nvfp4(qa, s, bsa, torch.bfloat16)
                assert dq.device == non_sm70_device
            except RuntimeError:
                # comfy-kitchen's prebuilt CUDA binary requires CUDA 13 driver; falling through proves volta_sm70 bypassed cuda:2
                qa, bsa = ck_eager.quantize_nvfp4(x, s)
                dq = ck_eager.dequantize_nvfp4(qa, s, bsa, torch.bfloat16)
                assert dq.device == non_sm70_device

    assert stats["passthrough_non_sm70_calls"] >= 1


def test_sdpa_non_sm70_passthrough(non_sm70_device):
    """BF16/FP16 SDPA fwd+bwd on cuda:2 bypass volta_native cleanly."""
    if non_sm70_device is None:
        pytest.skip("No non-sm_70 GPU detected")

    torch.manual_seed(703)
    with ZeroFallbackGuard(expect_zero_volta_ops=True) as stats:
        for dt in (torch.bfloat16, torch.float16):
            q = torch.randn(1, 4, 128, 64, device=non_sm70_device, dtype=dt, requires_grad=True)
            k = torch.randn(1, 4, 128, 64, device=non_sm70_device, dtype=dt, requires_grad=True)
            v = torch.randn(1, 4, 128, 64, device=non_sm70_device, dtype=dt, requires_grad=True)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out.sum().backward()
            ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
            assert cosine_sim(out, ref) >= 0.999
            assert torch.isfinite(q.grad).all()

    assert stats["passthrough_non_sm70_calls"] >= 2


def test_interleaved_v100_and_rtx3070_streams(v100_device, non_sm70_device):
    """Interleave cuda:0 (V100 sm_70) and cuda:2 (RTX 3070 sm_86) streams; verify zero counter leakage."""
    if non_sm70_device is None:
        pytest.skip("No non-sm_70 GPU detected")

    torch.manual_seed(704)
    s0 = torch.cuda.Stream(device=v100_device)
    s2 = torch.cuda.Stream(device=non_sm70_device)

    # Pre-allocate tensors on both devices
    a0 = torch.randn(128, 128, device=v100_device, dtype=torch.bfloat16)
    b0 = torch.randn(128, 128, device=v100_device, dtype=torch.bfloat16)
    q0 = torch.randn(1, 4, 128, 64, device=v100_device, dtype=torch.bfloat16)
    k0 = torch.randn(1, 4, 128, 64, device=v100_device, dtype=torch.bfloat16)
    v0 = torch.randn(1, 4, 128, 64, device=v100_device, dtype=torch.bfloat16)
    a8_0 = a0.to(torch.float8_e4m3fn)
    b8_0 = b0.t().to(torch.float8_e4m3fn)
    sc_0 = torch.tensor(1.0, device=v100_device, dtype=torch.float32)

    a2 = a0.to(non_sm70_device)
    b2 = b0.to(non_sm70_device)
    q2 = q0.to(non_sm70_device)
    k2 = k0.to(non_sm70_device)
    v2 = v0.to(non_sm70_device)
    a8_2 = a2.to(torch.float8_e4m3fn)
    b8_2 = b2.t().to(torch.float8_e4m3fn)
    sc_2 = torch.tensor(1.0, device=non_sm70_device, dtype=torch.float32)

    n_iters = 6
    out0_mm, out0_sdpa, out0_fp8 = [], [], []
    out2_mm, out2_sdpa = [], []

    with ZeroFallbackGuard(expect_bf16_ops=True, expect_fp8_ops=True, expect_sdpa_ops=True) as stats:
        for _ in range(n_iters):
            with torch.cuda.stream(s0):
                out0_mm.append(torch.mm(a0, b0))
                out0_fp8.append(torch._scaled_mm(a8_0, b8_0, sc_0, sc_0, out_dtype=torch.bfloat16))
                out0_sdpa.append(F.scaled_dot_product_attention(q0, k0, v0, is_causal=False))
            with torch.cuda.stream(s2):
                out2_mm.append(torch.mm(a2, b2))
                out2_sdpa.append(F.scaled_dot_product_attention(q2, k2, v2, is_causal=False))

        torch.cuda.synchronize(v100_device)
        torch.cuda.synchronize(non_sm70_device)

    # Exact telemetry: only cuda:0 calls counted in compute counters; cuda:2 calls in passthrough
    assert stats["bf16_mm_calls"] == n_iters
    assert stats["fp8_scaled_mm_calls"] == n_iters
    assert stats["sdpa_calls"] == n_iters
    assert stats["passthrough_non_sm70_calls"] == 2 * n_iters

    ref_mm = a0.float() @ b0.float()
    ref_sdpa = F.scaled_dot_product_attention(q0.float(), k0.float(), v0.float(), is_causal=False)
    for idx in range(n_iters):
        assert cosine_sim(out0_mm[idx], ref_mm) >= 0.9999
        assert cosine_sim(out2_mm[idx], ref_mm.to(non_sm70_device)) >= 0.9999
        assert cosine_sim(out0_sdpa[idx], ref_sdpa) >= 0.999
        assert cosine_sim(out2_sdpa[idx], ref_sdpa.to(non_sm70_device)) >= 0.999
        assert torch.isfinite(out0_fp8[idx]).all()

    assert torch.cuda.get_device_capability(v100_device) == (7, 0)
    assert torch.cuda.get_device_capability(non_sm70_device) == (8, 6)
