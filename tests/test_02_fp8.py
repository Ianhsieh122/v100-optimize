import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
import comfy_kitchen as ck
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreFP8Layout

import volta_native
from volta_native.telemetry import ZeroFallbackGuard
from conftest import cosine_sim


def _finite_fp8_mask(fp8_dtype: torch.dtype) -> torch.Tensor:
    raw = torch.arange(256, dtype=torch.uint8)
    if fp8_dtype == torch.float8_e4m3fn:
        # 0x7F (127) and 0xFF (255) are NaN in E4M3FN
        return (raw != 0x7F) & (raw != 0xFF)
    else:
        # E5M2: exp==31 (0x7C..0x7F, 0xFC..0xFF) are Inf/NaN
        return (raw & 0x7C) != 0x7C


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_exhaustive_all_256_fp8_bit_patterns(v100_device, fp8_dtype):
    """Exhaustively test all 256 FP8 bit patterns (including all subnormals) vs FP64 oracle."""
    raw = torch.arange(256, dtype=torch.uint8, device=v100_device)
    fp8_all = raw.view(fp8_dtype)
    finite_mask = _finite_fp8_mask(fp8_dtype).to(v100_device)

    # 1. Exhaustive dequantize_per_tensor_fp8 (all 256 patterns, scale=1.0)
    scale_one = torch.tensor(1.0, device=v100_device, dtype=torch.float32)
    dq = ck.dequantize_per_tensor_fp8(fp8_all, scale_one, torch.float32)
    ref_cpu = fp8_all.cpu().float()
    assert torch.equal(torch.isnan(dq.cpu()), torch.isnan(ref_cpu))
    assert torch.equal(torch.isinf(dq.cpu()), torch.isinf(ref_cpu))
    fin_idx = finite_mask.cpu()
    assert torch.equal(dq.cpu()[fin_idx], ref_cpu[fin_idx]), "Dequant bit mismatch on finite FP8!"

    # 2. Exhaustive _scaled_mm through HMMA.884 against identity matrix (exact bit parity!)
    # Zero out non-finite codes (NaN/Inf) for matmul oracle
    raw_fin = torch.where(finite_mask, raw, torch.zeros_like(raw))
    a_row = raw_fin.view(fp8_dtype).unsqueeze(0).expand(16, 256).contiguous()  # [16, 256]
    eye_fp8 = torch.eye(256, device=v100_device, dtype=torch.float16).to(fp8_dtype).t()  # [256, 256] col-major

    with ZeroFallbackGuard(expect_fp8_ops=True):
        out = torch._scaled_mm(a_row, eye_fp8, scale_one, scale_one, out_dtype=torch.float32)

    oracle = raw_fin.cpu().view(fp8_dtype).double()
    max_err = (out[0].cpu().double() - oracle).abs().max().item()
    assert max_err == 0.0, f"Exact bit-parity failed for {fp8_dtype}: max_abs_err={max_err}"


def test_mixed_e4m3_e5m2_scaled_mm(v100_device):
    """Verify mixed E4M3FN x E5M2 and E5M2 x E4M3FN scale folding (2^8 = 256.0f)."""
    torch.manual_seed(11)
    M, N, K = 128, 128, 128
    a_f = torch.randn(M, K, device=v100_device, dtype=torch.float32)
    b_f = torch.randn(N, K, device=v100_device, dtype=torch.float32)
    sa = torch.tensor(0.25, device=v100_device, dtype=torch.float32)
    sb = torch.tensor(0.5, device=v100_device, dtype=torch.float32)

    for dt_a, dt_b in [(torch.float8_e4m3fn, torch.float8_e5m2), (torch.float8_e5m2, torch.float8_e4m3fn)]:
        qa = (a_f / sa).clamp(-200, 200).to(dt_a)
        qb = (b_f / sb).clamp(-200, 200).to(dt_b).t()
        ref = (qa.float() * sa) @ (qb.float() * sb)
        with ZeroFallbackGuard(expect_fp8_ops=True):
            out = torch._scaled_mm(qa, qb, sa, sb, out_dtype=torch.float32)
        assert cosine_sim(out, ref) >= 0.9999


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 4096, 4096),
        (16, 3072, 3072),
        (1024, 3072, 12288),
        (4096, 3072, 3072),
        (4097, 3073, 3071),
    ],
)
def test_fp8_per_tensor_and_rowwise_shapes(v100_device, fp8_dtype, out_dtype, shape):
    """Test per-tensor, row/col-wise, optional bias, and all output dtypes across aligned & unaligned shapes."""
    M, N, K = shape
    torch.manual_seed(42)
    a_f = torch.randn(M, K, device=v100_device, dtype=torch.float16)
    b_f = torch.randn(N, K, device=v100_device, dtype=torch.float16)
    qa = a_f.to(fp8_dtype)
    qb = b_f.to(fp8_dtype).t()

    # Per-tensor via _scaled_mm (with bias on unaligned and small shapes)
    sa_pt = torch.tensor(0.37, device=v100_device, dtype=torch.float32)
    sb_pt = torch.tensor(0.61, device=v100_device, dtype=torch.float32)
    bias = torch.randn(N, device=v100_device, dtype=out_dtype) if M <= 1024 else None

    ref_pt = (qa.float() * sa_pt) @ (qb.float() * sb_pt)
    if bias is not None:
        ref_pt = ref_pt + bias.float()

    with ZeroFallbackGuard(expect_fp8_ops=True):
        out_pt = torch._scaled_mm(qa, qb, sa_pt, sb_pt, bias=bias, out_dtype=out_dtype)

    assert out_pt.shape == (M, N)
    assert out_pt.dtype == out_dtype
    assert cosine_sim(out_pt, ref_pt) >= 0.999

    # Row-wise / Col-wise via _scaled_mm (only for shapes where N, K % 16 == 0 or direct op)
    sa_rw = (torch.rand(M, 1, device=v100_device, dtype=torch.float32) + 0.5) * 0.5
    sb_rw = (torch.rand(1, N, device=v100_device, dtype=torch.float32) + 0.5) * 0.5
    ref_rw = (qa.float() * sa_rw) @ (qb.float() * sb_rw)
    if bias is not None:
        ref_rw = ref_rw + bias.float()

    with ZeroFallbackGuard(expect_fp8_ops=True):
        out_rw = torch._scaled_mm(qa, qb, sa_rw, sb_rw, bias=bias, out_dtype=out_dtype)

    assert cosine_sim(out_rw, ref_rw) >= 0.999


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_fp8_block_scaled_1x128_and_128x128(v100_device, fp8_dtype):
    """Test 1x128 x 128x128 and 1x128 x 1x128 block scaling via F.scaled_mm (aten::_scaled_mm_v2)."""
    torch.manual_seed(77)
    for M, N, K in [(256, 256, 256), (300, 384, 320)]:
        qa = torch.randn(M, K, device=v100_device, dtype=torch.float16).to(fp8_dtype)
        qb = torch.randn(N, K, device=v100_device, dtype=torch.float16).to(fp8_dtype).t()
        kb = (K + 127) // 128
        nb = (N + 127) // 128

        sa = (torch.rand(M, kb, device=v100_device, dtype=torch.float32) + 0.25)
        sb_128 = (torch.rand(kb, nb, device=v100_device, dtype=torch.float32) + 0.25)
        bias = torch.randn(N, device=v100_device, dtype=torch.bfloat16)

        # Reference 1x128 x 128x128
        a_blocks = qa.float().reshape(M, kb, -1) if K % 128 == 0 else F.pad(qa.float(), (0, kb * 128 - K)).reshape(M, kb, 128)
        a_deq = (a_blocks * sa.unsqueeze(-1)).reshape(M, kb * 128)[:, :K]

        b_full = qb.t().float()  # [N, K]
        b_pad = F.pad(b_full, (0, kb * 128 - K, 0, nb * 128 - N))
        b_blocks = b_pad.reshape(nb, 128, kb, 128)
        b_deq = (b_blocks * sb_128.t().unsqueeze(1).unsqueeze(-1)).reshape(nb * 128, kb * 128)[:N, :K]
        ref = a_deq @ b_deq.t() + bias.float()

        with ZeroFallbackGuard(expect_fp8_ops=True):
            out = F.scaled_mm(
                qa, qb,
                scale_a=sa, scale_recipe_a=F.ScalingType.BlockWise1x128,
                scale_b=sb_128, scale_recipe_b=F.ScalingType.BlockWise128x128,
                bias=bias, output_dtype=torch.bfloat16,
            )
        assert out.dtype == torch.bfloat16
        assert cosine_sim(out, ref) >= 0.999


def test_fp8_layouts_nn_tn_tt(v100_device):
    """Verify general kernel handles NN, TN, TT layouts via volta_native.fp8_gemm."""
    torch.manual_seed(99)
    M, N, K = 131, 195, 145
    sa = torch.tensor(0.5, device=v100_device, dtype=torch.float32)
    sb = torch.tensor(0.25, device=v100_device, dtype=torch.float32)

    for layout in ["NN", "NT", "TN", "TT"]:
        a = torch.randn(M, K, device=v100_device, dtype=torch.float16).to(torch.float8_e4m3fn)
        if layout[0] == "T":
            a = a.t().contiguous().t()
        b = torch.randn(K, N, device=v100_device, dtype=torch.float16).to(torch.float8_e4m3fn)
        if layout[1] == "T":
            b = b.t().contiguous().t()
        ref = (a.float() * sa) @ (b.float() * sb)
        with ZeroFallbackGuard(expect_fp8_ops=True):
            out = torch.ops.volta_native.fp8_gemm(a, b, sa, sb, 0, None, torch.bfloat16)
        assert cosine_sim(out, ref) >= 0.999, f"Layout {layout} failed"


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("numel", [1, 13, 127, 4096, 4097 * 37])
def test_fp8_quant_dequant_bit_parity(v100_device, in_dtype, fp8_dtype, numel):
    """Verify fp8_quant.cu matches comfy-kitchen CUDA per_tensor_quantize.cu bit-for-bit."""
    torch.manual_seed(5)
    x = (torch.randn(numel, device=v100_device, dtype=torch.float32) * 100.0).to(in_dtype)
    scale = torch.tensor(0.75, device=v100_device, dtype=torch.float32)
    fp8_max = 448.0 if fp8_dtype == torch.float8_e4m3fn else 57344.0

    q_volta = ck.quantize_per_tensor_fp8(x, scale, fp8_dtype)
    # Match comfy-kitchen CUDA backend formula: float32(x) / float32(scale) clamped to [-fp8_max, fp8_max]
    q_ref = torch.clamp(x.float() / scale, -fp8_max, fp8_max).to(fp8_dtype)

    diff_bytes = (q_volta.view(torch.uint8) != q_ref.view(torch.uint8)).sum().item()
    assert diff_bytes == 0, f"Quant mismatch ({in_dtype}->{fp8_dtype}, n={numel}): {diff_bytes} bytes"

    dq_volta = ck.dequantize_per_tensor_fp8(q_volta, scale, in_dtype)
    dq_ref = (q_volta.float() * scale).to(in_dtype)
    assert torch.equal(dq_volta, dq_ref)


def test_comfy_kitchen_tensorcore_fp8_layout_e2e(v100_device):
    """Verify comfy-kitchen TensorCoreFP8Layout routes to volta_sm70 + volta_native _scaled_mm_v2."""
    backends = ck.list_backends()
    assert backends["volta_sm70"]["available"] is True

    torch.manual_seed(123)
    x = torch.randn(256, 512, device=v100_device, dtype=torch.bfloat16)
    w = torch.randn(512, 512, device=v100_device, dtype=torch.bfloat16)
    bias = torch.randn(512, device=v100_device, dtype=torch.bfloat16)

    assert registry.get_capable_backend(
        "quantize_per_tensor_fp8",
        {"x": x, "scale": torch.tensor(1.0, device=v100_device), "output_type": torch.float8_e4m3fn},
    ) == "volta_sm70"

    volta_native.reset_stats()
    qx = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
    qw = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")
    out = F.linear(qx, qw, bias)
    stats = volta_native.get_stats()

    assert stats["fp8_quant_calls"] >= 2
    assert stats["fp8_scaled_mm_calls"] >= 1
    assert stats["fallback_calls"] == 0

    ref = F.linear(x.float(), w.float(), bias.float())
    assert cosine_sim(out, ref) >= 0.999


def test_mixed_gpu_fp8_passthrough(v100_device, non_sm70_device):
    """Verify cuda:2 (RTX 3070 sm_86) never enters volta_sm70 or volta_native FP8 kernels."""
    if non_sm70_device is None:
        pytest.skip("No non-sm_70 GPU detected")

    x = torch.randn(64, 64, device=non_sm70_device, dtype=torch.bfloat16)
    s = torch.tensor(1.0, device=non_sm70_device, dtype=torch.float32)

    selected = registry.get_capable_backend(
        "quantize_per_tensor_fp8",
        {"x": x, "scale": s, "output_type": torch.float8_e4m3fn},
    )
    assert selected != "volta_sm70", "Non-sm_70 device routed to volta_sm70!"

    volta_native.reset_stats()
    a = torch.randn(64, 64, device=non_sm70_device, dtype=torch.float16).to(torch.float8_e4m3fn)
    b = torch.randn(64, 64, device=non_sm70_device, dtype=torch.float16).to(torch.float8_e4m3fn).t()
    # Stock PyTorch _scaled_mm rejects sm_86; catching it confirms clean passthrough without interception
    with pytest.raises(RuntimeError, match="compute capability"):
        _ = torch._scaled_mm(a, b, s, s, out_dtype=torch.bfloat16)
    stats = volta_native.get_stats()
    assert stats["fp8_scaled_mm_calls"] == 0
    assert stats["passthrough_non_sm70_calls"] >= 1


def test_zero_edit_fp8_subprocess(v100_device):
    """Fresh subprocess without importing volta_native runs _scaled_mm, F.scaled_mm, and comfy_kitchen FP8."""
    script = f"""
import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
import comfy_kitchen as ck
from comfy_kitchen.tensor import QuantizedTensor

dev = torch.device("cuda:{v100_device.index}")
x = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
w = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
qx = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
qw = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")

# Warmup
_ = F.linear(qx, qw)
torch.cuda.synchronize()

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    _ = F.linear(qx, qw)
    torch.cuda.synchronize()

names = [e.key for e in prof.key_averages() if e.device_time_total > 0]
assert any("fp8_" in n for n in names), f"Missing volta_native FP8 kernel in {{names}}"
print("ZERO_EDIT_FP8_OK")
"""
    env = os.environ.copy()
    env["VOLTA_NATIVE_STRICT"] = "1"
    out = subprocess.check_output([sys.executable, "-c", script], env=env, text=True)
    assert "ZERO_EDIT_FP8_OK" in out
