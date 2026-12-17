import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
import comfy_kitchen as ck
from comfy_kitchen.backends import eager as ck_eager
from comfy_kitchen.float_utils import to_blocked, from_blocked
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreNVFP4Layout

import volta_native
from volta_native.telemetry import ZeroFallbackGuard
from conftest import cosine_sim


E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


@pytest.mark.parametrize("hi_first", [True, False])
def test_exhaustive_16_e2m1_and_e4m3_scales(v100_device, hi_first):
    """Exhaustively test all 16 E2M1 codes x representative E4M3FN scales (including subnormal 2^-9 and max 448.0)."""
    # Test all 16 E2M1 codes packed in 16 elements (1 block) across 16 rows with different E4M3FN scales
    scale_bytes = [
        0x01,  # 2^-9 (smallest subnormal)
        0x02,  # 2^-8
        0x07,  # 7 * 2^-9
        0x08,  # 2^-6 (smallest normal)
        0x38,  # 1.0
        0x40,  # 2.0
        0x48,  # 4.0
        0x7E,  # 448.0 (max finite E4M3FN)
        0x81,  # -2^-9
        0xB8,  # -1.0
        0xFE,  # -448.0
        0x00,  # 0.0
        0x3C,  # 1.5
        0x44,  # 3.0
        0x52,  # 10.0
        0x66,  # 56.0
    ]
    rows = len(scale_bytes)
    cols = 16

    nibbles = torch.arange(16, dtype=torch.uint8, device=v100_device)
    if hi_first:
        packed_row = (nibbles[0::2] << 4) | nibbles[1::2]
    else:
        packed_row = (nibbles[1::2] << 4) | nibbles[0::2]
    qx = packed_row.unsqueeze(0).expand(rows, 8).contiguous()

    unswizzled_u8 = torch.tensor(scale_bytes, dtype=torch.uint8, device=v100_device).unsqueeze(1)
    swizzled_fp8 = to_blocked(unswizzled_u8.view(torch.float8_e4m3fn), flatten=False)
    pts = torch.tensor(1.0, device=v100_device, dtype=torch.float32)

    dq = torch.ops.volta_native.dequantize_nvfp4(qx, pts, swizzled_fp8, torch.float32, hi_first)

    # Exact FP64 oracle
    e2m1_vals = torch.tensor(E2M1_TABLE, dtype=torch.float64)
    sc_f64 = unswizzled_u8.cpu().view(torch.float8_e4m3fn).to(torch.float64)
    oracle = sc_f64 * e2m1_vals.unsqueeze(0)

    assert torch.isfinite(dq).all()
    max_err = (dq.cpu().double() - oracle).abs().max().item()
    assert max_err == 0.0, f"Dequant bit mismatch (hi_first={hi_first}): max_err={max_err}"

    # Also test nvfp4_gemm against identity-like B (all 1.0s with scale 1.0)
    b_val = 0x22  # E2M1(2)=1.0 in both nibbles
    b_qx = torch.full((16, 8), b_val, dtype=torch.uint8, device=v100_device)
    b_sc_u8 = torch.full((16, 1), 0x38, dtype=torch.uint8, device=v100_device)
    b_swz = to_blocked(b_sc_u8.view(torch.float8_e4m3fn), flatten=False)

    out_mm = torch.ops.volta_native.nvfp4_gemm(
        qx, b_qx, pts, pts, swizzled_fp8, b_swz, None, torch.float32, None, hi_first
    )
    expected_sum = oracle.sum(dim=1, keepdim=True).expand(rows, 16)
    max_mm_err = (out_mm.cpu().double() - expected_sum).abs().max().item()
    assert max_mm_err <= 1e-4 * expected_sum.abs().max().item() + 1e-6


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("hi_first", [True, False])
@pytest.mark.parametrize("pad_16x", [False, True])
def test_quant_dequant_swizzle_parity_vs_eager(v100_device, in_dtype, hi_first, pad_16x):
    """Verify quantize_nvfp4 & dequantize_nvfp4 + SWIZZLE_32_4_4 match comfy_kitchen eager."""
    torch.manual_seed(17)
    shapes = [(17, 33), (33, 48)] if pad_16x else [(16, 16), (128, 256), (300, 320)]
    for M, K in shapes:
        x = torch.randn(M, K, device=v100_device, dtype=in_dtype)
        pts = (torch.amax(x.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)

        qx_v, bs_v = torch.ops.volta_native.quantize_nvfp4(x, pts, 0.0, pad_16x, hi_first)
        qx_e, bs_e = ck_eager.quantize_nvfp4(x, pts, 0.0, pad_16x, hi_first)

        assert qx_v.shape == qx_e.shape
        assert bs_v.shape == bs_e.shape

        # Verify exact SWIZZLE_32_4_4 layout round-trip
        rows_pad = ((M + 15) // 16) * 16 if pad_16x else M
        cols_pad = ((K + 15) // 16) * 16 if pad_16x else K
        bs_unswz = from_blocked(bs_v, rows_pad, cols_pad // 16)
        bs_reswz = to_blocked(bs_unswz, flatten=False)
        assert torch.equal(bs_v.view(torch.uint8), bs_reswz.view(torch.uint8))

        dq_v = torch.ops.volta_native.dequantize_nvfp4(qx_v, pts, bs_v, in_dtype, hi_first)
        dq_e = ck_eager.dequantize_nvfp4(qx_e, pts, bs_e, in_dtype, hi_first)
        if in_dtype == torch.float32:
            assert torch.equal(bs_v.view(torch.uint8), bs_e.view(torch.uint8)), f"SWIZZLE_32_4_4 mismatch on {(M, K)}"
            assert torch.equal(qx_v, qx_e), f"Packed E2M1 mismatch on {(M, K)}"
            assert torch.equal(dq_v, dq_e), f"Dequant mismatch on {(M, K)}"
        else:
            max_ulp = (bs_v.view(torch.uint8).int() - bs_e.view(torch.uint8).int()).abs().max().item()
            assert max_ulp <= 1, f"Scale ULP diff {max_ulp} > 1 on {(M, K)}"
            assert cosine_sim(dq_v, dq_e) >= 0.9999


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [
        # Narrow-M (decode, split_k=1 and split_k>1, unaligned N, K%64!=0)
        (1, 4096, 4096),
        (4, 14336, 4096),
        (8, 195, 144),
        (16, 256, 80),
        (24, 4096, 4096),
        (32, 3072, 3072),
        # Wide-M (128x128x32, 256x128x32, general, unaligned M/N, K%32==16)
        (64, 128, 128),
        (128, 128, 128),
        (256, 256, 176),
        (512, 4096, 4096),
        (4097, 3073, 3072),
    ],
)
def test_nvfp4_gemm_wide_and_narrow_shapes(v100_device, out_dtype, shape):
    """Test Wide-M, Narrow-M Split-K, and General NVFP4 GEMM kernels against dequantized FP32 reference."""
    M, N, K = shape
    torch.manual_seed(42)
    a_f = torch.randn(M, K, device=v100_device, dtype=torch.bfloat16)
    b_f = torch.randn(N, K, device=v100_device, dtype=torch.bfloat16)
    sa = (torch.amax(a_f.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)
    sb = (torch.amax(b_f.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)

    qa, bsa = ck.quantize_nvfp4(a_f, sa)
    qb, bsb = ck.quantize_nvfp4(b_f, sb)
    bias = torch.randn(N, device=v100_device, dtype=out_dtype) if N <= 4096 else None

    a_ref = ck_eager.dequantize_nvfp4(qa, sa, bsa, torch.float32)
    b_ref = ck_eager.dequantize_nvfp4(qb, sb, bsb, torch.float32)
    ref = a_ref @ b_ref.t()
    if bias is not None:
        ref = ref + bias.float()

    with ZeroFallbackGuard(expect_nvfp4_ops=True):
        out = ck.scaled_mm_nvfp4(qa, qb, sa, sb, bsa, bsb, bias=bias, out_dtype=out_dtype)

    assert out.shape == (M, N)
    assert out.dtype == out_dtype
    assert torch.isfinite(out).all()
    assert cosine_sim(out, ref) >= 0.999


def test_nvfp4_gemm_hi_first_false_and_alpha(v100_device):
    """Verify hi_first=False and explicit alpha tensor in nvfp4_gemm."""
    torch.manual_seed(7)
    M, N, K = 128, 128, 128
    a_f = torch.randn(M, K, device=v100_device, dtype=torch.float16)
    b_f = torch.randn(N, K, device=v100_device, dtype=torch.float16)
    sa = torch.tensor(0.01, device=v100_device, dtype=torch.float32)
    sb = torch.tensor(0.02, device=v100_device, dtype=torch.float32)
    alpha = torch.tensor(0.0005, device=v100_device, dtype=torch.float32)

    qa, bsa = torch.ops.volta_native.quantize_nvfp4(a_f, sa, 0.0, False, False)
    qb, bsb = torch.ops.volta_native.quantize_nvfp4(b_f, sb, 0.0, False, False)

    out = torch.ops.volta_native.nvfp4_gemm(qa, qb, sa, sb, bsa, bsb, None, torch.float32, alpha, False)

    a_ref = ck_eager.dequantize_nvfp4(qa, torch.tensor(1.0, device=v100_device), bsa, torch.float32, hi_first=False)
    b_ref = ck_eager.dequantize_nvfp4(qb, torch.tensor(1.0, device=v100_device), bsb, torch.float32, hi_first=False)
    ref = (a_ref @ b_ref.t()) * alpha
    assert cosine_sim(out, ref) >= 0.9999


def test_warp_butterfly_rht_16(v100_device):
    """Verify 16-element warp-butterfly Random Hadamard Transform orthogonality and involution."""
    torch.manual_seed(99)
    x = torch.randn(64, 128, device=v100_device, dtype=torch.float32)
    signs = torch.where(torch.randint(0, 2, (16,), device=v100_device) == 0, 1.0, -1.0).float()

    y = torch.ops.volta_native.hadamard_transform_16(x, None)
    # H16 is symmetric orthogonal: H(H(x)) == x and ||H(x)|| == ||x||
    x_rec = torch.ops.volta_native.hadamard_transform_16(y, None)
    assert torch.allclose(x, x_rec, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-4, rtol=1e-4)

    # With random signs: H(D * x) preserves norm
    y_rht = torch.ops.volta_native.hadamard_transform_16(x, signs)
    assert torch.allclose(x.norm(dim=-1), y_rht.norm(dim=-1), atol=1e-4, rtol=1e-4)


def test_xorshift32_stochastic_rounding_unbiased(v100_device):
    """Verify xorshift32 software stochastic rounding is unbiased in expectation."""
    # Constant value 1.25 (halfway between 1.0 and 1.5) and 2.75 (75% from 2.0 to 3.0)
    x = torch.full((1, 16), 1.25, device=v100_device, dtype=torch.float32)
    x[0, 8:] = 2.75
    pts = torch.tensor(1.0, device=v100_device, dtype=torch.float32)

    acc = torch.zeros_like(x)
    n_trials = 250
    for seed in range(1, n_trials + 1):
        qx, bs = torch.ops.volta_native.quantize_nvfp4_sr(x, pts, seed, 0.0, False, True)
        dq = torch.ops.volta_native.dequantize_nvfp4(qx, pts, bs, torch.float32, True)
        acc += dq
    mean_val = acc / n_trials
    assert (mean_val[0, :8].mean().item() - 1.25) < 0.08
    assert abs(mean_val[0, :8].mean().item() - 1.25) < 0.08
    assert abs(mean_val[0, 8:].mean().item() - 2.75) < 0.12


def test_comfy_kitchen_tensorcore_nvfp4_layout_e2e(v100_device):
    """Verify comfy-kitchen TensorCoreNVFP4Layout routes through volta_sm70 with zero fallbacks."""
    backends = ck.list_backends()
    assert backends["volta_sm70"]["available"] is True
    assert TensorCoreNVFP4Layout.supports_fast_matmul() is True

    torch.manual_seed(123)
    x = torch.randn(256, 512, device=v100_device, dtype=torch.bfloat16)
    w = torch.randn(512, 512, device=v100_device, dtype=torch.bfloat16)
    bias = torch.randn(512, device=v100_device, dtype=torch.bfloat16)

    volta_native.reset_stats()
    qx = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
    qw = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")
    out_lin = F.linear(qx, qw, bias)
    out_mm = torch.mm(qx, qw.t())
    stats = volta_native.get_stats()

    assert stats["nvfp4_quant_calls"] >= 2
    assert stats["nvfp4_mm_calls"] >= 2
    assert stats["fallback_calls"] == 0
    assert torch.isfinite(out_lin).all()
    assert torch.isfinite(out_mm).all()

    ref_lin_deq = F.linear(qx.dequantize().float(), qw.dequantize().float(), bias.float())
    ref_mm_deq = qx.dequantize().float() @ qw.dequantize().float().t()
    assert cosine_sim(out_lin, ref_lin_deq) >= 0.9999
    assert cosine_sim(out_mm, ref_mm_deq) >= 0.9999

    ref_lin = F.linear(x.float(), w.float(), bias.float())
    ref_mm = x.float() @ w.float().t()
    assert cosine_sim(out_lin, ref_lin) >= 0.985
    assert cosine_sim(out_mm, ref_mm) >= 0.985


def test_pytorch_scaled_mm_v2_nvfp4(v100_device):
    """Verify direct PyTorch F.scaled_mm / aten::_scaled_mm_v2 NVFP4 path on V100."""
    torch.manual_seed(55)
    M, N, K = 128, 128, 128
    a_f = torch.randn(M, K, device=v100_device, dtype=torch.bfloat16)
    b_f = torch.randn(N, K, device=v100_device, dtype=torch.bfloat16)
    sa = (torch.amax(a_f.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)
    sb = (torch.amax(b_f.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)

    qa, bsa = ck.quantize_nvfp4(a_f, sa)
    qb, bsb = ck.quantize_nvfp4(b_f, sb)

    with ZeroFallbackGuard(expect_nvfp4_ops=True):
        out = F.scaled_mm(
            qa.view(torch.float4_e2m1fn_x2),
            qb.view(torch.float4_e2m1fn_x2).t(),
            scale_a=[bsa.view(-1), sa],
            scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            scale_b=[bsb.view(-1), sb],
            scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            output_dtype=torch.bfloat16,
        )

    a_ref = ck_eager.dequantize_nvfp4(qa, sa, bsa, torch.float32)
    b_ref = ck_eager.dequantize_nvfp4(qb, sb, bsb, torch.float32)
    ref = a_ref @ b_ref.t()
    assert cosine_sim(out, ref) >= 0.999


def test_mixed_gpu_nvfp4_passthrough(v100_device, non_sm70_device):
    """Verify cuda:2 (RTX 3070 sm_86) never enters volta_sm70 or volta_native NVFP4 kernels."""
    if non_sm70_device is None:
        pytest.skip("No non-sm_70 GPU detected")

    x = torch.randn(64, 64, device=non_sm70_device, dtype=torch.bfloat16)
    s = torch.tensor(1.0, device=non_sm70_device, dtype=torch.float32)

    selected = registry.get_capable_backend(
        "quantize_nvfp4",
        {"x": x, "per_tensor_scale": s},
    )
    assert selected != "volta_sm70", "Non-sm_70 device routed to volta_sm70!"

    volta_native.reset_stats()
    with torch.cuda.device(non_sm70_device):
        try:
            qa, bsa = ck.quantize_nvfp4(x, s)
            dq = ck.dequantize_nvfp4(qa, s, bsa, torch.bfloat16)
            assert dq.device == non_sm70_device
        except RuntimeError:
            # comfy-kitchen's prebuilt CUDA backend requires CUDA 13 driver; falling through proves volta_sm70 bypassed cuda:2
            qa, bsa = ck_eager.quantize_nvfp4(x, s)
    stats = volta_native.get_stats()
    assert stats["nvfp4_quant_calls"] == 0
    assert stats["nvfp4_dequant_calls"] == 0

    # Also test _scaled_mm_v2 passthrough on non-sm_70
    with pytest.raises((RuntimeError, NotImplementedError)):
        _ = F.scaled_mm(
            qa.view(torch.float4_e2m1fn_x2),
            qa.view(torch.float4_e2m1fn_x2).t(),
            scale_a=[bsa.view(-1), s],
            scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            scale_b=[bsa.view(-1), s],
            scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            output_dtype=torch.bfloat16,
        )
    stats2 = volta_native.get_stats()
    assert stats2["nvfp4_mm_calls"] == 0
    assert stats2["passthrough_non_sm70_calls"] >= 1


def test_zero_edit_nvfp4_subprocess(v100_device):
    """Fresh subprocess without importing volta_native runs comfy_kitchen TensorCoreNVFP4Layout on V100."""
    script = f"""
import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
import comfy_kitchen as ck
from comfy_kitchen.tensor import QuantizedTensor

dev = torch.device("cuda:{v100_device.index}")
x = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
w = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
qx = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
qw = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")

_ = F.linear(qx, qw)
torch.cuda.synchronize()

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    _ = F.linear(qx, qw)
    torch.cuda.synchronize()

names = [e.key for e in prof.key_averages() if e.device_time_total > 0]
assert any("nvfp4_" in n for n in names), f"Missing volta_native NVFP4 kernel in {{names}}"
print("ZERO_EDIT_NVFP4_OK")
"""
    env = os.environ.copy()
    env["VOLTA_NATIVE_STRICT"] = "1"
    out = subprocess.check_output([sys.executable, "-c", script], env=env, text=True)
    assert "ZERO_EDIT_NVFP4_OK" in out


@pytest.mark.parametrize("num_blocks", [1, 3, 17, 257])
def test_hadamard_odd_blocks(v100_device, num_blocks):
    """C2 regression: odd total_blocks leaves half a warp inactive; must not hit warp-sync UB."""
    torch.manual_seed(301 + num_blocks)
    x = torch.randn(num_blocks, 16, device=v100_device, dtype=torch.float32)
    signs = torch.where(torch.randn(16, device=v100_device) >= 0, 1.0, -1.0)
    out = torch.ops.volta_native.hadamard_transform_16(x, signs)
    torch.cuda.synchronize(v100_device)

    # Build exact 16x16 Sylvester-Hadamard matrix / 4
    H = torch.tensor([[1.0]], device=v100_device)
    for _ in range(4):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    ref = ((x * signs) @ H.t()) * 0.25
    assert torch.isfinite(out).all()
    assert (out - ref).abs().max().item() < 1e-5


def test_nvfp4_splitk_multistream(v100_device):
    """C3 regression: concurrent narrow-M split-K NVFP4 GEMMs on separate streams must not race."""
    torch.manual_seed(302)
    M, N, K = 8, 4096, 4096
    a1 = torch.randn(M, K, device=v100_device, dtype=torch.bfloat16)
    b1 = torch.randn(N, K, device=v100_device, dtype=torch.bfloat16)
    a2 = torch.randn(M, K, device=v100_device, dtype=torch.bfloat16) * 2.0
    b2 = torch.randn(N, K, device=v100_device, dtype=torch.bfloat16) * -1.5

    sa1 = (a1.abs().amax().float() / (448.0 * 6.0)).clamp(min=1e-6)
    sb1 = (b1.abs().amax().float() / (448.0 * 6.0)).clamp(min=1e-6)
    sa2 = (a2.abs().amax().float() / (448.0 * 6.0)).clamp(min=1e-6)
    sb2 = (b2.abs().amax().float() / (448.0 * 6.0)).clamp(min=1e-6)

    qa1, bsa1 = torch.ops.volta_native.quantize_nvfp4(a1, sa1, 0.0, False, True)
    qb1, bsb1 = torch.ops.volta_native.quantize_nvfp4(b1, sb1, 0.0, False, True)
    qa2, bsa2 = torch.ops.volta_native.quantize_nvfp4(a2, sa2, 0.0, False, True)
    qb2, bsb2 = torch.ops.volta_native.quantize_nvfp4(b2, sb2, 0.0, False, True)

    ref1 = torch.ops.volta_native.nvfp4_gemm(qa1, qb1, sa1, sb1, bsa1, bsb1, None, torch.float32, None, True)
    ref2 = torch.ops.volta_native.nvfp4_gemm(qa2, qb2, sa2, sb2, bsa2, bsb2, None, torch.float32, None, True)
    torch.cuda.synchronize(v100_device)

    s1 = torch.cuda.Stream(device=v100_device)
    s2 = torch.cuda.Stream(device=v100_device)
    for _ in range(10):
        with torch.cuda.stream(s1):
            o1 = torch.ops.volta_native.nvfp4_gemm(qa1, qb1, sa1, sb1, bsa1, bsb1, None, torch.float32, None, True)
        with torch.cuda.stream(s2):
            o2 = torch.ops.volta_native.nvfp4_gemm(qa2, qb2, sa2, sb2, bsa2, bsb2, None, torch.float32, None, True)
        torch.cuda.synchronize(v100_device)
        assert torch.equal(o1, ref1), "Multi-stream race corrupted stream 1 output"
        assert torch.equal(o2, ref2), "Multi-stream race corrupted stream 2 output"


def test_scaled_mm_v2_nvfp4_bias_validation(v100_device):
    """G4 regression: _scaled_mm_v2 NVFP4 must reject bad bias shapes (no OOB read) and keep bias for K==0."""
    torch.manual_seed(303)
    M, N, K = 32, 64, 64
    a = torch.randn(M, K, device=v100_device, dtype=torch.bfloat16)
    b = torch.randn(N, K, device=v100_device, dtype=torch.bfloat16)
    sa = (a.abs().amax().float() / (448.0 * 6.0)).clamp(min=1e-6)
    sb = (b.abs().amax().float() / (448.0 * 6.0)).clamp(min=1e-6)
    qa, bsa = torch.ops.volta_native.quantize_nvfp4(a, sa, 0.0, False, True)
    qb, bsb = torch.ops.volta_native.quantize_nvfp4(b, sb, 0.0, False, True)

    bad_bias = torch.randn(N - 8, device=v100_device, dtype=torch.bfloat16)
    volta_native.strict_mode(True)
    try:
        with pytest.raises(RuntimeError, match="VOLTA_NATIVE_STRICT"):
            F.scaled_mm(
                qa.view(torch.float4_e2m1fn_x2),
                qb.view(torch.float4_e2m1fn_x2).t(),
                scale_a=[bsa.view(-1), sa],
                scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                scale_b=[bsb.view(-1), sb],
                scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                bias=bad_bias,
                output_dtype=torch.bfloat16,
            )
    finally:
        volta_native.strict_mode(False)

    # K == 0 with valid bias must preserve bias instead of zeroing out
    qa0 = torch.empty(M, 0, dtype=torch.uint8, device=v100_device).view(torch.float4_e2m1fn_x2)
    qb0 = torch.empty(N, 0, dtype=torch.uint8, device=v100_device).view(torch.float4_e2m1fn_x2)
    bs0 = torch.empty(0, dtype=torch.float8_e4m3fn, device=v100_device)
    bias = torch.randn(N, device=v100_device, dtype=torch.bfloat16)
    out0 = F.scaled_mm(
        qa0,
        qb0.t(),
        scale_a=[bs0, sa],
        scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        scale_b=[bs0, sb],
        scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        bias=bias,
        output_dtype=torch.bfloat16,
    )
    assert torch.equal(out0, bias.unsqueeze(0).expand(M, N))
