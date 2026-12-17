"""Suite B: Realistic 4-block Diffusion Transformer (DiT) E2E via comfy-kitchen (tests/test_06)."""

from __future__ import annotations

import logging
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import comfy_kitchen as ck
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreFP8Layout, TensorCoreNVFP4Layout
import volta_native
from volta_native.telemetry import ZeroFallbackGuard
from conftest import cosine_sim


class _DispatchRecorder(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class _DiTBlock(nn.Module):
    def __init__(self, dim: int = 3072, num_heads: int = 24, mlp_hidden: int = 8192) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.w_gate = nn.Linear(dim, mlp_hidden, bias=False)
        self.w_up = nn.Linear(dim, mlp_hidden, bias=False)
        self.w_down = nn.Linear(mlp_hidden, dim, bias=False)

    def quantize_weights(self, layout: str) -> "_QuantizedDiTBlock":
        return _QuantizedDiTBlock(self, layout)

    def forward_fp32(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = F.linear(h, self.qkv.weight.float(), self.qkv.bias.float())
        q, k, v = qkv.view(b, s, 3, self.num_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(b, s, d)
        x = x + F.linear(attn, self.proj.weight.float(), self.proj.bias.float())

        h2 = self.norm2(x)
        gate = F.linear(h2, self.w_gate.weight.float())
        up = F.linear(h2, self.w_up.weight.float())
        mlp_out = F.linear(F.silu(gate) * up, self.w_down.weight.float())
        return x + mlp_out


class _QuantizedDiTBlock(nn.Module):
    def __init__(self, ref: _DiTBlock, layout: str) -> None:
        super().__init__()
        self.dim = ref.dim
        self.num_heads = ref.num_heads
        self.head_dim = ref.head_dim
        self.layout = layout

        self.norm1 = ref.norm1
        self.norm2 = ref.norm2

        self.qkv_w = QuantizedTensor.from_float(ref.qkv.weight.detach().bfloat16(), layout)
        self.qkv_b = ref.qkv.bias.detach().bfloat16().clone()
        self.proj_w = QuantizedTensor.from_float(ref.proj.weight.detach().bfloat16(), layout)
        self.proj_b = ref.proj.bias.detach().bfloat16().clone()

        self.gate_w = QuantizedTensor.from_float(ref.w_gate.weight.detach().bfloat16(), layout)
        self.up_w = QuantizedTensor.from_float(ref.w_up.weight.detach().bfloat16(), layout)
        self.down_w = QuantizedTensor.from_float(ref.w_down.weight.detach().bfloat16(), layout)

    def _qlinear(self, x: torch.Tensor, qw: QuantizedTensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        b, s, d = x.shape
        x2d = x.reshape(b * s, d)
        qx = QuantizedTensor.from_float(x2d, self.layout)
        out = F.linear(qx, qw, bias)
        return out.reshape(b, s, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self._qlinear(h, self.qkv_w, self.qkv_b)
        q, k, v = qkv.view(b, s, 3, self.num_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self._qlinear(attn, self.proj_w, self.proj_b)

        h2 = self.norm2(x)
        gate = self._qlinear(h2, self.gate_w)
        up = self._qlinear(h2, self.up_w)
        mlp_out = self._qlinear(F.silu(gate) * up, self.down_w)
        return x + mlp_out


def _bench_median_ms(fn, warmups: int = 2, iters: int = 5) -> float:
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times[iters // 2]


@pytest.mark.parametrize("layout", ["TensorCoreFP8Layout", "TensorCoreNVFP4Layout"])
def test_dit_4block_flux_wan_e2e(v100_device, layout):
    """4-block DiT (B=1, Seq=4096, D=3072) on V100 with volta_sm70 backend & zero eager fallback."""
    torch.cuda.set_device(v100_device)
    torch.manual_seed(42)

    backends = ck.list_backends()
    assert backends["volta_sm70"]["available"] is True
    assert backends["volta_sm70"]["disabled"] is False
    assert TensorCoreFP8Layout.supports_fast_matmul() is True
    assert TensorCoreNVFP4Layout.supports_fast_matmul() is True

    B, Seq, D = 1, 4096, 3072
    num_heads = 24
    mlp_hidden = 8192
    n_blocks = 4

    with torch.no_grad():
        x_fp32 = torch.randn(B, Seq, D, device=v100_device, dtype=torch.float32) * 0.5
        ref_blocks = []
        for _ in range(n_blocks):
            blk = _DiTBlock(dim=D, num_heads=num_heads, mlp_hidden=mlp_hidden).to(v100_device)
            for p in blk.parameters():
                p.mul_(0.02)
            ref_blocks.append(blk)

        # Compute FP32 reference output, then free FP32 weights before quantized VRAM benchmark
        ref_out = x_fp32
        for blk in ref_blocks:
            ref_out = blk.forward_fp32(ref_out)
        ref_out_cpu = ref_out.cpu()
        del ref_out

        q_blocks = nn.ModuleList([blk.quantize_weights(layout) for blk in ref_blocks])
        del ref_blocks
        torch.cuda.empty_cache()

        x_bf16 = x_fp32.bfloat16()
        del x_fp32
        torch.cuda.empty_cache()

        # Verify comfy_kitchen.dispatch logs ONLY volta_sm70 (0 eager)
        dispatch_logger = logging.getLogger("comfy_kitchen.dispatch")
        prev_level = dispatch_logger.level
        dispatch_logger.setLevel(logging.DEBUG)
        rec = _DispatchRecorder()
        dispatch_logger.addHandler(rec)

        try:
            with ZeroFallbackGuard(
                expect_fp8_ops=(layout == "TensorCoreFP8Layout"),
                expect_nvfp4_ops=(layout == "TensorCoreNVFP4Layout"),
                expect_sdpa_ops=True,
                strict=True,
            ) as stats:
                out_q = x_bf16
                for qb in q_blocks:
                    out_q = qb(out_q)
                torch.cuda.synchronize(v100_device)
        finally:
            dispatch_logger.removeHandler(rec)
            dispatch_logger.setLevel(prev_level)

        assert torch.isfinite(out_q).all(), f"Non-finite output in {layout} 4-block DiT"
        cos = cosine_sim(out_q.cpu(), ref_out_cpu)
        min_cos = 0.99 if layout == "TensorCoreFP8Layout" else 0.94
        assert cos >= min_cos, f"{layout} 4-block DiT cos_sim={cos:.4f} < {min_cos}"

        # Assert comfy_kitchen dispatch used volta_sm70 and zero eager
        assert any("volta_sm70" in m for m in rec.messages), f"Missing volta_sm70 dispatch log: {rec.messages}"
        assert not any("Backend eager selected" in m for m in rec.messages), f"Unexpected eager dispatch: {rec.messages}"
        assert stats["sdpa_calls"] == n_blocks

        del out_q
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(v100_device)

        def run_volta():
            cur = x_bf16
            for qb in q_blocks:
                cur = qb(cur)
            return cur

        volta_ms = _bench_median_ms(run_volta, warmups=2, iters=5)
        volta_peak_mb = torch.cuda.max_memory_allocated(v100_device) / (1024**2)

        # Measure stock ComfyUI eager baseline on V100 (ck eager + PyTorch math SDPA)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(v100_device)
        volta_native.disable()
        try:
            with ck.use_backend("eager"), sdpa_kernel(SDPBackend.MATH):
                eager_ms = _bench_median_ms(run_volta, warmups=1, iters=3)
            eager_peak_mb = torch.cuda.max_memory_allocated(v100_device) / (1024**2)
        finally:
            volta_native.enable()

        speedup = eager_ms / volta_ms
        vram_saved_pct = (1.0 - volta_peak_mb / eager_peak_mb) * 100.0
        print(
            f"\n[DiT 4-Block {layout}] cos={cos:.5f} | "
            f"volta={volta_ms:.2f} ms ({volta_peak_mb:.1f} MB) | "
            f"ck_eager={eager_ms:.2f} ms ({eager_peak_mb:.1f} MB) | "
            f"speedup={speedup:.2f}x | vram_saved={vram_saved_pct:.1f}%"
        )
        assert speedup >= 2.0, f"Expected >= 2.0x DiT speedup, got {speedup:.2f}x"
        assert volta_peak_mb < eager_peak_mb, (
            f"Expected lower peak VRAM than eager: {volta_peak_mb:.1f} vs {eager_peak_mb:.1f}"
        )

        del q_blocks, x_bf16, ref_out_cpu
        torch.cuda.empty_cache()


def test_nvfp4_addmm_padded_and_broadcast_bias(v100_device):
    """P1 regression: NVFP4 addmm & linear with padded N (not % 16) and broadcast biases."""
    torch.cuda.set_device(v100_device)
    torch.manual_seed(601)
    M, K, N = 37, 68, 100  # none divisible by 16
    x = torch.randn(M, K, device=v100_device, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=v100_device, dtype=torch.bfloat16)
    qx = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
    qw = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")

    x_dq = qx.dequantize().float()
    w_dq = qw.dequantize().float()

    # 1. F.linear with 1D padded-N bias
    bias_1d = torch.randn(N, device=v100_device, dtype=torch.bfloat16)
    with ZeroFallbackGuard(expect_nvfp4_ops=True, strict=True):
        out_lin = F.linear(qx, qw, bias_1d)
    ref_1d = F.linear(x_dq, w_dq, bias_1d.float())
    assert out_lin.shape == (M, N)
    assert cosine_sim(out_lin, ref_1d) >= 0.999

    # 2. torch.addmm with 1D padded-N bias
    with ZeroFallbackGuard(expect_nvfp4_ops=True, strict=True):
        out_addmm = torch.addmm(bias_1d, qx, qw.t())
    assert out_addmm.shape == (M, N)
    assert cosine_sim(out_addmm, ref_1d) >= 0.999

    # 3. torch.addmm with broadcastable 2D biases ([1, N], [M, 1], scalar)
    for b_shape in ((1, N), (M, 1), (M, N)):
        b_bc = torch.randn(*b_shape, device=v100_device, dtype=torch.bfloat16)
        with ZeroFallbackGuard(expect_nvfp4_ops=True, strict=True):
            out_bc = torch.addmm(b_bc, qx, qw.t())
        ref_bc = torch.addmm(b_bc.float(), x_dq, w_dq.t())
        assert out_bc.shape == (M, N)
        assert cosine_sim(out_bc, ref_bc) >= 0.999

    # 4. Wrong-device bias must raise RuntimeError cleanly (never crash GPU)
    bias_cpu = torch.randn(N, device="cpu", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        torch.addmm(bias_cpu, qx, qw.t())
