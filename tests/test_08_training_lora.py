"""Suite D: 50-step Virtual BF16 Transformer Training & QLoRA Fine-Tuning (tests/test_08)."""

from __future__ import annotations

import copy
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import volta_native
from volta_native.lora_utils import VoltaLoRALinear
from volta_native.telemetry import ZeroFallbackGuard


class _TrainBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.fc1 = nn.Linear(dim, mlp_hidden, bias=False)
        self.fc2 = nn.Linear(mlp_hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        q, k, v = qkv.view(b, s, 3, self.num_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.proj(attn)

        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class _TrainDiTModel(nn.Module):
    def __init__(self, n_layers: int, dim: int, num_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_TrainBlock(dim, num_heads, mlp_hidden) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


def _convert_to_qlora(model: _TrainDiTModel, quant_mode: str, rank: int = 16) -> tuple[int, int]:
    total_base = 0
    total_dense = 0
    for blk in model.blocks:
        for attr in ("qkv", "proj", "fc1", "fc2"):
            lin: nn.Linear = getattr(blk, attr)
            qlin = VoltaLoRALinear.from_linear(lin, quant_mode=quant_mode, rank=rank, alpha=float(rank))
            total_base += qlin.base_weight_nbytes()
            total_dense += qlin.dense_bf16_nbytes()
            setattr(blk, attr, qlin)
    return total_base, total_dense


def test_bf16_full_training_6layer_dit_50_steps(v100_device):
    """50-step AdamW full training of 6-layer BF16 DiT (D=1024, Seq=512), NO GradScaler, <=2% of FP32."""
    torch.cuda.set_device(v100_device)
    torch.manual_seed(801)

    B, Seq, D = 1, 512, 1024
    n_layers, num_heads, mlp_hidden = 6, 16, 2048

    model_fp32 = _TrainDiTModel(n_layers, D, num_heads, mlp_hidden).to(v100_device)
    for p in model_fp32.parameters():
        with torch.no_grad():
            p.mul_(0.05)

    model_bf16 = copy.deepcopy(model_fp32).to(dtype=torch.bfloat16)

    x_fp32 = torch.randn(B, Seq, D, device=v100_device, dtype=torch.float32) * 0.5
    target_fp32 = (x_fp32 * 0.6 + 0.25).detach()
    x_bf16 = x_fp32.bfloat16()
    target_bf16 = target_fp32.bfloat16()

    opt_fp32 = torch.optim.AdamW(model_fp32.parameters(), lr=1e-4)
    opt_bf16 = torch.optim.AdamW(model_bf16.parameters(), lr=1e-4)

    losses_fp32: list[float] = []
    for _ in range(50):
        opt_fp32.zero_grad(set_to_none=True)
        out = model_fp32(x_fp32)
        loss = F.mse_loss(out, target_fp32)
        loss.backward()
        opt_fp32.step()
        losses_fp32.append(loss.item())

    losses_bf16: list[float] = []
    with ZeroFallbackGuard(expect_bf16_ops=True, expect_sdpa_ops=True, strict=True):
        for _ in range(50):
            opt_bf16.zero_grad(set_to_none=True)
            out = model_bf16(x_bf16)
            loss = F.mse_loss(out, target_bf16)
            assert torch.isfinite(loss), "Non-finite BF16 training loss"
            loss.backward()
            opt_bf16.step()
            losses_bf16.append(loss.item())

    for name, p in model_bf16.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite param {name}"
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad {name}"

    # Monotonic loss drop across 5-step windows and >50% reduction
    window_means = [sum(losses_bf16[i : i + 5]) / 5.0 for i in range(0, 50, 5)]
    for i in range(len(window_means) - 1):
        assert window_means[i + 1] < window_means[i], (
            f"Non-monotonic window loss at {i}: {window_means}"
        )
    assert losses_bf16[-1] < 0.5 * losses_bf16[0], (
        f"Insufficient convergence: {losses_bf16[0]:.5f} -> {losses_bf16[-1]:.5f}"
    )

    rel_diff = abs(losses_bf16[-1] - losses_fp32[-1]) / max(losses_fp32[-1], 1e-6)
    print(
        f"\n[6-layer BF16 Train] fp32: {losses_fp32[0]:.5f}->{losses_fp32[-1]:.5f} | "
        f"bf16: {losses_bf16[0]:.5f}->{losses_bf16[-1]:.5f} | rel_diff={rel_diff*100:.2f}%"
    )
    assert rel_diff <= 0.02, f"BF16 final loss diverged from FP32 by {rel_diff*100:.2f}% (>2%)"


@pytest.mark.parametrize("quant_mode", ["fp8", "nvfp4"])
def test_qlora_finetuning_50_steps(v100_device, quant_mode):
    """50-step QLoRA fine-tuning (frozen FP8/NVFP4 base + Virtual-BF16 LoRA) with >=3x speedup."""
    torch.cuda.set_device(v100_device)
    torch.manual_seed(802)

    B, Seq, D = 8, 512, 3072
    n_layers, num_heads, mlp_hidden = 2, 24, 12288

    torch.cuda.empty_cache()
    base_model = _TrainDiTModel(n_layers, D, num_heads, mlp_hidden).to(
        device=v100_device, dtype=torch.bfloat16
    )
    for p in base_model.parameters():
        with torch.no_grad():
            p.mul_(0.04)

    base_bytes, dense_bytes = _convert_to_qlora(base_model, quant_mode=quant_mode, rank=16)
    vram_ratio = base_bytes / dense_bytes
    if quant_mode == "fp8":
        assert 0.48 <= vram_ratio <= 0.55, f"Expected FP8 base VRAM ~0.5x, got {vram_ratio:.3f}x"
    else:
        assert 0.25 <= vram_ratio <= 0.33, f"Expected NVFP4 base VRAM ~0.28x, got {vram_ratio:.3f}x"

    trainable_params = [p for p in base_model.parameters() if p.requires_grad]
    assert len(trainable_params) == n_layers * 4 * 2  # lora_A + lora_B per linear
    assert all(p.dtype == torch.bfloat16 for p in trainable_params)

    x = torch.randn(B, Seq, D, device=v100_device, dtype=torch.bfloat16) * 0.5
    # Low-rank target residual (rank=16) so a rank-16 QLoRA adapter can fit it cleanly
    u_lr = torch.randn(D, 16, device=v100_device, dtype=torch.bfloat16) * 0.04
    v_lr = torch.randn(16, D, device=v100_device, dtype=torch.bfloat16) * 0.04
    target = (x + (x @ u_lr) @ v_lr).detach()
    opt = torch.optim.AdamW(trainable_params, lr=5e-4)

    volta_native.reset_stats()
    losses: list[float] = []
    with ZeroFallbackGuard(
        expect_bf16_ops=True,
        expect_fp8_ops=(quant_mode == "fp8"),
        expect_nvfp4_ops=(quant_mode == "nvfp4"),
        expect_sdpa_ops=True,
    ):
        for step in range(50):
            opt.zero_grad(set_to_none=True)
            out = base_model(x)
            loss = F.mse_loss(out, target)
            assert torch.isfinite(loss), f"Non-finite QLoRA loss at step {step}"
            loss.backward()

            # After step 0 updates lora_B, every LoRA param must have finite non-zero grad
            if step == 49:
                for name, p in base_model.named_parameters():
                    if p.requires_grad:
                        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
                        assert p.grad.norm().item() > 0.0, f"Zero grad on {name}"

            opt.step()
            losses.append(loss.item())

    stats_after = volta_native.get_stats()
    assert stats_after["fp8_dequant_calls"] == 0, f"Unexpected FP8 full-weight dequant in QLoRA backward: {stats_after}"
    assert stats_after["nvfp4_dequant_calls"] == 0, f"Unexpected NVFP4 full-weight dequant in QLoRA backward: {stats_after}"

    assert losses[-1] < 0.6 * losses[0], (
        f"QLoRA ({quant_mode}) did not converge cleanly: {losses[0]:.5f} -> {losses[-1]:.5f}"
    )

    # Measure median step time vs stock V100 fallback (disable volta_native + math SDPA)
    def _one_step():
        opt.zero_grad(set_to_none=True)
        out = base_model(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        opt.step()

    for _ in range(3):
        _one_step()
    torch.cuda.synchronize(v100_device)

    n_bench = 8
    s_ev = [torch.cuda.Event(enable_timing=True) for _ in range(n_bench)]
    e_ev = [torch.cuda.Event(enable_timing=True) for _ in range(n_bench)]
    for i in range(n_bench):
        s_ev[i].record()
        _one_step()
        e_ev[i].record()
    torch.cuda.synchronize(v100_device)
    volta_step_ms = sorted(s.elapsed_time(e) for s, e in zip(s_ev, e_ev))[n_bench // 2]

    volta_native.disable()
    try:
        with sdpa_kernel(SDPBackend.MATH):
            _one_step()
            torch.cuda.synchronize(v100_device)
            s_fb = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            e_fb = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            for i in range(4):
                s_fb[i].record()
                _one_step()
                e_fb[i].record()
            torch.cuda.synchronize(v100_device)
            stock_step_ms = sorted(s.elapsed_time(e) for s, e in zip(s_fb, e_fb))[2]
    finally:
        volta_native.enable()

    speedup = stock_step_ms / volta_step_ms
    print(
        f"\n[QLoRA {quant_mode}] base_vram_ratio={vram_ratio:.3f}x | "
        f"loss: {losses[0]:.5f}->{losses[-1]:.5f} | "
        f"volta_step={volta_step_ms:.2f} ms | stock_step={stock_step_ms:.2f} ms | "
        f"speedup={speedup:.2f}x"
    )
    assert speedup >= 3.0, f"Expected >= 3.0x QLoRA speedup over stock V100 fallback, got {speedup:.2f}x"

    del base_model, opt, x, target
    torch.cuda.empty_cache()


def test_nvfp4_lora_padded_out_with_bias(v100_device):
    """P1 regression: VoltaLoRALinear NVFP4 with out_features % 16 != 0 and bias=True."""
    torch.cuda.set_device(v100_device)
    torch.manual_seed(803)
    lin = nn.Linear(100, 100, bias=True, device=v100_device, dtype=torch.bfloat16)
    qlin = VoltaLoRALinear.from_linear(lin, quant_mode="nvfp4", rank=8, alpha=8.0)

    x = torch.randn(2, 17, 100, device=v100_device, dtype=torch.bfloat16, requires_grad=True)
    with ZeroFallbackGuard(expect_nvfp4_ops=True, expect_bf16_ops=True, strict=True):
        out = qlin(x)
        out.sum().backward()

    assert out.shape == (2, 17, 100)
    assert torch.isfinite(out).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert qlin.lora_B.grad is not None and qlin.lora_B.grad.norm().item() > 0.0

    # Compare against dense reference (lora_B starts at zero, so forward == base + bias)
    with torch.no_grad():
        ref = lin(x.detach())
    cos = F.cosine_similarity(out.detach().float().reshape(-1), ref.float().reshape(-1), dim=0).item()
    assert cos >= 0.96, f"Padded-N NVFP4 LoRA cos={cos:.4f}"


def test_lora_without_comfy_kitchen_subprocess(v100_device):
    """P4 regression: VoltaLoRALinear FP8 & NVFP4 must work on sm_70 when comfy_kitchen is absent."""
    import subprocess
    import sys

    script = f"""
import sys
import importlib.abc

class BlockComfyKitchen(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "comfy_kitchen" or fullname.startswith("comfy_kitchen."):
            raise ModuleNotFoundError("blocked comfy_kitchen for P4 test")
        return None

sys.meta_path.insert(0, BlockComfyKitchen())

import torch
import torch.nn as nn
from volta_native.lora_utils import VoltaLoRALinear

dev = torch.device("cuda:{v100_device.index}")
for mode in ("fp8", "nvfp4"):
    lin = nn.Linear(100, 100, bias=True, device=dev, dtype=torch.bfloat16)
    qlin = VoltaLoRALinear.from_linear(lin, quant_mode=mode, rank=8, alpha=8.0)
    x = torch.randn(4, 100, device=dev, dtype=torch.bfloat16, requires_grad=True)
    y = qlin(x)
    y.sum().backward()
    assert y.shape == (4, 100) and torch.isfinite(y).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
print("NO_COMFY_KITCHEN_OK")
"""
    out = subprocess.check_output([sys.executable, "-c", script], text=True)
    assert "NO_COMFY_KITCHEN_OK" in out
