"""Suite B: Zero-edit .pth startup hooks, env flags, and profiler verification (tests/test_05)."""

from __future__ import annotations

import os
import subprocess
import sys
import time


def _run_fresh_py(script: str, env_overrides: dict[str, str] | None = None, check: bool = True):
    env = os.environ.copy()
    for k in ("VOLTA_NATIVE_DISABLE", "VOLTA_NATIVE_STRICT", "VOLTA_NATIVE_LOG"):
        env.pop(k, None)
    if env_overrides:
        env.update(env_overrides)
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and res.returncode != 0:
        raise AssertionError(
            f"Subprocess failed (rc={res.returncode})\n--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}"
        )
    return res


def test_pth_overhead_without_torch():
    """Verify <5ms overhead when torch is not imported and torch/volta_native._C stay unloaded."""
    # 1. Measure direct _pth_hook import time in a fresh process without torch
    script = """
import sys, time
t0 = time.perf_counter()
import volta_native._pth_hook  # noqa: F401
dt_ms = (time.perf_counter() - t0) * 1000.0
assert "torch" not in sys.modules, "torch should not be imported by _pth_hook"
assert "volta_native._C" not in sys.modules, "volta_native._C should not be loaded without torch"
print(f"HOOK_MS={dt_ms:.3f}")
"""
    res = _run_fresh_py(script)
    line = [ln for ln in res.stdout.splitlines() if ln.startswith("HOOK_MS=")][0]
    hook_ms = float(line.split("=", 1)[1])
    assert hook_ms < 5.0, f"_pth_hook overhead too high: {hook_ms:.3f} ms"

    # 2. Compare full interpreter startup delta (enabled vs VOLTA_NATIVE_DISABLE=1)
    n_runs = 5
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _run_fresh_py("import sys; assert 'torch' not in sys.modules")
    enabled_ms = (time.perf_counter() - t0) / n_runs * 1000.0

    t1 = time.perf_counter()
    for _ in range(n_runs):
        _run_fresh_py("import sys; assert 'torch' not in sys.modules", {"VOLTA_NATIVE_DISABLE": "1"})
    disabled_ms = (time.perf_counter() - t1) / n_runs * 1000.0

    delta_ms = enabled_ms - disabled_ms
    print(f"\n[pth overhead] hook={hook_ms:.2f} ms, startup_delta={delta_ms:.2f} ms")
    assert delta_ms < 15.0, f"Startup delta unexpectedly high: {delta_ms:.2f} ms"


def test_env_disable_prevents_activation(v100_device):
    """VOLTA_NATIVE_DISABLE=1 disables all hooks and never loads volta_native._C."""
    script = f"""
import sys
import torch
from torch.profiler import profile, ProfilerActivity

assert "volta_native._C" not in sys.modules, "volta_native._C loaded despite VOLTA_NATIVE_DISABLE=1"
dev = torch.device("cuda:{v100_device.index}")
assert torch.cuda.get_device_capability(dev) == (7, 0)
a = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
b = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
_ = torch.mm(a, b)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    _ = torch.mm(a, b)
    torch.cuda.synchronize()
names = [e.key for e in prof.key_averages() if e.device_time_total > 0]
assert not any("vbf16_" in n or "virtual_bf16" in n for n in names), f"Unexpected volta_native kernel: {{names}}"
print("DISABLE_OK")
"""
    res = _run_fresh_py(script, {"VOLTA_NATIVE_DISABLE": "1"})
    assert "DISABLE_OK" in res.stdout


def test_env_log_emits_dispatch_logs(v100_device):
    """VOLTA_NATIVE_LOG=1 logs intercepted dispatches without importing volta_native."""
    script = f"""
import torch
import torch.nn.functional as F

dev = torch.device("cuda:{v100_device.index}")
a = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
b = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
_ = torch.mm(a, b)

a8 = a.to(torch.float8_e4m3fn)
b8 = b.t().to(torch.float8_e4m3fn)
s = torch.tensor(1.0, device=dev, dtype=torch.float32)
_ = torch._scaled_mm(a8, b8, s, s, out_dtype=torch.bfloat16)

q = torch.randn(1, 2, 128, 64, device=dev, dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
_ = F.scaled_dot_product_attention(q, k, v, is_causal=False)
torch.cuda.synchronize()
print("LOG_OK")
"""
    res = _run_fresh_py(script, {"VOLTA_NATIVE_LOG": "1"})
    assert "LOG_OK" in res.stdout
    assert "[volta_native] bf16_mm" in res.stderr
    assert "[volta_native] fp8_gemm" in res.stderr
    assert "[volta_native] flash_attn_fwd" in res.stderr


def test_env_strict_raises_on_fallback(v100_device):
    """VOLTA_NATIVE_STRICT=1 raises RuntimeError when an op attempts fallback on sm_70."""
    script = f"""
import torch
import torch.nn.functional as F

dev = torch.device("cuda:{v100_device.index}")
q = torch.randn(1, 2, 64, 64, device=dev, dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
mask = torch.zeros(1, 1, 64, 64, device=dev, dtype=torch.bfloat16)
try:
    _ = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    raise AssertionError("Expected RuntimeError on VOLTA_NATIVE_STRICT fallback")
except RuntimeError as e:
    assert "VOLTA_NATIVE_STRICT" in str(e), f"Unexpected error: {{e}}"
print("STRICT_RAISED_OK")
"""
    res = _run_fresh_py(script, {"VOLTA_NATIVE_STRICT": "1"})
    assert "STRICT_RAISED_OK" in res.stdout


def test_comfy_kitchen_imported_before_torch(v100_device):
    """Verify importing comfy_kitchen before torch works cleanly with .pth lazy hook."""
    script = f"""
import comfy_kitchen as ck
import torch
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreFP8Layout, TensorCoreNVFP4Layout

dev = torch.device("cuda:{v100_device.index}")
torch.cuda.set_device(dev)
backends = ck.list_backends()
assert backends["volta_sm70"]["available"] is True
assert TensorCoreFP8Layout.supports_fast_matmul() is True
assert TensorCoreNVFP4Layout.supports_fast_matmul() is True

x = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
w = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
qx = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
qw = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")
y = torch.nn.functional.linear(qx, qw)
assert torch.isfinite(y).all()
print("CK_FIRST_OK")
"""
    res = _run_fresh_py(script, {"VOLTA_NATIVE_STRICT": "1"})
    assert "CK_FIRST_OK" in res.stdout


def test_zero_edit_all_ops_profiler_strict(v100_device):
    """Fresh subprocess NEVER imports volta_native, sets VOLTA_NATIVE_STRICT=1, and profiles all ops."""
    script = f"""
import sys
assert "volta_native._C" not in sys.modules, "volta_native._C must not load before torch"
import torch
assert "volta_native._C" in sys.modules, "volta_native._C should auto-activate via .pth hook on import torch"
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
import comfy_kitchen as ck
from comfy_kitchen.tensor import QuantizedTensor

dev = torch.device("cuda:{v100_device.index}")
torch.cuda.set_device(dev)

assert torch.cuda.get_device_capability(dev) == (7, 0), "Device capability must remain truthful (7, 0)"
assert torch.cuda.is_bf16_supported() is True

# 1. BF16 mm / addmm / bmm / F.linear
a = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
b = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
bias = torch.randn(256, device=dev, dtype=torch.bfloat16)
ba = torch.randn(2, 128, 128, device=dev, dtype=torch.bfloat16)
bb = torch.randn(2, 128, 128, device=dev, dtype=torch.bfloat16)
_ = torch.mm(a, b)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof_bf16:
    y_mm = torch.mm(a, b)
    y_addmm = torch.addmm(bias, a, b)
    y_bmm = torch.bmm(ba, bb)
    y_lin = F.linear(a, b, bias)
    torch.cuda.synchronize()
bf16_kernels = [e.key for e in prof_bf16.key_averages() if e.device_time_total > 0]
assert any("vbf16_" in k or "virtual_bf16" in k for k in bf16_kernels), f"Missing BF16 kernel: {{bf16_kernels}}"
assert not any("sgemm" in k.lower() or "cutlass::simt" in k.lower() for k in bf16_kernels), f"Fallback in {{bf16_kernels}}"
assert torch.isfinite(y_mm).all() and torch.isfinite(y_addmm).all() and torch.isfinite(y_bmm).all() and torch.isfinite(y_lin).all()

# 2. FP8 _scaled_mm & _scaled_mm_v2 (F.scaled_mm)
a8 = a.to(torch.float8_e4m3fn)
b8 = b.t().to(torch.float8_e4m3fn)
sa = torch.tensor(1.0, device=dev, dtype=torch.float32)
sb = torch.tensor(1.0, device=dev, dtype=torch.float32)
with profile(activities=[ProfilerActivity.CUDA]) as prof_fp8:
    y_fp8_1 = torch._scaled_mm(a8, b8, sa, sb, out_dtype=torch.bfloat16)
    y_fp8_2 = F.scaled_mm(
        a8,
        b8,
        scale_a=sa,
        scale_recipe_a=F.ScalingType.TensorWise,
        scale_b=sb,
        scale_recipe_b=F.ScalingType.TensorWise,
        output_dtype=torch.bfloat16,
    )
    torch.cuda.synchronize()
fp8_kernels = [e.key for e in prof_fp8.key_averages() if e.device_time_total > 0]
assert any("fp8_" in k for k in fp8_kernels), f"Missing FP8 kernel: {{fp8_kernels}}"
assert not any("sgemm" in k.lower() or "cutlass::simt" in k.lower() for k in fp8_kernels), f"Fallback in {{fp8_kernels}}"
assert torch.isfinite(y_fp8_1).all() and torch.isfinite(y_fp8_2).all()

# 3. NVFP4 comfy-kitchen linear
qx = QuantizedTensor.from_float(a, "TensorCoreNVFP4Layout")
qw = QuantizedTensor.from_float(b, "TensorCoreNVFP4Layout")
with profile(activities=[ProfilerActivity.CUDA]) as prof_nv4:
    y_nv4 = F.linear(qx, qw, bias)
    torch.cuda.synchronize()
nv4_kernels = [e.key for e in prof_nv4.key_averages() if e.device_time_total > 0]
assert any("nvfp4_" in k for k in nv4_kernels), f"Missing NVFP4 kernel: {{nv4_kernels}}"
assert not any("sgemm" in k.lower() or "cutlass::simt" in k.lower() for k in nv4_kernels), f"Fallback in {{nv4_kernels}}"
assert torch.isfinite(y_nv4).all()

# 4. BF16 SDPA fwd + bwd
q = torch.randn(1, 4, 256, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(1, 4, 256, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(1, 4, 256, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
with profile(activities=[ProfilerActivity.CUDA]) as prof_sdpa:
    y_attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    y_attn.sum().backward()
    torch.cuda.synchronize()
sdpa_kernels = [e.key for e in prof_sdpa.key_averages() if e.device_time_total > 0]
assert any("volta_flash_attn_fwd_kernel" in k for k in sdpa_kernels), f"Missing FA fwd: {{sdpa_kernels}}"
assert any("volta_flash_attn_bwd_dq_kernel" in k for k in sdpa_kernels), f"Missing FA bwd_dq: {{sdpa_kernels}}"
assert any("volta_flash_attn_bwd_dkv_kernel" in k for k in sdpa_kernels), f"Missing FA bwd_dkv: {{sdpa_kernels}}"
assert not any("sgemm" in k.lower() or "math" in k.lower() for k in sdpa_kernels), f"Fallback in {{sdpa_kernels}}"
assert torch.isfinite(y_attn).all() and torch.isfinite(q.grad).all()

print("ZERO_EDIT_ALL_OPS_STRICT_OK")
"""
    res = _run_fresh_py(script, {"VOLTA_NATIVE_STRICT": "1"})
    assert "ZERO_EDIT_ALL_OPS_STRICT_OK" in res.stdout
