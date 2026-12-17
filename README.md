# volta-native

Native CUDA kernels that bring BF16, FP8, NVFP4, and FlashAttention compute to
NVIDIA Volta (`sm_70`) GPUs — Tesla V100 — without changing your model code.

V100 has no native BF16, FP8, or FP4 Tensor Cores, so `volta-native` routes
those dtypes onto the hardware it does have: `HMMA.884` (FP16 Tensor Core math),
INT32 ALU unpacking, and FP32 FMA rescaling. It hooks into PyTorch via a
zero-edit `.pth` startup file and only activates on per-tensor `sm_70` devices;
everything else passes straight through to stock PyTorch/CUDA.

## Features

| Path | Mechanism |
| --- | --- |
| **Virtual BF16** | BF16 unpacked on the INT32 ALU, computed as FP16 `HMMA.884`, accumulated in FP32; handles BF16 dynamic range without overflow |
| **FP8 (`E4M3FN` / `E5M2`)** | Exhaustive bit-parity quant/dequant + per-tensor, row/col-wise, and `1×128`/`128×128` block-scaled GEMM |
| **NVFP4 (`E2M1` + `1×16 E4M3FN`)** | Group-scaled 4-bit GEMM with `SWIZZLE_32_4_4`, wide-M and narrow-M decode kernels |
| **FlashAttention SDPA** | BF16/FP16 forward + recomputation backward, `D ∈ {64, 96, 128}`, causal/non-causal, GQA/MQA |
| **Training / QLoRA** | Zero-copy quantized base weights with trainable Virtual-BF16 LoRA adapters, no `GradScaler` |
| **Zero-edit integration** | `.pth` lazy hook for `torch`, `comfy-kitchen` (`TensorCoreFP8Layout` / `TensorCoreNVFP4Layout`), and ComfyUI model management |

## Build & Install

Requirements:

- NVIDIA Tesla V100 (`sm_70`) for the accelerated paths
- CUDA 12.x toolkit (12.6 / 12.8 / 12.9; CUDA 13.x drops `sm_70`)
- Python ≥ 3.10, PyTorch ≥ 2.6

```bash
python -m pip install -e .
```

`setup.py` locates the CUDA 12.x toolkit, compiles SASS-only for
`compute_70/sm_70`, and installs `volta_native.pth` into site-packages so the
extension activates lazily whenever `torch` is imported.

## Usage

Usually nothing is needed — just import `torch` / `comfy_kitchen` as normal.

```python
import torch
import volta_native

# Dispatches through volta-native on sm_70, passes through elsewhere
y = torch.mm(a, b)

print(volta_native.get_stats())   # dispatch / passthrough telemetry
volta_native.disable()            # turn off runtime dispatch
volta_native.enable()             # turn it back on
volta_native.clear_caches()       # release scratch workspaces & scale caches
```

Environment flags (read by the `.pth` hook):

| Variable | Effect |
| --- | --- |
| `VOLTA_NATIVE_DISABLE=1` | Fully disable the runtime |
| `VOLTA_NATIVE_STRICT=1` | Fail instead of silently falling back |
| `VOLTA_NATIVE_LOG=1` | Log dispatch decisions |

## Verification

```bash
pytest -v tests/                              # numerical + integration suites
python benchmarks/verify_sass.py              # SASS hard gates
python benchmarks/bench_gemm_roofline.py      # unified roofline + decode bench
```

Design invariants enforced by the SASS linter:

- Inner `K`-loops emit only `HMMA.884`; **0** `LDL`/`STL` spills.
- **0** `HFMA2`/`HMUL2`/`HADD2` inside GEMM/Attention loops (they share the
  `HMMA.884` pipe on GV100).
- Non-`sm_70` tensors/devices pass through to stock PyTorch; device capability
  is never spoofed.

## Benchmarks (V100-SXM2-16GB, latest pass)

- **FP8 GEMM:** up to **111.6 TFLOPS** (`4096×5120×13824`); `79.9 TFLOPS` at `4096³` (94% of stock FP16).
- **NVFP4 GEMM:** up to **104.1 TFLOPS**; `80.6 TFLOPS` at `4096³`.
- **Decode (CUDA graph, effective BW):** FP8 up to **814.7 GB/s**, NVFP4 up to **654.0 GB/s**, BF16 up to **877.4 GB/s**.
- **FP16 SDPA:** up to **16×** faster than PyTorch `MATH`, with 87.7–99.3% lower peak VRAM.

Full tables, methodology, and known gaps: [docs/benchmark_report.md](docs/benchmark_report.md).

## Layout

- `csrc/` — CUDA kernels (`virtual_bf16_gemm.cu`, `fp8_gemm.cu`, `nvfp4_gemm.cu`, `volta_flash_attn.cu`, quantizers, bindings)
- `volta_native/` — Python runtime, `.pth` hook, PyTorch / `comfy-kitchen` / ComfyUI patches, LoRA utilities
- `tests/` — accuracy, torture, integration, mixed-GPU, and training gates
- `benchmarks/` — benchmark drivers and the SASS verifier
- `docs/` — benchmark report and audit notes

## License

MIT — see [LICENSE](LICENSE).
