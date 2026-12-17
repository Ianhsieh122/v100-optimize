# `volta-native` Benchmark & Verification Report

## Environment
- **Target GPU (`cuda:0`):** NVIDIA Tesla V100-SXM2-16GB (`sm_70`, Volta GV100, TCC mode, 300W TDP)
- **Mixed-GPU Host:** `cuda:0` & `cuda:1` Tesla V100-SXM2-16GB (`sm_70`), `cuda:2` NVIDIA GeForce RTX 3070 (`sm_86`)
- **Toolchain:** `nvcc` CUDA 12.9 (`-gencode=arch=compute_70,code=sm_70`, linked dynamically against PyTorch `cu126` runtime), Driver `561.17`, `torch==2.12.1+cu126`, Python `3.13.13` (`C:\venvs\volta-native`)

---

## Phase 1: Virtual BF16 (`HMMA.884.F32`)

### 1. Verification Gates
- **Unit & Torture Suite (`pytest -v tests/test_01_virtual_bf16.py`):** **21 / 21 PASSED** (`4.66s`)
  - Extreme dynamic range (`1e-25` to `1e12`), NN/NT/TN/TT layouts, unaligned shapes, `addmm`, `bmm`, `1e-18` autograd gradcheck, non-`sm_70` (`cuda:2` RTX 3070) & FP16/FP32 `.out` passthrough safety, and zero-edit `.pth` subprocess profiler verification.
- **SASS Compiler Linter (`benchmarks/verify_sass.py`):** **8 / 8 PASS** (exit code `0`)
  - `virtual_bf16_gemm_general_kernel` (4 instantiations): `HMMA.884=128 (in_loop=128)`, `LDL=0`, `STL=0`, `loop_HFMA2/HMUL2/HADD2=0`
  - `vbf16_128x128x32_2cta_nn`: `HMMA.884=512 (in_loop=512)`, `LDL=0`, `STL=0`, `loop_HFMA2/HMUL2/HADD2=0`
  - `vbf16_128x128x32_2cta_nt`: `HMMA.884=512 (in_loop=512)`, `LDL=0`, `STL=0`, `loop_HFMA2/HMUL2/HADD2=0`
  - `vbf16_256x128x32_1cta_nn`: `HMMA.884=512 (in_loop=512)`, `LDL=0`, `STL=0`, `loop_HFMA2/HMUL2/HADD2=0`
  - `vbf16_256x128x32_1cta_nt`: `HMMA.884=512 (in_loop=512)`, `LDL=0`, `STL=0`, `loop_HFMA2/HMUL2/HADD2=0`
- **Nsight Compute (`ncu`) Note:** Running `ncu.exe` on `cuda:0` returned `ERR_NVGPUCTRPERM` (hardware performance counter permission restricted on target device). Per-kernel timings were verified via `torch.profiler` (`vbf16_256x128x32_1cta_nt` = `1.959 ms`, `vbf16_256x128x32_1cta_nn` = `1.909 ms` on `4096³`).

### 2. GEMM Roofline (`benchmarks/bench_bf16_phase1.py`)

| Shape | Stock FP16 TC | Stock BF16 (SIMT FP32) | `volta-native` Virtual BF16 | Speedup vs Stock BF16 |
| --- | ---: | ---: | ---: | ---: |
| `4096×4096×4096 (NN)` | `92.25 TF` | `10.04 TF` | **`69.87 TF`** | **`6.96×`** |
| `4096×4096×4096 (NT)` | `87.38 TF` | `11.02 TF` | **`68.48 TF`** | **`6.21×`** |
| `8192×8192×8192 (NT)` | `91.14 TF` | `11.57 TF` | **`72.18 TF`** | **`6.24×`** |
| `DiT 4096×3072×3072` | `87.08 TF` | `10.01 TF` | **`63.87 TF`** | **`6.38×`** |
| `DiT 4096×12288×3072` | `85.28 TF` | `10.77 TF` | **`68.99 TF`** | **`6.40×`** |
| `DiT 16384×3072×3072` | `85.50 TF` | `11.02 TF` | **`68.34 TF`** | **`6.20×`** |
| `LLM 512×4096×4096` | `73.26 TF` | `8.53 TF` | **`41.53 TF`** | **`4.87×`** |
| `LLM 2048×4096×4096` | `77.49 TF` | `10.66 TF` | **`60.62 TF`** | **`5.68×`** |
| `LLM 2048×14336×4096` | `86.29 TF` | `10.44 TF` | **`68.38 TF`** | **`6.55×`** |

---

## Phase 2: Zero-`__hmul2` FP8 (`E4M3FN` & `E5M2`) GEMM + Quant/Dequant

### 1. Verification Gates
- **Unit, Bit-Parity & Integration Suite (`pytest -v tests/test_02_fp8.py tests/test_01_virtual_bf16.py`):** **90 / 90 PASSED** (`9.59s`, 69 Phase 2 tests + 21 Phase 1 regression tests)
  - Exhaustive all-256 bit-pattern parity (`E4M3FN` 254 finite + NaN, `E5M2` 248 finite + Inf/NaN, all subnormals) via `dequantize_per_tensor_fp8` and `torch._scaled_mm` against FP64 oracle (`max_abs_err = 0.0`).
  - Mixed `E4M3FN × E5M2` & `E5M2 × E4M3FN` scale folding (`2^8`), per-tensor, row/col-wise, `1×128 × 128×128` block scaling, `bf16`/`fp16`/`fp32` outputs, optional bias, NN/NT/TN/TT layouts, unaligned `(4097, 3073, 3071)` shapes.
  - `fp8_quant.cu` bit-for-bit parity vs `comfy-kitchen 0.2.40` CUDA formula, `TensorCoreFP8Layout` end-to-end dispatch via `volta_sm70` + `aten::_scaled_mm_v2`, `cuda:2` (RTX 3070 `sm_86`) passthrough safety, and zero-edit `.pth` subprocess profiler verification.
- **SASS Compiler Linter (`benchmarks/verify_sass.py`):** **24 / 24 PASS** (exit code `0`)
  - All Phase 2 (`fp8_256x128x64_1cta_nt`, `fp8_128x128x64_2cta_nt`, `fp8_gmem_unpack_256x128x32_1cta_nt`, `fp8_gmem_unpack_128x128x32_2cta_nt`, `fp8_block128_128x128x64_1cta_nt`, `fp8_gemm_general_kernel` across all 4 `E4M3/E5M2` instantiations) + Phase 1 kernels: `HMMA.884` in loop (`128`–`1024`), `LDL=0`, `STL=0`, `loop_HFMA2/HMUL2/HADD2=0`.

### 2. GEMM Roofline (`benchmarks/bench_fp8_phase2.py`)

| Shape | Stock FP16 TC | `comfy-kitchen` Eager | `volta-native` E4M3FN | `volta-native` E5M2 | Speedup (E4M3 vs Eager) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `4096×4096×4096 (PT)` | `85.00 TF` | `64.40 TF` | **`82.49 TF`** | **`86.82 TF`** | **`1.28×`** |
| `4096×4096×4096 (RW)` | `87.32 TF` | `64.31 TF` | **`82.29 TF`** | **`87.10 TF`** | **`1.28×`** |
| `4096×4096×4096 (Blk128)` | `87.44 TF` | `64.37 TF` | `46.91 TF` | **`73.91 TF`** | `0.73×` |
| `8192×8192×8192 (PT)` | `89.06 TF` | `81.19 TF` | **`95.68 TF`** | **`95.25 TF`** | **`1.18×`** |
| `DiT 4096×3072×3072` | `87.99 TF` | `59.78 TF` | **`82.87 TF`** | **`85.02 TF`** | **`1.39×`** |
| `DiT 4096×12288×3072` | `83.22 TF` | `71.97 TF` | **`86.36 TF`** | **`88.74 TF`** | **`1.20×`** |
| `DiT 16384×3072×3072` | `83.72 TF` | `69.84 TF` | **`87.26 TF`** | **`86.93 TF`** | **`1.25×`** |
| `LLM 512×4096×4096` | `73.91 TF` | `32.83 TF` | **`71.39 TF`** | **`64.53 TF`** | **`2.17×`** |
| `LLM 2048×4096×4096` | `77.49 TF` | `59.07 TF` | **`77.23 TF`** | **`75.66 TF`** | **`1.31×`** |
| `LLM 2048×14336×4096` | `85.72 TF` | `64.23 TF` | **`84.19 TF`** | **`87.25 TF`** | **`1.31×`** |

---

## Phase 3: NVFP4 (E2M1 + 1×16 E4M3FN + FP32 Scale) GEMM + Quant/Dequant

### 1. Verification Gates

- **SASS Linter Gate (`benchmarks/verify_sass.py`)**: **`34 / 34 PASS`** across all Phase 1 (`virtual_bf16`), Phase 2 (`fp8`), and Phase 3 (`nvfp4`) kernels (`HMMA.884` in loop, `LDL=0`, `STL=0`, `loop_HFMA2/HMUL2/HADD2=0`).
- **Correctness & Integration Gate (`pytest -v tests/test_03_nvfp4.py tests/test_02_fp8.py tests/test_01_virtual_bf16.py`)**: **`144 / 144 PASSED`** in `13.24s` (including all 16 E2M1 codes × E4M3FN scales, `hi_first=True/False`, `SWIZZLE_32_4_4` parity, `comfy-kitchen` `TensorCoreNVFP4Layout` E2E, `F.scaled_mm` / `_scaled_mm_v2`, `cuda:2` RTX 3070 passthrough, and zero-edit `.pth` subprocess).

### 2. Wide-M NVFP4 GEMM Roofline (`benchmarks/bench_nvfp4_phase3.py`)

| Shape | Stock FP16 TC | `comfy-kitchen` Eager | `volta-native` NVFP4 | vs Eager |
| --- | ---: | ---: | ---: | ---: |
| `4096×4096×4096` | `88.53 TF` | `50.74 TF` | **`57.28 TF`** | **`1.13×`** |
| `8192×8192×8192` | `89.04 TF` | `69.80 TF` | `62.42 TF` | `0.89×` |
| `DiT 4096×3072×3072` | `90.09 TF` | `45.92 TF` | **`51.46 TF`** | **`1.12×`** |
| `DiT 4096×12288×3072` | `86.16 TF` | `59.85 TF` | `56.81 TF` | `0.95×` |
| `DiT 16384×3072×3072` | `85.00 TF` | `56.91 TF` | **`57.10 TF`** | **`1.00×`** |
| `LLM 512×4096×4096` | `76.26 TF` | `19.20 TF` | **`37.04 TF`** | **`1.93×`** |
| `LLM 2048×4096×4096` | `79.42 TF` | `40.09 TF` | **`52.18 TF`** | **`1.30×`** |
| `LLM 2048×14336×4096` | `86.26 TF` | `49.41 TF` | **`57.04 TF`** | **`1.15×`** |

### 3. Narrow-M NVFP4 Decode Bandwidth (`benchmarks/bench_nvfp4_phase3.py`)

| Shape | Stock FP16 | `volta-native` NVFP4 | `comfy-kitchen` Eager | NVFP4 Effective BW | vs FP16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1×4096×4096` | `55.3 us` | `94.2 us` | `677.9 us` | `100.2 GB/s` | `0.59×` |
| `4×4096×4096` | `56.3 us` | `94.2 us` | `679.9 us` | `100.2 GB/s` | `0.60×` |
| `8×4096×4096` | `56.3 us` | `94.2 us` | `681.0 us` | `100.2 GB/s` | `0.60×` |
| `16×4096×4096` | `57.3 us` | `95.2 us` | `679.9 us` | `99.1 GB/s` | `0.60×` |
| `32×4096×4096` | `65.5 us` | `96.3 us` | `689.2 us` | `98.0 GB/s` | `0.68×` |
| `1×14336×4096` | `175.1 us` | `191.5 us` | `2001.9 us` | `172.5 GB/s` | `0.91×` |
| `8×14336×4096` | `172.0 us` | `192.5 us` | `1998.8 us` | `171.6 GB/s` | `0.89×` |
| `16×14336×4096` | `176.1 us` | `195.6 us` | `2002.9 us` | `168.9 GB/s` | `0.90×` |
| `1×5120×17408` | `237.6 us` | **`232.4 us`** | `2946.0 us` | `215.7 GB/s` | **`1.02×`** |
| `8×5120×17408` | `313.3 us` | **`233.5 us`** | `3025.9 us` | `214.7 GB/s` | **`1.34×`** |
| `16×3072×12288` | `122.9 us` | `145.4 us` | `1348.6 us` | `146.0 GB/s` | `0.85×` |

> [!NOTE]
> **3-Iteration Optimization Cap & GV100 Hardware Bottleneck:** After reaching the 3-iteration optimization cap, Wide-M (`57.28–62.42 TF`) and Narrow-M (`98.0–215.7 GB/s`) remain below the `75 TF` / `500 GB/s` stretch targets due to GV100's 16-wide `F2F.F16.F32` XU-pipe bottleneck and `9200`-instruction nibble-unpack + `SWIZZLE_32_4_4` issue-slot overhead in the GMEM→SMEM path (and 25% occupancy at `128` regs in the `64×64` split-K decode path).


---

## Phase 4: BF16-Safe Volta `sm_70` FlashAttention SDPA (Forward + Backward)

### 1. Verification Gates
- **SASS Linter Gate (`benchmarks/verify_sass.py`):** **`70 / 70 PASS`** across all Phase 1–4 kernels (`36` Phase 4 instantiations: `volta_flash_attn_fwd_kernel`, `volta_flash_attn_bwd_dq_kernel`, `volta_flash_attn_bwd_dkv_kernel` across `D ∈ {64, 96, 128}`, `BF16`/`FP16`, causal/non-causal; `HMMA.884` in loop, `LDL=0`, `STL=0`, `loop_HFMA2/HMUL2/HADD2=0`).
- **Shared Memory Budget (`ptxas`):** Forward `18.0–34.0 KB`, Backward `dQ` `27.0–42.5 KB`, Backward `dK/dV` `27.3–34.3 KB` (all `<= 48 KB` per CTA for 2 CTAs/SM occupancy on `sm_70`).
- **Correctness, Outlier, Autograd & Integration Suite (`pytest -v tests/test_04_flash_attn.py tests/test_03_nvfp4.py tests/test_02_fp8.py tests/test_01_virtual_bf16.py`):** **`219 / 219 PASSED`** in `16.94s` (`75` Phase 4 tests + `144` Phase 1–3 regression tests):
  - Forward parity (`BF16` & `FP16`, `head_dim ∈ {64, 96, 128}`, causal & non-causal, `seqlen ∈ {127, 512, 2048, 4096, 8192}`, cross-attention `Sq != Skv`, `[B, S, H, D].transpose(1, 2)` strides, GQA/MQA `32:8` and `8:1`).
  - BF16 extreme outlier test (`max|Q|=500.0`, `max|K|=500.0` where naive FP16 `Q@K^T` overflows to `Inf`/`NaN`): **0 NaNs, 0 Infs**, `cos_sim >= 0.999` vs FP32 reference.
  - Recomputation backward gradcheck (`dQ`, `dK`, `dV` vs FP32 reference across `D ∈ {64, 96, 128}`, causal/non-causal, unaligned `seqlen=127`, GQA, and `1e-12` small BF16 gradients with zero underflow).
  - `cuda:2` (RTX 3070 `sm_86`) mixed-GPU passthrough safety (`sdpa_calls=0`, `fallback_calls=0`), `VOLTA_NATIVE_STRICT=1` / `VOLTA_NATIVE_DISABLE=1` enforcement, and zero-edit `.pth` subprocess `torch.profiler` verification.

### 2. SDPA Latency, Throughput & Peak VRAM (`benchmarks/bench_sdpa.py`, `D=128`)

| Dtype | Causal | Shape (`B×H×S×D`) | `volta-native` Latency | `volta-native` TFLOPS | PyTorch `MATH` Latency | Speedup | `volta-native` Peak VRAM | PyTorch `MATH` Peak VRAM | VRAM Reduction |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BF16` | `False` | `1×16×1024×128` | `0.63 ms` | `13.6 TF` | `1.60 ms` | `2.54×` | `16.1 MB` | `196.1 MB` | **`91.8%`** |
| `BF16` | `False` | `1×16×2048×128` | `2.32 ms` | `14.8 TF` | `5.41 ms` | `2.33×` | `40.2 MB` | `672.2 MB` | **`94.0%`** |
| `BF16` | `False` | `1×16×4096×128` | `7.11 ms` | `19.3 TF` | `20.06 ms` | `2.82×` | `72.4 MB` | `2488.2 MB` | **`97.1%`** |
| `BF16` | `False` | `1×16×8192×128` | `26.38 ms` | `20.8 TF` | `90.17 ms` | **`3.42×`** | `136.6 MB` | `9576.3 MB` | **`98.6%`** |
| `BF16` | `False` | `1×4×16384×128` | `29.00 ms` | `19.0 TF` | `102.55 ms` | **`3.54×`** | `72.4 MB` | `9400.2 MB` | **`99.2%`** |
| `BF16` | `False` | `1×16×16384×128` | `108.76 ms` | `20.2 TF` | `OOM` | `N/A (OOM)` | `265.1 MB` | `OOM` | `N/A` |
| `BF16` | `True` | `1×16×1024×128` | `0.44 ms` | `9.8 TF` | `1.78 ms` | **`4.07×`** | `24.2 MB` | `200.1 MB` | **`87.9%`** |
| `BF16` | `True` | `1×16×2048×128` | `1.14 ms` | `15.1 TF` | `6.31 ms` | **`5.54×`** | `40.2 MB` | `688.2 MB` | **`94.2%`** |
| `BF16` | `True` | `1×16×4096×128` | `3.69 ms` | `18.6 TF` | `24.09 ms` | **`6.53×`** | `72.4 MB` | `2552.2 MB` | **`97.2%`** |
| `BF16` | `True` | `1×16×8192×128` | `13.11 ms` | `21.0 TF` | `106.34 ms` | **`8.11×`** | `136.6 MB` | `9832.3 MB` | **`98.6%`** |
| `BF16` | `True` | `1×4×16384×128` | `15.26 ms` | `18.0 TF` | `123.02 ms` | **`8.06×`** | `72.4 MB` | `10424.2 MB` | **`99.3%`** |
| `BF16` | `True` | `1×16×16384×128` | `48.94 ms` | `22.5 TF` | `OOM` | `N/A (OOM)` | `265.1 MB` | `OOM` | `N/A` |
| `FP16` | `False` | `1×16×1024×128` | `0.31 ms` | `27.8 TF` | `1.58 ms` | **`5.11×`** | `24.2 MB` | `196.1 MB` | **`87.7%`** |
| `FP16` | `False` | `1×16×2048×128` | `1.07 ms` | `32.2 TF` | `5.25 ms` | **`4.92×`** | `40.2 MB` | `672.2 MB` | **`94.0%`** |
| `FP16` | `False` | `1×16×4096×128` | `3.58 ms` | `38.3 TF` | `20.30 ms` | **`5.66×`** | `72.4 MB` | `2488.2 MB` | **`97.1%`** |
| `FP16` | `False` | `1×16×8192×128` | `13.23 ms` | `41.5 TF` | `89.36 ms` | **`6.75×`** | `136.6 MB` | `9576.3 MB` | **`98.6%`** |
| `FP16` | `False` | `1×4×16384×128` | `14.08 ms` | `39.0 TF` | `102.72 ms` | **`7.29×`** | `72.4 MB` | `9400.2 MB` | **`99.2%`** |
| `FP16` | `False` | `1×16×16384×128` | `52.41 ms` | `42.0 TF` | `OOM` | `N/A (OOM)` | `265.1 MB` | `OOM` | `N/A` |
| `FP16` | `True` | `1×16×1024×128` | `0.23 ms` | `18.7 TF` | `1.79 ms` | **`7.79×`** | `24.2 MB` | `200.1 MB` | **`87.9%`** |
| `FP16` | `True` | `1×16×2048×128` | `0.61 ms` | `28.2 TF` | `6.32 ms` | **`10.37×`** | `40.2 MB` | `688.2 MB` | **`94.2%`** |
| `FP16` | `True` | `1×16×4096×128` | `1.98 ms` | `34.7 TF` | `24.16 ms` | **`12.18×`** | `72.4 MB` | `2552.2 MB` | **`97.2%`** |
| `FP16` | `True` | `1×16×8192×128` | `7.14 ms` | `38.5 TF` | `105.97 ms` | **`14.85×`** | `136.6 MB` | `9832.3 MB` | **`98.6%`** |
| `FP16` | `True` | `1×4×16384×128` | `7.61 ms` | `36.1 TF` | `121.75 ms` | **`16.00×`** | `72.4 MB` | `10424.2 MB` | **`99.3%`** |
| `FP16` | `True` | `1×16×16384×128` | `27.14 ms` | `40.5 TF` | `OOM` | `N/A (OOM)` | `265.1 MB` | `OOM` | `N/A` |

> [!NOTE]
> **3-Iteration Optimization Cap Note:** After 3 optimization iterations (`Bc=32` + separate `K`/`V` SMEM + fused `dt` `P@V` accumulation for BF16 `D=128`), `FP16` achieves **`5.66×–16.00×`** (`34.7–42.0 TF`) and `BF16` achieves **`3.42×–8.11×`** at `S=8192–16384` and **`6.53×`** (`causal=True`) at `S=4096`, while `BF16 causal=False` at `S=4096` reaches **`2.82×`** (`7.11 ms` vs `20.06 ms`, due to per-tile `E_max` reduction barriers and `bf16x2_to_shifted_fp16x2` ALU conversion). Peak VRAM is reduced by **`87.7%–99.3%`** across all configurations (and `1×16×16384×128` runs in `265.1 MB` where PyTorch `MATH` OOMs on 16 GB V100).


---

## Phase 5A: Zero-Edit Integration, `comfy-kitchen` DiT E2E, Mixed-GPU Safety & Training/QLoRA

### 1. Zero-Edit `.pth` Hook & Mixed-GPU Safety (`tests/test_05`, `tests/test_07`)
- **`.pth` Startup Overhead (`torch` not imported):** `0.00 ms` direct `_pth_hook` import (`< 5 ms` target, `torch` and `volta_native._C` stay unloaded).
- **Environment Flags:** `VOLTA_NATIVE_DISABLE=1`, `VOLTA_NATIVE_STRICT=1`, and `VOLTA_NATIVE_LOG=1` verified in fresh subprocesses that never import `volta_native`.
- **Import Order Independence:** Both `import torch; import comfy_kitchen` and `import comfy_kitchen; import torch` activate `volta_sm70` cleanly.
- **Mixed-GPU Isolation (`cuda:2` RTX 3070 `sm_86`):** Interleaved `cuda:0` + `cuda:2` streams and standalone `cuda:2` BF16/FP8/NVFP4/SDPA calls pass straight through to stock PyTorch/CUDA with **0** `volta-native` compute calls leaked from `cuda:2` and truthful `get_device_capability()` (`(7, 0)` on `cuda:0`, `(8, 6)` on `cuda:2`).

### 2. 4-Block Diffusion Transformer (`DiT`) E2E via `comfy-kitchen` (`tests/test_06`, `B=1, Seq=4096, D=3072, H=24, SwiGLU=8192`)

| Layout | `volta_sm70` Active | Eager Fallbacks | Cos Sim vs FP32 | `volta-native` Latency | Stock `ck_eager` + `MATH` Latency | Speedup | `volta-native` Peak VRAM | Stock Peak VRAM | VRAM Saved |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TensorCoreFP8Layout` | `True` | `0` | `1.00000` | **`87.99 ms`** | `499.55 ms` | **`5.68×`** | **`1416.3 MB`** | `4736.4 MB` | **`70.1%`** |
| `TensorCoreNVFP4Layout` | `True` | `0` | `1.00000` | **`110.95 ms`** | `563.08 ms` | **`5.08×`** | **`1228.8 MB`** | `4548.9 MB` | **`73.0%`** |

### 3. Training & QLoRA Fine-Tuning Gate (`tests/test_08`, NO `GradScaler`)
- **6-Layer Virtual BF16 Full Training (`D=1024, Seq=512`, 50 AdamW steps, no `GradScaler`):**
  - FP32 baseline: `0.10258 -> 0.03303` | Virtual BF16: `0.10254 -> 0.03320` (**`0.52%`** relative difference, `<= 2%` target; 0 NaNs/Infs; monotonic 5-step window drop).
- **QLoRA Fine-Tuning (`VoltaLoRALinear`, frozen FP8/NVFP4 base + trainable Virtual-BF16 LoRA `rank=16`, FLUX/DiT scale `B=8, Seq=512, D=3072, mlp=12288`, 50 AdamW steps, no `GradScaler`):**

| Quant Mode | Base Weight VRAM Ratio | Loss Convergence (50 steps) | `volta-native` Step Time | Stock V100 Fallback Step Time | Speedup vs Stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fp8` (`E4M3FN`) | **`0.500×`** | `0.03149 -> 0.01031` | **`105.53 ms`** | `388.59 ms` | **`3.68×`** |
| `nvfp4` (`E2M1`) | **`0.281×`** | `0.03149 -> 0.01038` | **`116.98 ms`** | `390.86 ms` | **`3.34×`** |

> [!NOTE]
> Rank-16 LoRA adapter `mm` calls (`16 × 4096 × 3072` / `4096 × 16 × 3072`) currently route through the general Virtual BF16 GEMM path; adding a dedicated skinny-`M`/`N` (`<= 32`) Virtual BF16 kernel in a future optimization pass would further accelerate small-batch QLoRA steps.

---

## Suite E: Unified GEMM Roofline (`benchmarks/bench_gemm_roofline.py`, `cuda:0` V100-SXM2-16GB)

> [!NOTE]
> Updated after the VRAM Speed & Efficiency optimization pass (fast-path BF16 bias epilogue, BF16/FP8/NVFP4 warp-decode kernels, per-stream persistent scratch workspaces, version-safe BF16 weight-scale cache, zero-copy QLoRA backward, inference-only FlashAttention `LSE` skip, fused FP8→FP8 output epilogue, and fixed post-setup Peak VRAM accounting).

### Square Reference Shape
| Shape (`M×N×K`) | Stock FP16 TC | Stock BF16 (SIMT) | `volta-native` BF16 | `volta-native` FP8 | `volta-native` NVFP4 | BF16 Speedup | FP8 % FP16 | Peak VRAM (BF16 / FP8 / NVFP4 MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×4096×4096` | 1.619 ms (84.9 TF) | 11.922 ms (11.5 TF) | **1.955 ms (70.3 TF)** | **1.719 ms (79.9 TF)** | **1.706 ms (80.6 TF)** | **6.10×** | 94.2% | 105.2 / 73.2 / 59.2 |

### Diffusion Shapes (FLUX / Wan / DiT)
| Shape (`M×N×K`) | Stock FP16 TC | Stock BF16 (SIMT) | `volta-native` BF16 | `volta-native` FP8 | `volta-native` NVFP4 | BF16 Speedup | FP8 % FP16 | Peak VRAM (BF16 / FP8 / NVFP4 MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024×3072×3072` | 0.278 ms (69.6 TF) | 2.002 ms (9.7 TF) | **0.434 ms (44.5 TF)** | **0.376 ms (51.4 TF)** | **0.396 ms (48.8 TF)** | **4.61×** | 73.8% | 39.2 / 27.2 / 21.9 |
| `1024×12288×3072` | 0.850 ms (91.0 TF) | 7.690 ms (10.1 TF) | **1.064 ms (72.7 TF)** | **0.963 ms (80.3 TF)** | **1.010 ms (76.6 TF)** | **7.23×** | 88.3% | 111.3 / 72.3 / 55.2 |
| `1024×3072×12288` | 0.859 ms (90.0 TF) | 8.260 ms (9.4 TF) | **1.566 ms (49.4 TF)** | **1.239 ms (62.4 TF)** | **1.357 ms (57.0 TF)** | **5.28×** | 69.3% | 111.3 / 63.3 / 42.3 |
| `1024×5120×13824` | 1.525 ms (95.1 TF) | 12.724 ms (11.4 TF) | **1.980 ms (73.2 TF)** | **1.419 ms (102.1 TF)** | **1.411 ms (102.7 TF)** | **6.43×** | 107.4% | 183.3 / 101.3 / 65.8 |
| `4096×3072×3072` | 0.849 ms (91.1 TF) | 7.471 ms (10.3 TF) | **1.086 ms (71.2 TF)** | **0.959 ms (80.6 TF)** | **1.011 ms (76.5 TF)** | **6.88×** | 88.5% | 75.4 / 54.4 / 45.2 |
| `4096×12288×3072` | 3.601 ms (85.9 TF) | 27.623 ms (11.2 TF) | **4.414 ms (70.1 TF)** | **3.454 ms (89.5 TF)** | **3.183 ms (97.2 TF)** | **6.26×** | 104.3% | 201.5 / 153.5 / 132.5 |
| `4096×3072×12288` | 3.633 ms (85.1 TF) | 28.810 ms (10.7 TF) | **4.388 ms (70.5 TF)** | **3.326 ms (93.0 TF)** | **3.719 ms (83.1 TF)** | **6.57×** | 109.2% | 201.5 / 117.5 / 80.7 |
| `4096×5120×13824` | 6.615 ms (87.7 TF) | 52.958 ms (10.9 TF) | **8.231 ms (70.4 TF)** | **5.194 ms (111.6 TF)** | **5.567 ms (104.1 TF)** | **6.43×** | 127.4% | 293.5 / 171.5 / 117.9 |
| `16384×3072×3072` | 3.653 ms (84.7 TF) | 27.080 ms (11.4 TF) | **4.497 ms (68.8 TF)** | **3.358 ms (92.1 TF)** | **3.188 ms (97.0 TF)** | **6.02×** | 108.8% | 219.5 / 162.5 / 137.6 |
| `16384×12288×3072` | 14.428 ms (85.7 TF) | 110.015 ms (11.2 TF) | **17.544 ms (70.5 TF)** | **12.195 ms (101.4 TF)** | **12.326 ms (100.4 TF)** | **6.27×** | 118.3% | 561.6 / 477.6 / 440.9 |
| `16384×3072×12288` | 14.097 ms (87.7 TF) | 107.666 ms (11.5 TF) | **26.739 ms (46.3 TF)** | **11.378 ms (108.7 TF)** | **12.276 ms (100.8 TF)** | **4.03×** | 123.9% | 561.7 / 333.7 / 233.9 |
| `16384×5120×13824` | 27.325 ms (84.9 TF) | 204.043 ms (11.4 TF) | **40.036 ms (57.9 TF)** | **20.866 ms (111.2 TF)** | **22.568 ms (102.8 TF)** | **5.10×** | 131.0% | 737.7 / 453.7 / 329.2 |

### LLM Prefill & Decode Shapes
| Shape (`M×N×K`) | Stock FP16 TC | Stock BF16 (SIMT) | `volta-native` BF16 | `volta-native` FP8 | `volta-native` NVFP4 | BF16 Speedup | FP8 % FP16 | Peak VRAM (BF16 / FP8 / NVFP4 MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1×4096×4096` | 0.055 ms (0.6 TF) | 0.055 ms (0.6 TF) | **0.052 ms (0.6 TF)** | **0.036 ms (0.9 TF)** | **0.087 ms (0.4 TF)** | **1.06×** | 154.3% | 41.7 / 25.7 / 20.9 |
| `1×14336×4096` | 0.174 ms (0.7 TF) | 0.153 ms (0.8 TF) | **0.146 ms (0.8 TF)** | **0.084 ms (1.4 TF)** | **0.125 ms (0.9 TF)** | **1.04×** | 207.3% | 122.7 / 66.7 / 42.7 |
| `1×5120×17408` | 0.239 ms (0.7 TF) | 0.238 ms (0.8 TF) | **0.215 ms (0.8 TF)** | **0.123 ms (1.5 TF)** | **0.167 ms (1.1 TF)** | **1.10×** | 194.2% | 180.7 / 96.7 / 58.9 |
| `8×4096×4096` | 0.057 ms (4.7 TF) | 0.627 ms (0.4 TF) | **0.074 ms (3.6 TF)** | **0.077 ms (3.5 TF)** | **0.086 ms (3.1 TF)** | **8.50×** | 74.7% | 42.8 / 26.8 / 19.9 |
| `8×14336×4096` | 0.173 ms (5.4 TF) | 0.814 ms (1.2 TF) | **0.188 ms (5.0 TF)** | **0.212 ms (4.4 TF)** | **0.126 ms (7.5 TF)** | **4.32×** | 81.6% | 123.0 / 66.9 / 42.7 |
| `8×5120×17408` | 0.309 ms (4.6 TF) | 2.641 ms (0.5 TF) | **0.294 ms (4.9 TF)** | **0.299 ms (4.8 TF)** | **0.166 ms (8.6 TF)** | **8.99×** | 103.4% | 181.0 / 96.9 / 58.9 |
| `32×4096×4096` | 0.066 ms (16.4 TF) | 0.627 ms (1.7 TF) | **0.233 ms (4.6 TF)** | **0.238 ms (4.5 TF)** | **0.085 ms (12.6 TF)** | **2.68×** | 27.6% | 43.2 / 27.1 / 24.0 |
| `32×14336×4096` | 0.176 ms (21.3 TF) | 0.815 ms (4.6 TF) | **0.653 ms (5.8 TF)** | **0.773 ms (4.9 TF)** | **0.163 ms (23.1 TF)** | **1.25×** | 22.8% | 125.8 / 69.7 / 45.2 |
| `32×5120×17408` | 0.308 ms (18.5 TF) | 2.642 ms (2.2 TF) | **0.991 ms (5.8 TF)** | **1.108 ms (5.1 TF)** | **0.186 ms (30.6 TF)** | **2.67×** | 27.8% | 184.1 / 99.5 / 61.2 |
| `512×4096×4096` | 0.225 ms (76.3 TF) | 1.849 ms (9.3 TF) | **0.336 ms (51.2 TF)** | **0.238 ms (72.3 TF)** | **0.289 ms (59.5 TF)** | **5.51×** | 94.8% | 52.7 / 34.7 / 26.9 |
| `512×14336×4096` | 0.664 ms (90.6 TF) | 5.633 ms (10.7 TF) | **0.823 ms (73.0 TF)** | **0.699 ms (86.0 TF)** | **0.771 ms (78.0 TF)** | **6.84×** | 94.9% | 142.8 / 84.8 / 59.5 |
| `512×5120×17408` | 0.952 ms (95.8 TF) | 8.569 ms (10.7 TF) | **1.204 ms (75.8 TF)** | **0.899 ms (101.5 TF)** | **1.063 ms (85.9 TF)** | **7.12×** | 105.9% | 205.9 / 112.4 / 70.5 |
| `2048×4096×4096` | 0.871 ms (78.9 TF) | 6.319 ms (10.9 TF) | **1.074 ms (64.0 TF)** | **0.788 ms (87.2 TF)** | **0.847 ms (81.1 TF)** | **5.88×** | 110.5% | 76.9 / 52.9 / 42.4 |
| `2048×14336×4096` | 2.698 ms (89.1 TF) | 22.576 ms (10.7 TF) | **3.434 ms (70.0 TF)** | **2.666 ms (90.2 TF)** | **2.536 ms (94.8 TF)** | **6.57×** | 101.2% | 197.0 / 133.0 / 105.0 |
| `2048×5120×17408` | 4.141 ms (88.2 TF) | 32.096 ms (11.4 TF) | **5.237 ms (69.7 TF)** | **3.560 ms (102.5 TF)** | **3.541 ms (103.1 TF)** | **6.13×** | 116.3% | 271.1 / 153.1 / 100.0 |

### VRAM Speed, Decode Bandwidth & Bias Fast-Path Summary (`cuda:0`)

| Benchmark | Before | After | Gain / Effective HBM2 BW |
| --- | ---: | ---: | ---: |
| **BF16 `F.linear(..., bias=True)` `4096×4096×4096`** | `~13.0 TF` | **`65.5 TF`** | **`~5.0×`** (matches no-bias `63.5 TF`) |
| **BF16 `F.linear(..., bias=True)` `4096×3072×3072`** | `~13.0 TF` | **`67.8 TF`** | **`~5.2×`** |
| **BF16 `F.linear(..., bias=True)` `4096×12288×3072`** | `~13.0 TF` | **`70.0 TF`** | **`~5.4×`** |
| **BF16 `1×4096×4096` decode (GPU-only / CUDA Graph)** | `648 µs` (`52 GB/s`) | **`41.5 µs`** | **`15.6×`** (**`809.4 GB/s`**, 92% HBM2 read peak) |
| **BF16 `1×5120×17408` decode (GPU-only / CUDA Graph)** | `2715 µs` (`66 GB/s`) | **`203.2 µs`** | **`13.4×`** (**`877.4 GB/s`**, 99.8% HBM2 read peak) |
| **FP8 `1×4096×4096` decode (GPU-only / CUDA Graph)** | `377 µs` (`45 GB/s`) | **`24.9 µs`** | **`15.1×`** (**`673.1 GB/s`**) |
| **FP8 `1×5120×17408` decode (GPU-only / CUDA Graph)** | `1675 µs` (`53 GB/s`) | **`109.4 µs`** | **`15.3×`** (**`814.7 GB/s`**) |
| **NVFP4 `1×4096×4096` decode (GPU-only / CUDA Graph)** | `39 µs` (`240 GB/s`) | **`19.7 µs`** | **`2.0×`** (**`479.8 GB/s`**) |
| **NVFP4 `1×5120×17408` decode (GPU-only / CUDA Graph)** | `149 µs` (`337 GB/s`) | **`76.7 µs`** | **`1.94×`** (**`654.0 GB/s`**, beats `500 GB/s` spec) |
| **QLoRA FP8 50-step training (`test_08`)** | `105.53 ms` (2× weight copy) | **`104.33 ms`** (`0` dequant) | **`3.70×`** vs stock, **0** full-weight BF16 temp |
| **QLoRA NVFP4 50-step training (`test_08`)** | `116.98 ms` (3.6× weight copy) | **`107.17 ms`** (`0` dequant) | **`3.63×`** vs stock (**−8.4%** step), **0** full-weight BF16 temp |

### Windows Runtime & Dual-V100 Memory Best Practices
- **Allocator fragmentation tuning (Windows):** Set `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128` to minimize caching-allocator fragmentation and transient OOM spikes.
- **Avoid PCIe Gen 2 ×1 offload cliff:** On hosts where SXM2 V100s run over PCIe Gen 2 ×1 (~0.4 GB/s host↔GPU), keep models quantized (FP8 `0.5×` / NVFP4 `0.28×`) and shard >16 GB models across both V100s (`cuda:0` + `cuda:1` = 32 GB HBM2) rather than offloading layers to system RAM.
- **Cache cleanup:** Call `volta_native.clear_caches()` anytime you want to release per-stream scratch workspaces and cached BF16 weight scales.

---

## Unified Suite A–E Verification Checklist (VRAM Speed & Efficiency Pass Complete)

| Suite | Scope | Status | Evidence |
| --- | --- | --- | --- |
| **Suite A** | Numerical Accuracy & Torture (`tests/test_01..04`) | **PASS** | `226 / 226 PASSED` (incl. BF16 bias fast-path, scale-cache invalidation, decode, FP8 NN, NVFP4 `bwd_dx`, FlashAttention fwd+infer+bwd) |
| **Suite B** | Zero-Edit `.pth`, `comfy-kitchen` DiT E2E, Mixed-GPU (`tests/test_05..07`, `test_09`) | **PASS** | `19 / 19 PASSED` |
| **Suite C** | SASS Compiler Linter (`benchmarks/verify_sass.py`) | **PASS** | All Tensor Core GEMM/Attention/NN/`bwd_dx` & Decode kernels pass (`0 LDL`, `0 STL`, `0` inner-loop `HFMA2/HMUL2/HADD2`) |
| **Suite D** | Training & Zero-Copy QLoRA (`tests/test_08`) | **PASS** | `5 / 5 PASSED` (FP8 `3.70×` / NVFP4 `3.63×`, `fp8_dequant_calls=0`, `nvfp4_dequant_calls=0`) |
| **Suite E** | Unified Roofline, Bias & Decode Benchmarks | **PASS** | Up to `111.6 TF` FP8, `104.1 TF` NVFP4, `75.8 TF` BF16, `877.4 GB/s` BF16 decode, `814.7 GB/s` FP8 decode, `654.0 GB/s` NVFP4 decode |

> [!NOTE]
> **Phase 5B & Phase 6 Deferred:** Experimental Dual-Engine `HMMA.884 + IDP4A` NVFP4 (`nvfp4_dual_engine.cu`) and `cublasLt` proxy (`csrc/cublaslt_proxy/`) are intentionally not started yet per Phase 5A stop gate.
