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

