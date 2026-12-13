# MISSION BRIEF: Build & Verify `volta-native` — Zero-Edit BF16, FP8, NVFP4 & FlashAttention Compute Runtime for NVIDIA Tesla V100 (`sm_70`)

## [ENVIRONMENT & SCOPE]
- **Target Hardware:** NVIDIA Tesla V100 (`sm_70`, Volta GV100, 640 1st-gen Tensor Cores, 125.3 TFLOPS SXM2 / 112 TFLOPS PCIe FP16 Tensor Core peak, ~62.7 TOPS SXM2 / ~56 TOPS PCIe `IDP4A` INT8 CUDA Core peak, 15.7 TFLOPS FP32 peak, 900 GB/s HBM2, 96 KB SMEM/SM, 64K 32-bit regs/SM).
- **Target GPU Selection:** Detect all GPUs at startup. Automatically select the V100 (`compute capability == (7, 0)`) for tests (`V100_DEVICE_ID` override supported). **CRITICAL:** Never break non-V100 GPUs (e.g., RTX 3070/3060/4090) present in the same machine—every runtime hook MUST inspect `tensor.device` capability and pass non-`sm_70` devices straight through to stock PyTorch/CUDA.
- **Target OS:** Must build and run cleanly on the current host OS (Windows or Linux), with cross-platform CMake/setuptools paths where possible.
- **Toolchain Constraint:** CUDA Toolkit **12.6 or 12.8** (`-gencode arch=compute_70,code=sm_70`). Do NOT upgrade to CUDA 13.x (drops `sm_70` offline compilation) and do NOT use prebuilt PyTorch `cu130` wheels.

---

## 1. GOAL & DEFINITION OF SUCCESS

Build a pip-installable, zero-edit Python/C++/CUDA runtime package called **`volta-native`** that activates **Virtual BF16**, **FP8 (`E4M3FN` & `E5M2`)**, **NVFP4 (`E2M1` + `1×16` `E4M3` micro-scales + FP32 tensor scale)**, and **BF16-Safe Volta FlashAttention (`SDPA`)** directly on NVIDIA Tesla V100 (`sm_70`) Tensor Cores (`HMMA.884`) and CUDA Cores (`INT32 ALU` / `FP32 FMA` / optional concurrent `IDP4A`).

When `volta-native` is installed (`pip install -e .`), unmodified PyTorch scripts, HuggingFace Diffusers, ComfyUI (`comfy-kitchen`) workflows (FLUX, Wan, LTX-2, Z-Image), vLLM-style linear calls, and LoRA/QLoRA fine-tuning loops MUST:
1. **Run unmodified BF16, FP8, and NVFP4 models/tensors on V100 without throwing `sm_70 unsupported` errors.**
2. **Never silently fall back to PyTorch's 15.7 TFLOPS SIMT FP32 GEMM, slow `eager` dequantization, or slow `math` attention.**
3. **Never produce "black image" NaN/Inf overflows or gradient underflow** on BF16 models (must preserve full $10^{\pm 30}$ dynamic range, unlike naive FP16 casting which caps at 65,504).
4. **Hit real hardware Tensor Core compute ceilings** (verified via `cuobjdump -sass` AND `ncu` / wall-clock TFLOPS benchmarks):
   - Virtual BF16 GEMM (`4096×4096×4096`): **≥ 95 TFLOPS** (≥ 6× faster than stock PyTorch BF16 SIMT FP32 fallback on V100).
   - Block/Per-Tensor FP8 GEMM (`4096×4096×4096`): **≥ 90 TFLOPS** (0.5× VRAM vs BF16).
   - NVFP4 GEMM (`4096×4096×4096`): **≥ 80 TFLOPS** baseline (`HMMA.884` only), plus **Phase 5B experimental Dual-Engine `HMMA.884 + IDP4A` benchmark** testing concurrent CUDA+Tensor execution past the single-engine ceiling.
   - Volta BF16-Safe FlashAttention (`SDPA`): **≥ 3× faster** than PyTorch `math` fallback at seqlen 4096–16384 with zero NaN overflow and ≥ 30% lower peak VRAM.
5. **Support real backward passes & LoRA/QLoRA fine-tuning** (BF16 `autograd` forward/backward + frozen FP8/NVFP4 base weights with trainable Virtual-BF16 LoRA adapters, zero `GradScaler` needed).

---

## 2. VOLTA (`sm_70`) SILICON GROUND TRUTH & STRICT RULES

You MUST respect GV100 hardware physics. Violating any of these rules invalidates the build:

1. **Volta Tensor Cores execute FP16 `HMMA.884` ONLY.** There is NO native `IMMA` (INT8 TC arrived in Turing `sm_75`), NO native BF16 TC (`sm_80`), NO native FP8 TC (`sm_89`/`sm_90`), NO `cp.async` (`sm_80`), NO `ldmatrix` (`sm_75`), and NO TMA (`sm_90`).
2. **Do NOT use Triton `tl.dot` for Tensor Core math on `sm_70`.** Modern Triton (3.3+) lowers `tl.dot` to scalar CUDA-core FMA below `sm_80`. Write all Tensor Core GEMM and attention kernels in **CUDA C++ with inline PTX `mma.sync.aligned.m8n8k4`** (or CUTLASS `sm_70` / WMMA verified to emit `HMMA.884`).
3. **Volta Shared-Pipe Trap (`FP16` vs `Tensor`):** On GV100, `HFMA2`, `HMUL2`, and `HADD2` **share the exact same dispatch pipe as `HMMA.884`**. Putting `__hmul2` or `__hfma2` inside the tight inner `K`-loop steals Tensor Core cycles.
   - **Rule:** Perform ALL bit-unpacking, exponent shifting, and nibble extraction on the **independent `INT32 ALU` pipe** (`LOP3`, `PRMT`, `SHF`, `IADD3`), and perform ALL block/tile rescaling on the **independent `FP32 FMA` pipe** (`FFMA`).
4. **Volta Issue-Slot Budget:**
   - `HMMA.884.F32.F32` compiles to **4 SASS steps** across 8 clocks/SMSP → only **4 free issue slots per `mma`** for `LDS`, `LDG`, addressing, and unpacking combined.
   - `HMMA.884.F16.F16` compiles to **2 SASS steps** across 8 clocks/SMSP → **6 free issue slots per `mma`**.
   - Amortize weight unpacking across large $M$ tiles (`M = 64` or `128`) so each unpacked weight feeds multiple `HMMA` instructions.
5. **Volta SMSP Warp Mapping:** Hardware assigns warps round-robin to the 4 SMSPs via `warp_id % 4`. Whenever using warp specialization (e.g., 4 Tensor Warps + 4 `IDP4A`/Softmax/Producer Warps in an 8-warp block), assign **Warps `0..3`** to Role A and **Warps `4..7`** to Role B so every SMSP hosts exactly 1 warp of each role concurrently.
6. **NEVER globally spoof `torch.cuda.get_device_capability()`.** Spoofing `(7, 0)` as `(8, 0)`/`(8, 9)`/`(10, 0)` causes PyTorch, CUTLASS, and Triton to load incompatible SASS cubins and crash with `CUDA_ERROR_INVALID_IMAGE`. Keep device capability truthful at `(7, 0)` and override ONLY targeted ops and capability checks (`is_bf16_supported`, `aten` dispatch hooks, and `comfy_kitchen` backend registration).
7. **NEVER fake results or silently fall back.** Every kernel must pass a strict zero-fallback assertion check.

---

## 3. PHASE 0: ENVIRONMENT AUDIT & UPSTREAM REFERENCE STUDY (DO FIRST)

Before writing a single line of kernel code, execute these inspection steps and log findings to `docs/audit.md`:

1. **Inspect Host Toolchain & Hardware:**
   - Run `nvidia-smi`, `nvcc --version`, `which cuobjdump`, `which ncu` (or Windows equivalents), and Python snippet printing `torch.__version__`, `torch.version.cuda`, `torch.cuda.get_device_name(i)`, `torch.cuda.get_device_capability(i)` for all devices.
   - Check if `comfy_kitchen` is installed (`python -c "import comfy_kitchen as ck; print(ck.__version__, ck.list_backends())"`).
   - If CUDA 13.x is active or PyTorch lacks `sm_70` support, stop and configure/document the exact `cu126` / CUDA 12.6–12.8 environment before proceeding.
2. **Study Open-Source References (Do NOT Reinvent Solved Math):**
   Inspect (shallow clone into `_references/`, gitignored) or inspect installed APIs of:
   - **`Comfy-Org/comfy-kitchen`** (check exact installed version's `comfy_kitchen/registry.py`, `comfy_kitchen/tensor/`, `TensorCoreFP8Layout`, `TensorCoreNVFP4Layout`, and how custom backends like `hip` / `xpu` / `ascend` register `quantize_per_tensor_fp8`, `dequantize_per_tensor_fp8`, `quantize_nvfp4`, `dequantize_nvfp4`, `scaled_mm_nvfp4`, `quantize_mxfp8`, `dequantize_mxfp8`, `scaled_mm_mxfp8`).
   - **`geoffwatts/ninfer-v100`** or **`b-iurea/ninfer-v100`** (Apache-2.0) — inspect their Volta `sm_70` QPN NVFP4/FP8 prepacking, FP16 activation staging, and wide-$T$ prefill strategies.
   - **`voltabf16`** (PyPI, Apache-2.0) — inspect how it implements BF16 on `sm_70` FP16 Tensor Cores and verify whether it handles full $10^{\pm 30}$ exponent range or clamps to `±65504`.
   - **`ai-bond/flash-attention-v100`** — inspect Volta `sm_70` FlashAttention tile sizes and SMEM usage.
   - Record license compatibility (keep `volta-native` cleanly Apache-2.0 / MIT compatible; write clean implementations rather than copy-pasting incompatible code).

---

## 4. TARGET REPOSITORY ARCHITECTURE

Create a clean, self-contained repository `volta-native/` with the following structure:

```text
volta-native/
├── pyproject.toml
├── setup.py                          # Builds sm_70 C++/CUDA extension (-gencode arch=compute_70,code=sm_70)
├── AGENTS.md                         # Engineering invariants & test gates
├── docs/
│   ├── audit.md                      # Phase 0 hardware/toolchain/reference audit
│   └── benchmark_report.md           # Auto-generated final verification & roofline report
├── csrc/
│   ├── common/
│   │   ├── volta_mma.cuh             # PTX mma.sync.aligned.m8n8k4 wrappers, swizzled SMEM, warp helpers
│   │   ├── volta_alu_unpack.cuh      # Zero-__hmul2 pure-ALU unpackers (BF16-shifted, E4M3, E5M2, E2M1)
│   │   └── device_guard.cuh          # Fast per-device sm_70 check + dispatch telemetry counters
│   ├── kernels/
│   │   ├── virtual_bf16_gemm.cu      # Tile exponent-factored HMMA.884.F32 GEMM (FWD, dX, dW)
│   │   ├── fp8_gemm.cu               # Zero-__hmul2 E4M3FN/E5M2 HMMA.884 GEMM (per-tensor, row, 1x128 block)
│   │   ├── fp8_quant.cu              # Fast E4M3FN/E5M2 quantize & dequantize kernels
│   │   ├── nvfp4_gemm.cu             # E2M1 + 1x16 E4M3 + FP32 scale HMMA.884 GEMM (wide-M & narrow-M)
│   │   ├── nvfp4_dual_engine.cu      # Experimental Split-N HMMA.884 + IDP4A concurrent kernel (Warps 0..3 + 4..7)
│   │   ├── nvfp4_quant.cu            # E2M1 block-16 quantize/dequantize + warp-butterfly Hadamard + SR
│   │   └── volta_flash_attn.cu       # BF16-safe Volta sm_70 FlashAttention (causal & non-causal, GQA/MQA)
│   ├── torch_bindings.cpp            # TORCH_LIBRARY_IMPL(aten, CUDA, ...) + telemetry API
│   └── cublaslt_proxy/               # Optional Phase 6: LD_PRELOAD / DLL proxy for non-PyTorch C++ apps
│       └── cublaslt_proxy.cpp
├── volta_native/
│   ├── __init__.py                   # Explicit enable()/disable(), telemetry stats, strict mode
│   ├── _pth_hook.py                  # Safe startup loader called by volta_native.pth
│   ├── patch_torch.py                # Targeted BF16/SDPA/autograd capability hooks (no global arch spoofing)
│   ├── patch_comfy_kitchen.py        # Registers `volta_sm70` backend in comfy_kitchen if installed
│   ├── lora_utils.py                 # Frozen FP8/NVFP4 base + Virtual BF16 LoRA adapter autograd layer
│   └── telemetry.py                  # Zero-fallback enforcement counters & profiler verification helpers
├── volta_native.pth                  # Installed into site-packages for zero-edit activation
├── tests/
│   ├── conftest.py                   # V100 auto-discovery, tolerances, strict zero-fallback fixtures
│   ├── test_01_virtual_bf16.py       # Extreme 1e-25 / 1e12 outlier tests, strides, autograd gradcheck
│   ├── test_02_fp8.py                # E4M3FN/E5M2 subnormals, per-tensor/row/1x128 block, _scaled_mm
│   ├── test_03_nvfp4.py              # E2M1 + 1x16 E4M3 + FP32 scale, comfy-kitchen layout parity, dual-engine
│   ├── test_04_flash_attn.py         # BF16/FP16 causal & non-causal, GQA, outlier overflow, VRAM check
│   ├── test_05_zero_edit_hooks.py    # Fresh subprocess test: zero imports -> auto-activated via .pth!
│   ├── test_06_comfy_kitchen.py      # QuantizedTensor(TensorCoreFP8Layout / TensorCoreNVFP4Layout) linear
│   ├── test_07_mixed_gpu_safety.py   # Ensures non-sm_70 GPUs bypass hooks cleanly (if present)
│   └── test_08_training_lora.py      # 50-step BF16 DiT & QLoRA training loop, finite grads, loss convergence
└── benchmarks/
    ├── bench_gemm_roofline.py        # Diffusion & LLM shapes: Stock V100 vs volta-native TFLOPS & speedup
    ├── bench_dual_engine_nvfp4.py    # Microbenchmark & GEMM A/B: HMMA-only vs IDP4A-only vs Concurrent
    ├── bench_sdpa.py                 # Seqlen 1024..16384 latency & peak VRAM vs PyTorch math fallback
    ├── verify_sass.py                # Automated cuobjdump -sass linter (HMMA check, 0 spills, 0 HFMA2 in loop)
    └── run_ncu_profile.py            # Automated Nsight Compute metric verification script
```

---

## 5. EXACT KERNEL & RUNTIME SPECIFICATIONS

### Phase 1: Core Infrastructure + Virtual BF16 GEMM (`virtual_bf16_gemm.cu`)
**Why this comes first:** It immediately fixes V100's worst failure mode (BF16 models either dropping to 15.7 TFLOPS FP32 SIMT or overflowing to NaN in FP16).

**Exact Algorithm (Tile Exponent-Factored `HMMA.884.F32`):**
- Keep weights, activations, and gradients stored as **true `torch.bfloat16`** in HBM2.
- Inside each thread block computing a `128×128` output tile (`K`-tile = 32 or 64, double-buffered in SMEM with bank-conflict-free padding/XOR swizzle):
  1. While loading each `A` tile (`M_tile × K_tile`) and `B` tile (`K_tile × N_tile`) from HBM2 (`LDG.128`), compute tile max 8-bit exponent `E_max_A` and `E_max_B` using integer max over `(bf16_bits >> 7) & 0xFF` via warp `__shfl_xor_sync` + SMEM reduction on the `INT32 ALU` pipe.
  2. Set `E_shift_A = E_max_A - 30` and `E_shift_B = E_max_B - 30` (maps tile max to FP16 exponent `30` ≈ `2^15`, leaving `31`/Inf unreachable).
  3. Convert every BF16 element to exponent-shifted FP16 **purely on the `INT32 ALU` pipe (zero `FP16` pipe instructions)**:
     ```cpp
     __device__ __forceinline__ uint16_t bf16_to_shifted_fp16(uint16_t x, int E_shift) {
         uint32_t sign = x & 0x8000u;
         uint32_t mag  = x & 0x7FFFu;
         int exp_bf16  = mag >> 7;
         int exp_fp16  = exp_bf16 - E_shift;
         if (exp_bf16 == 0 || exp_fp16 <= 0) return 0;
         uint32_t shifted = ((uint32_t)exp_fp16 << 10) | ((mag & 0x7Fu) << 3);
         return (uint16_t)(sign | shifted);
     }
     ```
     *(Vectorize this for 2× BF16 in a `uint32_t` register using `LOP3`/`SHF` where beneficial.)*
  4. Run `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` into local FP32 tile accumulators `C_local` (guaranteed overflow-free since `K_tile * 65280^2 << 3.4e38`).
  5. At the end of each `K`-stage, construct the exact power-of-two scale float in 2 ALU instructions:
     `int exp_sum = (E_shift_A + E_shift_B - 224) + 127;`
     (Handle extreme exponents where `exp_sum <= 0` or `exp_sum >= 255` cleanly via split two-step `ldexpf` / two power-of-two multiplies so even $10^{-30} \times 10^{-5}$ or $10^{20} \times 10^{15}$ never overflows the scale factor itself!)
     Accumulate `C_master += C_local * scale` on the independent `FP32 FMA` pipe.
  6. Epilogue: add optional bias/residual (`addmm`), convert FP32 `C_master` to BF16 (round-to-nearest-even), write to HBM2.
- **Support all layouts:** NN, NT, TN, TT transposes, arbitrary non-multiple-of-128 `M, N, K` (with safe predicated loads/stores), 2D (`mm`, `addmm`) and batched 3D (`bmm`).
- **Support Autograd:** Because we intercept `aten::mm`, `aten::addmm`, `aten::bmm` at the `CUDA` dispatch key (below `AutogradCUDA`), PyTorch's native autograd automatically calls our overridden `aten::mm` for `dX = dY @ W` and `dW = dY.T @ X` as well! Verify this explicitly in `test_01_virtual_bf16.py` and `test_08_training_lora.py`.

---

### Phase 2: Zero-`__hmul2` FP8 (`E4M3FN` & `E5M2`) Kernels (`fp8_gemm.cu`, `fp8_quant.cu`)
- **Zero-`FP16`-pipe exact bit-mapping:**
  - **`E5M2 → FP16`:** Identical 5-bit exponent & bias (15). `PRMT` shift left by 8 bits unpacks 2× E5M2 bytes to `half2` in 1 ALU instruction, exact equality.
  - **`E4M3FN → 2^-8 × FP16` (exact for normal, subnormal, AND zero!):** Map bit `[7]` → `[15]`, bits `[6:3]` → `[13:10]` (bit `14 = 0`), bits `[2:0]` → `[9:7]`. Every normal, subnormal, and zero value shares the exact constant factor $2^{-8}$—**zero branches, zero `__hmul2`**. Fold $2^8$ (W8A16) or $2^{16} = 65536.0\text{f}$ (W8A8) into the FP32 scale multiply on the `FMA` pipe.
- **Supported Scaling Modes:**
  1. Per-tensor (`scale_a: [1]`, `scale_b: [1]`) — standard `aten::_scaled_mm` and `comfy_kitchen` `TensorCoreFP8Layout`.
  2. Row-wise / Column-wise (`scale_a: [M, 1]`, `scale_b: [1, N]`).
  3. Block-scaled (`1×128` activations × `128×128` weights, DeepSeek-V3 / modern diffusion style) — rescale per `K=128` stage using an 8-register scratch accumulator `C_local` → `C_master += C_local * (sA * sB * 65536.0f)`.
- **Outputs:** Support `torch.bfloat16`, `torch.float16`, and `torch.float32` output dtypes + optional bias.

---

### Phase 3: NVFP4 (`E2M1` + `1×16` `E4M3` + FP32 Scale) Kernels (`nvfp4_gemm.cu`, `nvfp4_quant.cu`)
- **Exact Format Contract:** Match `comfy-kitchen`'s `TensorCoreNVFP4Layout` and NVIDIA ModelOpt NVFP4:
  - Packed 4-bit E2M1 codes (`uint8`, 2 values per byte: `{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`).
  - Block-16 `float8_e4m3fn` micro-scales (`[N, K/16]` or swizzled layout—verify exact layout against installed `comfy-kitchen` in Phase 0!).
  - Global FP32 tensor scale.
- **Zero-`__hmul2` E2M1 Unpack:** Map E2M1 sign `[3]` → FP16 `[15]`, exp `[2:1]` → `[11:10]`, mantissa `[0]` → `[9]` using pure `INT32 ALU` ops (`LOP3`/`SHF`/`PRMT`). Every E2M1 value including subnormal `0.5` and `0` maps to exact $2^{-14} \times \text{FP16}$. Fold $2^{14}$ (W4A16) or $2^{28}$ (W4A4) into the FP32 block scale.
- **8-Register `K=16` Scratch Accumulator Trick:** To avoid spilling Volta's 255-reg limit when rescaling every `K=16` elements, keep the warp's main FP32 accumulator `C_master` alongside a single `16×16` scratch accumulator `C_local` (8 regs/thread). Accumulate one `K=16` sub-tile into `C_local`, then `FFMA` into `C_master` on the independent `FMA` pipe.
- **Two Dispatch Paths by `M`:**
  - **Wide-`M` (`M > 32`, Diffusion & LLM Prefill):** `128×128` (or `64×128`) Tensor Core `HMMA.884.F32` kernel.
  - **Narrow-`M` (`M <= 32`, LLM Decode):** Bandwidth-bound split-K / QPN-style kernel with FP16 activation staging (inspired by `ninfer-v100` / `v100-skinny`) targeting ≥ 500 GB/s effective weight read bandwidth on V100.
- **Quantization + Training Utilities (`nvfp4_quant.cu`):**
  - Fast `quantize_nvfp4` and `dequantize_nvfp4` matching `comfy-kitchen` bit-for-bit.
  - 16-element warp-butterfly Random Hadamard Transform (`__shfl_xor_sync`) + 4-instruction `xorshift32` software Stochastic Rounding helper for backward gradients.

---

### Phase 4: BF16-Safe Volta FlashAttention (`volta_flash_attn.cu`)
- Intercept PyTorch `SDPA` (`aten::_scaled_dot_product_flash_attention` / `torch.nn.functional.scaled_dot_product_attention` dispatch) when on `sm_70` for **both `torch.float16` AND `torch.bfloat16`** inputs.
- **Why BF16-safe matters:** Existing V100 FlashAttention forks crash on BF16 (`q must be fp16`) or overflow in FP16 on FLUX/Wan/LTX-2. Convert Q/K/V tiles on the fly using tile exponent-factored FP16 (`bf16_to_shifted_fp16` on `ALU`) so `QK^T` and `PV` run on `HMMA.884.F32` without overflow, while online softmax (`rowmax`, `MUFU.EX2`, `rowsum`) runs in FP32.
- **SMEM Target:** Keep Shared Memory **≤ 48 KB per block** so Volta schedules **2 thread blocks/SM** (hiding global latency without `cp.async`) and enables warp-level overlap between `HMMA` and `SFU`/`FMA` softmax.
- **Required Features:** Head dims `64`, `96`, `128`; causal (`is_causal=True`) AND non-causal (`is_causal=False` for diffusion); GQA/MQA (`H_q != H_kv`); variable sequence lengths (not just multiples of 64); optional attention mask fallback only when unsupported mask shapes are passed.

---

### Phase 5: Zero-Edit Runtime Hooks, `comfy-kitchen` Backend & Dual-Engine NVFP4 Experiment

#### Phase 5A: Zero-Edit Python & `comfy-kitchen` Integration
1. **`TORCH_LIBRARY_IMPL(aten, CUDA, m)` (`torch_bindings.cpp`):**
   - Intercept `mm`, `addmm`, `bmm`, `_scaled_mm` (check exact PyTorch overload schema in installed PyTorch version—e.g. `_scaled_mm` vs `_scaled_mm.out`—using `torch._C._dispatch_dump("aten::_scaled_mm")`!).
   - **Device Guard:** If `tensor.device()` is NOT `sm_70` (or `VOLTA_NATIVE_DISABLE=1`), immediately redispatch to the saved original CUDA kernel (`c10::Dispatcher::singleton().callBoxed` or `DispatchKey::CUDA` fallback—verify zero infinite recursion!).
   - Increment atomic C++ counters per intercepted op (`bf16_mm_calls`, `fp8_scaled_mm_calls`, `nvfp4_mm_calls`, `sdpa_calls`, `fallback_calls`) exposed to Python via `volta_native.get_stats()`.
2. **Targeted Python Capability Hooks (`patch_torch.py`):**
   - When active CUDA device is `sm_70`, make `torch.cuda.is_bf16_supported(including_emulation=...)` return `True` without modifying `get_device_capability()`.
   - Hook `torch.nn.functional.scaled_dot_product_attention` cleanly when `sm_70` + `bfloat16`/`float16` + supported head dim, ensuring PyTorch does not bypass to slow `math` backend.
3. **`comfy-kitchen` Backend (`patch_comfy_kitchen.py`):**
   - If `comfy_kitchen` is importable, register a high-priority `volta_sm70` backend for `sm_70` devices implementing:
     - `quantize_per_tensor_fp8`, `dequantize_per_tensor_fp8`
     - `quantize_nvfp4`, `dequantize_nvfp4`, `scaled_mm_nvfp4`
     - `scaled_mm` / `TensorCoreFP8Layout` and `TensorCoreNVFP4Layout` linear dispatch
   - Ensure `logging.getLogger("comfy_kitchen.dispatch")` clearly logs dispatch to `volta_sm70` (NOT `eager`) on V100.
4. **Auto-Activation (`volta_native.pth`):**
   - Installs into `site-packages` via `pip install -e .`.
   - Must have **< 5 ms import overhead** when PyTorch is not imported (use lazy import hook or lightweight check; never crash non-ML Python scripts).
   - Environment flags:
     - `VOLTA_NATIVE_DISABLE=1`: completely disables all hooks.
     - `VOLTA_NATIVE_STRICT=1`: raises `RuntimeError` if any target BF16/FP8/NVFP4/SDPA op on `sm_70` attempts to fall back to stock PyTorch eager/SIMT.
     - `VOLTA_NATIVE_LOG=1`: logs intercepted kernel dispatches.

#### Phase 5B: Experimental Dual-Engine Concurrent NVFP4 (`nvfp4_dual_engine.cu`)
- Build an opt-in concurrent **Split-N Dual-Engine** NVFP4 GEMM kernel (`VOLTA_NATIVE_DUAL_ENGINE=1`) to test breaking V100's 125 TFLOPS Tensor Core ceiling:
  - 8 warps/block (`256` threads): **Warps `0..3`** (1/SMSP) run `HMMA.884` on `N_TC = 128` columns; **Warps `4..7`** (1/SMSP on the exact same SMSPs via `warp_id % 4`) unpack `2 × E2M1 ∈ [-12, +12]` into `INT8x4` via `PRMT` LUT and run **`__dp4a` (`IDP4A` on the independent `FMA` pipe)** on `N_DP4A = 64` columns simultaneously.
  - Benchmark 3 modes side-by-side (`bench_dual_engine_nvfp4.py`): Tensor-only, `IDP4A`-only, and Concurrent Dual-Engine—reporting real wall-clock TFLOPS, `ncu` simultaneous pipe active %, AND GPU clock speed (measuring real 250W/300W TDP throttle impact honestly!). Only enable by default if Concurrent beats Tensor-only net of TDP throttling.

#### Phase 6 (Optional Bonus — Only After Phases 1–5 Pass 100%): `cublasLt` Proxy
- Build a minimal `cublasLt` proxy (`LD_PRELOAD` on Linux / DLL proxy stub on Windows) that forwards standard FP16/FP32 calls to NVIDIA's real `cublasLt` and intercepts `CUDA_R_16BF` / `CUDA_R_8F_E4M3` / `CUDA_R_4F_E2M1` calls into `libvolta_tc`. Include a standalone C++ test calling `cublasLtMatmul` directly with `CUDA_R_16BF`.

---

## 6. MANDATORY VERIFICATION, ANTI-CHEAT & BENCHMARK SUITE

Do NOT mark the mission complete until ALL 5 verification suites pass on the real V100 GPU and their raw logs are captured in `docs/benchmark_report.md`.

### Suite A: Numerical Accuracy & Torture Tests (`pytest tests/test_01..04`)
1. **BF16 Extreme Dynamic Range Torture Test:**
   - Generate matrices containing magnitudes `1e-25`, `1e-12`, `1.0`, `1e5`, and `1e12` (mixed per-tile and global).
   - Verify stock FP16 cast produces `NaN`/`0.0`, while `volta-native` Virtual BF16 matches FP64/FP32 CPU reference within BF16 rounding tolerance (`rtol=1.5e-2, atol=1e-6`, cosine similarity `>= 0.9999`, **0 NaNs, 0 Infs**).
2. **BF16 Autograd & Gradient Check:**
   - Test `y = x @ w.T + b` in `torch.bfloat16` with `requires_grad=True` for `x`, `w`, `b` (including `1e-18` small gradients where FP16 underflows to exact zero). Verify `x.grad`, `w.grad`, `b.grad` match FP32 reference (`cos_sim >= 0.9995`, non-zero small gradients preserved).
3. **FP8 Subnormal & Multi-Scale Parity:**
   - Explicitly test EVERY finite `E4M3FN` bit pattern (including all 7 subnormal magnitudes) and `E5M2` bit pattern against FP64 oracle to prove the zero-`__hmul2` ALU unpack is bit-exact.
   - Test per-tensor, row-wise, and `1×128` block-scaled GEMMs across shapes: `(1, 4096, 4096)`, `(16, 3072, 3072)`, `(1024, 3072, 12288)`, `(4096, 3072, 3072)`, `(4097, 3073, 3071)` (unaligned!).
4. **NVFP4 Parity:**
   - Test all 16 E2M1 codes (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`), `1×16` `E4M3` micro-scales, and FP32 tensor scales at both decode (`M=1..16`) and diffusion/prefill (`M=512..8192`) shapes. Verify parity with `comfy-kitchen` eager reference (`cos_sim >= 0.999`).
5. **FlashAttention Parity:**
   - Compare `volta_flash_attn` vs FP32 reference across `seqlen ∈ {127, 512, 2048, 4096, 8192}`, `head_dim ∈ {64, 96, 128}`, causal & non-causal, GQA (`H_q=32, H_kv=8`), and BF16 outlier inputs (`max|Q|=500.0` where FP16 overflows `QK^T`).

### Suite B: Anti-Cheat Zero-Fallback Verification (`tests/test_05..07`)
1. **Fresh Subprocess Zero-Edit Test (`test_05_zero_edit_hooks.py`):**
   - Spawn a brand new `python -c "..."` process that **NEVER imports `volta_native`**—it ONLY imports `torch` (and `comfy_kitchen` if installed), sets `VOLTA_NATIVE_STRICT=1`, creates BF16/FP8/NVFP4 tensors on V100, and runs `torch.mm`, `F.linear`, `torch._scaled_mm`, and `F.scaled_dot_product_attention`.
   - Assert via `torch.profiler.profile(activities=[ProfilerActivity.CUDA])` that the executed CUDA kernel names are `volta_native::*` kernels—NOT `volta_sgemm`, NOT `cutlass::simt`, NOT `aten::native_math_sdpa`, and NOT `comfy_kitchen` eager fallback.
2. **ComfyUI `comfy-kitchen` End-to-End Block Test (`test_06_comfy_kitchen.py`):**
   - Construct a realistic 4-block Diffusion Transformer (`DiT`) module (QKV linear, SDPA, Proj linear, SwiGLU/MLP) using `QuantizedTensor.from_float(..., TensorCoreFP8Layout)` and `TensorCoreNVFP4Layout` at FLUX/Wan dimensions (`B=1, Seq=4096, D=3072`).
   - Assert `ck.list_backends()["volta_sm70"]["available"] == True`, zero `NoCapableBackendError`, zero `eager` fallbacks, finite output matching FP32 reference, and measure full block speedup vs stock ComfyUI eager on V100.
3. **Mixed-GPU Safety Test (`test_07_mixed_gpu_safety.py`):**
   - If any non-`sm_70` GPU is present, run BF16/FP16 matmuls on it and assert `volta_native` telemetry counters stay at `0` while outputs remain exact.

### Suite C: SASS Compiler Linter & Nsight Compute (`ncu`) Hardware Gate
Run `benchmarks/verify_sass.py` and `benchmarks/run_ncu_profile.py`:
1. **`cuobjdump -sass` Automated Linter (HARD GATE):**
   - Disassemble the compiled `sm_70` binary for `virtual_bf16_gemm`, `fp8_gemm`, `nvfp4_gemm`, and `volta_flash_attn`.
   - **PASS requires:**
     - `HMMA.884` instructions present in every GEMM and Attention main loop.
     - **0 `LDL` / `STL` instructions** inside the main `K`-loop (zero register spills to local memory).
     - **0 `HFMA2` / `HMUL2` / `HADD2` instructions** inside the inner `K`-loop (zero shared `FP16/Tensor` pipe contention).
2. **Nsight Compute (`ncu`) Metrics (if `ncu` permissions allow; otherwise report exact error + use CUDA events roofline):**
   - Collect on `4096×4096×4096` GEMM:
     - `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` (**Target: ≥ 75%**)
     - `sm__pipe_fp16_cycles_active.avg.pct_of_peak_sustained_active` (**Target: < 5%** — proves zero FP16-pipe contention!)
     - `smsp__issue_active.avg.pct_of_peak_sustained_active`
     - `sm__cycles_elapsed.avg.per_second` (verify actual SM clock / TDP throttling)
   - For Phase 5B Dual-Engine NVFP4, additionally collect `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` to prove simultaneous Tensor + `IDP4A` execution.

### Suite D: Training & LoRA Fine-Tuning Gate (`tests/test_08_training_lora.py`)
1. **Virtual BF16 Full Training Test:** Train a 6-layer BF16 Transformer/DiT block (`D=1024, Seq=512`) for 50 AdamW steps with **NO `GradScaler`**. Assert monotonic loss drop, 0 NaNs/Infs, and final loss matching an FP32 baseline within 2%.
2. **QLoRA Fine-Tuning Test (FP8 Base + NVFP4 Base):** Freeze base weights in FP8 and NVFP4 (`requires_grad=False`), attach trainable Virtual-BF16 LoRA adapters (`rank=16`), train 50 steps. Assert base weight VRAM stays at ~0.5× / ~0.28×, LoRA gradients are finite and non-zero, loss converges cleanly, and step time beats stock V100 FP32 fallback by ≥ 3×.

### Suite E: Comprehensive Speed & Memory Benchmark Table (`benchmarks/bench_gemm_roofline.py`, `bench_sdpa.py`)
Measure with warmups + CUDA Events (median of 50 runs) and write a complete comparison table to `docs/benchmark_report.md`:
- **Diffusion shapes:** `M ∈ {1024, 4096, 16384}`, `(N, K) ∈ {(3072, 3072), (12288, 3072), (3072, 12288), (5120, 13824)}`
- **LLM Prefill & Decode shapes:** `M ∈ {1, 8, 32, 512, 2048}`, `(N, K) ∈ {(4096, 4096), (14336, 4096), (5120, 17408)}`
- Compare: **Stock PyTorch FP16 TC ceiling** vs **Stock PyTorch BF16 (SIMT FP32)** vs **`volta-native` Virtual BF16** vs **`volta-native` FP8** vs **`volta-native` NVFP4** vs **`volta-native` Dual-Engine NVFP4** (report Latency ms, Achieved TFLOPS, % of V100 FP16 Peak, Speedup vs Stock, and Peak VRAM MB).

---

## 7. EXECUTION PROTOCOL FOR THE AGENT

1. **Work strictly phase-by-phase (Phase 0 → 1 → 2 → 3 → 4 → 5A → 5B → 6).** Never move to the next phase until the current phase compiles cleanly on `sm_70`, passes its unit tests, passes `verify_sass.py`, and hits its performance target.
2. **Iterative Optimization Loop:** If a kernel passes correctness but misses its TFLOPS target (e.g., Virtual BF16 < 95 TFLOPS), inspect `cuobjdump -sass` + `ncu` bottlenecks (bank conflicts, occupancy, register count, `LDS` stalls, double-buffering) and optimize it before moving on.
3. **Zero Shortcuts:** Never delete a failing test, loosen tolerances to hide bugs, or quietly cast to `torch.float16` without tile exponent factoring.
4. **Final Deliverable:** When finished, output a concise executive summary containing:
   - Exact pass/fail checklist for Suites A–E.
   - The full TFLOPS / Speedup / VRAM comparison table from `docs/benchmark_report.md`.
   - `verify_sass.py` and `ncu` hardware utilization proof.
   - Any remaining edge cases or exact next steps (e.g., testing live inside ComfyUI with FLUX.1 / Wan 2.2 checkpoints).

Begin immediately with **Phase 0 (Environment Audit & Reference Study)**.