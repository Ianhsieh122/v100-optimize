# Phase 0 Audit: Host Hardware, Toolchain & Reference Contracts

**Date:** 2026-12-13  
**Project Root:** `C:\dev\volta-native`  
**Isolated Python Venv:** `C:\venvs\volta-native` (short ASCII path outside OneDrive)

---

## 1. Host Hardware & Driver Inventory

| Device | Name | Compute Capability | Driver Mode | VRAM | Power Cap | Role in `volta-native` |
|---|---|---|---|---|---|---|
| `cuda:0` | NVIDIA Tesla V100-SXM2-16GB | `(7, 0)` (`sm_70`) | TCC | 16 GB HBM2 | 300 W | Primary target & benchmark device |
| `cuda:1` | NVIDIA Tesla V100-SXM2-16GB | `(7, 0)` (`sm_70`) | TCC | 16 GB HBM2 | 300 W | Secondary V100 |
| `cuda:2` | NVIDIA GeForce RTX 3070 | `(8, 6)` (`sm_86`) | WDDM | 8 GB GDDR6 | 240 W | Mixed-GPU passthrough safety target |

- **NVIDIA Driver:** `561.17` (CUDA Driver API `12.6`)
- **Host OS:** Windows 11 x64 (`MSC v.1944` / VS 2022 BuildTools `cl.exe 14.44.35207`)

---

## 2. CUDA Toolkit & Python Environment Audit

| Component | Version / Path | Status & Constraints |
|---|---|---|
| **CUDA Toolkit (Active)** | `v12.9` (`nvcc 12.9.86`, `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9`) | `compute_70` / `sm_70` supported. Must override `CUDA_HOME`/`CUDA_PATH` (default `CUDA_PATH` points to `v13.2`, which drops `sm_70`). |
| **CUDA Toolkit (Avoided)** | `v13.2` (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2`) | Rejected in `setup.py`. |
| **Build & Profiling** | `cuobjdump 12.9`, `ncu 2025.2.1`, `cmake`, `ninja 1.13.2` | Ready. |
| **Global Python 3.13** | `torch 2.11.0+cu128` | Drops `sm_70` (`cudaErrorNoKernelImageForDevice` on `cuda:0`). Not used. |
| **Isolated `.venv`** | Python `3.13.13`, `torch==2.12.1+cu126`, `comfy-kitchen==0.2.40`, `pytest 9.2.0` | `torch.cuda.get_arch_list()` includes `sm_70`. Verified running on `cuda:0` and `cuda:2`. |

### CUDA 12.9 + Driver 561.17 (`12.6`) Smoke Test Result
- Compiled `tools/smoke_hmma.cu` with `-gencode=arch=compute_70,code=sm_70` (SASS-only, no PTX) and linked dynamically against `cudart.lib` (`dumpbin /dependents` confirmed `cudart64_12.dll`, no static 12.9 cudart).
- `cuobjdump -sass` confirmed `16` `HMMA.884` instructions emitted.
- Executed `mma.sync.aligned.m8n8k4.{row.col, row.row, col.col, col.row}.f32.f16.f16.f32` on `cuda:0` under Driver `561.17`: **SUCCESS (`max_abs_err = 4.77e-7` vs FP32 reference across all 4 layouts)**.

---

## 3. Verified Volta `mma.sync.aligned.m8n8k4` Fragment Mapping

Empirically verified on `cuda:0` via `tools/verify_mma_formula.py`:
- A single warp executes **4 independent `8×8×4` tiles** (`tile_id = (lane >> 2) & 3`), forming a `16×16×4` warp tile (`tile_r = (tile_id >> 1) * 8`, `tile_c = (tile_id & 1) * 8`).
- Within each `8×8×4` tile (`half_t = (lane >> 4) & 1`):
  - **Accumulator `C`/`D` (`8` floats/thread):**
    - `row = tile_r + half_t * 4 + (lane & 1) + (reg & 2)`
    - `col = tile_c + (reg & 4) + (lane & 2) + (reg & 1)`
    - Note: `(reg 0,1)`, `(reg 2,3)`, `(reg 4,5)`, `(reg 6,7)` are contiguous `float2` pairs in `col`.
  - **`A` (`4` halfs = `2` `uint32_t`/thread):**
    - Row-major (`A` `[M, K]`): `row = tile_r + half_t * 4 + (lane & 3)`, `k = 0..3` (contiguous `uint2`).
    - Col-major (`A` `[K, M]`): `k = (lane & 3)`, `row = tile_r + half_t * 4 + (0..3)` (contiguous `uint2`).
  - **`B` (`4` halfs = `2` `uint32_t`/thread):**
    - Col-major (`B` `[N, K]`): `col = tile_c + half_t * 4 + (lane & 3)`, `k = 0..3` (contiguous `uint2`).
    - Row-major (`B` `[K, N]`): `k = (lane & 3)`, `col = tile_c + half_t * 4 + (0..3)` (contiguous `uint2`).

---

## 4. Upstream Reference & Contract Findings

1. **`Comfy-Org/comfy-kitchen` (`0.2.40`, Apache-2.0):**
   - `TensorCoreFP8Layout` routes through `scaled_mm_v2` → `torch.nn.functional.scaled_mm` → **`aten::_scaled_mm_v2`** (not only `aten::_scaled_mm`). Both schemas must be intercepted in Phase 2/5A.
   - `TensorCoreNVFP4Layout` packs `E2M1` nibbles with **`hi_first=True`** (`(even << 4) | odd`) and stores `1×16` `float8_e4m3fn` scales in cuBLAS **`SWIZZLE_32_4_4`** (`to_blocked`) layout.
   - `BackendRegistry._compute_capability` caches `current_device()` globally; `volta_sm70` must enforce per-tensor `sm_70` capability via `FunctionConstraints.call_rules` so non-`sm_70` GPUs fall through cleanly.
2. **`ninfer-v100` (Apache-2.0):** Inspected repository structure (`src/`, `bench/ops/nvfp4_*`, `quantized_weight.cuh`) for Volta `sm_70` QPN / FP16 staging patterns and wide-$T$ prefill strategies.
3. **`flash-attention-v100` (BSD-3-Clause):** Inspected `include/mma_m8n8k4.h`, `include/swizzle.h`, and `kernel/forward.cu` for `sm_70` SMEM budget (`<= 48 KB` for 2 CTAs/SM) and `HMMA.884` softmax overlap.
4. **Clean-Room Policy:** `volta-native` is implemented from scratch under Apache-2.0 / MIT-compatible code using only public ISA specifications and verified API contracts.
