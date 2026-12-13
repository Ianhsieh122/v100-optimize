# `volta-native` Engineering Invariants & Gates

## GV100 (`sm_70`) Silicon Rules (Non-Negotiable)
1. **Tensor Core Instruction:** All Tensor Core GEMMs and Attention kernels MUST emit `HMMA.884` via inline PTX `mma.sync.aligned.m8n8k4`. Never use Triton `tl.dot` on `sm_70`.
2. **Zero Shared-Pipe Contention:** `HFMA2`, `HMUL2`, and `HADD2` share the `HMMA.884` dispatch pipe on GV100. **0** FP16-pipe instructions are allowed inside inner `K`-loops. Perform all BF16/FP8/NVFP4 unpacking on `INT32 ALU` and all block/tile rescaling on `FP32 FMA`.
3. **Zero Register Spills:** **0** `LDL` / `STL` instructions allowed in GEMM/Attention main `K`-loops (`verify_sass.py` hard gate).
4. **Truthful Device Capability:** Never globally spoof `torch.cuda.get_device_capability()`. Always guard per-tensor `device` capability == `(7, 0)` so non-`sm_70` GPUs (e.g., RTX 3070 `sm_86`) pass straight through to stock PyTorch/CUDA.
5. **No Silent Fallbacks:** Every phase must pass `verify_sass.py`, numerical accuracy/torture tests, passthrough safety checks, and TFLOPS targets before advancing.
6. **Build Path & Toolchain:** Keep build/venv paths short ASCII outside OneDrive (`C:\dev\volta-native`, `C:\venvs\volta-native`), pin `CUDA_HOME` to CUDA 12.x (`v12.9`), compile SASS-only `-gencode=arch=compute_70,code=sm_70`, and link dynamically against `cudart64_12.dll`.
