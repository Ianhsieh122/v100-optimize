import os
import subprocess
import sys

# Force CUDA 12.9 and SASS-only sm_70 before importing torch cpp_extension
os.environ["CUDA_HOME"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
os.environ["CUDA_PATH"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0"

import torch
from torch.utils.cpp_extension import load

print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)
print("Arch list:", torch.cuda.get_arch_list())
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)} cc={torch.cuda.get_device_capability(i)}")

torch.cuda.set_device(0)
build_dir = r"C:\dev\volta-native\build\smoke"
os.makedirs(build_dir, exist_ok=True)

ext = load(
    name="smoke_hmma_ext",
    sources=[r"C:\dev\volta-native\tools\smoke_hmma.cu"],
    build_directory=build_dir,
    extra_cuda_cflags=[
        "-gencode=arch=compute_70,code=sm_70",
        "-O3",
        "-lineinfo",
        "--expt-relaxed-constexpr",
    ],
    extra_cflags=["/O2", "/std:c++17"],
    verbose=True,
)

# Check cuobjdump -sass for HMMA.884
pyd_path = ext.__file__
print("Built extension:", pyd_path)
cuobjdump = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cuobjdump.exe"
sass = subprocess.check_output([cuobjdump, "-sass", pyd_path], text=True)
hmma_count = sass.count("HMMA.884")
print("HMMA.884 instructions found:", hmma_count)
assert hmma_count > 0, "No HMMA.884 emitted!"

# Check dumpbin /dependents for cudart64_12.dll (dynamic linking)
try:
    dumpbin_out = subprocess.check_output(["dumpbin", "/dependents", pyd_path], text=True)
    print("=== dumpbin /dependents ===")
    for line in dumpbin_out.splitlines():
        if ".dll" in line.lower():
            print(" ", line.strip())
except Exception as e:
    print("dumpbin check skipped:", e)

# Probe mma.sync.aligned.m8n8k4 fragment mapping!
# First, test C = D with A=0, B=0, C[lane, reg] = lane * 10 + reg
a0 = torch.zeros((32, 4), device="cuda:0", dtype=torch.float16)
b0 = torch.zeros((32, 4), device="cuda:0", dtype=torch.float16)
c0 = torch.arange(32 * 8, device="cuda:0", dtype=torch.float32).view(32, 8)
d0 = ext.smoke_mma_probe(a0, b0, c0, 0)
torch.cuda.synchronize()
assert torch.equal(c0, d0), "Identity C->D failed!"
print("Driver 561.17 + CUDA 12.9 sm_70 SASS cubin launch: SUCCESS!")

# Now determine exact (lane, reg) -> (row, col) for A, B, C in all 4 modes
# By PTX ISA for Volta mma.sync.aligned.m8n8k4:
# Each warp executes a 16x16x4 matrix multiply (4 8x8 tiles: quad0=(0..7,0..7)? Let's measure!)
# Wait: probe C/D mapping? No, C[lane, reg] -> D[lane, reg] is 1-to-1!
# To find which (row, col) in 16x16 each (lane, reg) of D corresponds to,
# we can set A to have unique values per (row, k) or probe one (lane, reg) of A and B at a time!
for mode, name in [(0, "row.col"), (1, "row.row"), (2, "col.col"), (3, "col.row")]:
    # Set A[lane=0, reg=0] = 1, B[lane=0..31, reg=0..3] = 1 -> see which D elements light up!
    # Even better: set A[lane, reg] = 1 for a single (lane_a, reg_a), and B all 1s ->
    # all D elements in that row(s) light up!
    # Wait: if A has 4 elements per thread (32*4 = 128 elements) and a 16x4 matrix only has 64 elements,
    # that means each A element is duplicated across 2 threads (or 2 groups of 16 threads)!
    # Let's probe lane_a in [0..31] for reg_a=0..3 with B=1:
    a_rows = {}
    b_all1 = torch.ones((32, 4), device="cuda:0", dtype=torch.float16)
    c_zero = torch.zeros((32, 8), device="cuda:0", dtype=torch.float32)
    for la in range(32):
        for ra in range(4):
            a_probe = torch.zeros((32, 4), device="cuda:0", dtype=torch.float16)
            a_probe[la, ra] = 1.0
            d = ext.smoke_mma_probe(a_probe, b_all1, c_zero, mode).cpu()
            nz = (d != 0).nonzero(as_tuple=False).tolist()
            a_rows[(la, ra)] = nz

    # Group (la, ra) by which D elements they affect
    print(f"\n=== Mode {mode}: {name} ===")
    print(f"Sample A(0,0) affects D entries: {a_rows[(0,0)][:8]} (total {len(a_rows[(0,0)])})")
    print(f"Sample A(1,0) affects D entries: {a_rows[(1,0)][:8]} (total {len(a_rows[(1,0)])})")
    print(f"Sample A(4,0) affects D entries: {a_rows[(4,0)][:8]} (total {len(a_rows[(4,0)])})")
    print(f"Sample A(16,0) affects D entries: {a_rows[(16,0)][:8]} (total {len(a_rows[(16,0)])})")
