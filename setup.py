import os
import shutil
import sys
import sysconfig
from pathlib import Path

from setuptools import find_packages, setup


def _resolve_cuda12_home() -> str:
    """Resolve a CUDA 12.x toolkit (12.6/12.8/12.9) and reject CUDA 13.x."""
    candidates = []
    for env_key in ("CUDA_PATH_V12_6", "CUDA_PATH_V12_8", "CUDA_PATH_V12_9", "CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key)
        if val and os.path.isdir(val):
            candidates.append(val)

    if sys.platform == "win32":
        base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        for ver in ("v12.6", "v12.8", "v12.9"):
            p = base / ver
            if p.is_dir():
                candidates.append(str(p))
    else:
        for p in ("/usr/local/cuda-12.6", "/usr/local/cuda-12.8", "/usr/local/cuda-12.9", "/usr/local/cuda"):
            if os.path.isdir(p):
                candidates.append(p)

    for cand in candidates:
        norm = cand.replace("\\", "/").lower()
        if "v13." in norm or "/cuda-13." in norm:
            continue
        nvcc_name = "nvcc.exe" if sys.platform == "win32" else "nvcc"
        if os.path.isfile(os.path.join(cand, "bin", nvcc_name)):
            return cand

    raise RuntimeError(
        "Could not find a CUDA 12.x toolkit (12.6/12.8/12.9). "
        "CUDA 13.x drops sm_70 offline compilation and is rejected."
    )


cuda12_home = _resolve_cuda12_home()
os.environ["CUDA_HOME"] = cuda12_home
os.environ["CUDA_PATH"] = cuda12_home
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0"

import torch  # noqa: E402
from torch.utils.cpp_extension import BuildExtension, CUDAExtension  # noqa: E402


ROOT = Path(__file__).resolve().parent

cxx_flags = ["/O2", "/std:c++20", "/Zc:__cplusplus"] if sys.platform == "win32" else ["-O3", "-std=c++20"]
nvcc_flags = [
    "-gencode=arch=compute_70,code=sm_70",
    "-O3",
    "-lineinfo",
    "--expt-relaxed-constexpr",
    "-Xptxas=-v",
    "-Wno-deprecated-gpu-targets",
]
if sys.platform == "win32":
    nvcc_flags.extend([
        "-diag-suppress=3189",
        "-Xcompiler=/O2",
        "-Xcompiler=/std:c++20",
        "-Xcompiler=/Zc:__cplusplus",
    ])
else:
    nvcc_flags.append("-std=c++20")


class VoltaBuildExt(BuildExtension):
    def run(self):
        super().run()
        # Ensure volta_native.pth is installed into site-packages for editable/zero-edit activation
        pth_src = ROOT / "volta_native.pth"
        purelib = sysconfig.get_path("purelib")
        if pth_src.is_file() and purelib and os.path.isdir(purelib):
            shutil.copy2(pth_src, os.path.join(purelib, "volta_native.pth"))


ext_modules = [
    CUDAExtension(
        name="volta_native._C",
        sources=[
            "csrc/torch_bindings.cpp",
            "csrc/kernels/virtual_bf16_gemm.cu",
            "csrc/kernels/fp8_gemm.cu",
            "csrc/kernels/fp8_quant.cu",
            "csrc/kernels/nvfp4_gemm.cu",
            "csrc/kernels/nvfp4_quant.cu",
            "csrc/kernels/volta_flash_attn.cu",
        ],
        include_dirs=[
            str(ROOT / "csrc"),
            str(ROOT / "csrc" / "common"),
            str(ROOT / "csrc" / "kernels"),
        ],
        extra_compile_args={
            "cxx": cxx_flags,
            "nvcc": nvcc_flags,
        },
    )
]

setup(
    name="volta-native",
    version="0.1.0",
    packages=find_packages(include=["volta_native", "volta_native.*"]),
    ext_modules=ext_modules,
    cmdclass={"build_ext": VoltaBuildExt},
    data_files=[("", ["volta_native.pth"])],
)
