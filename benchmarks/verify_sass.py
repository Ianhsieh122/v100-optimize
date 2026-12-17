"""Automated cuobjdump -sass linter for volta-native (HARD GATE).

Asserts for every target kernel:
  1. HMMA.884 instructions present (> 0).
  2. 0 LDL / STL register spills inside the main loop.
  3. 0 HFMA2 / HMUL2 / HADD2 instructions inside inner K-loops.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path


def _find_cuobjdump() -> str:
    for candidate in (
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cuobjdump.exe",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cuobjdump.exe",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\cuobjdump.exe",
    ):
        if os.path.isfile(candidate):
            return candidate
    return "cuobjdump"


def _find_pyd() -> str:
    import torch  # noqa: F401
    import volta_native._C as ext

    return ext.__file__


def _split_functions(sass_text: str) -> dict[str, list[str]]:
    funcs: dict[str, list[str]] = {}
    cur_name: str | None = None
    cur_lines: list[str] = []
    header_re = re.compile(r"^\s*Function\s*:\s*(\S+)")

    for line in sass_text.splitlines():
        m = header_re.match(line)
        if m:
            if cur_name is not None:
                funcs[cur_name] = cur_lines
            cur_name = m.group(1)
            cur_lines = []
        elif cur_name is not None:
            cur_lines.append(line)

    if cur_name is not None:
        funcs[cur_name] = cur_lines
    return funcs


def _find_inner_loop_indices(lines: list[str]) -> list[tuple[int, int]]:
    """Find [start_idx, end_idx] of loops via backward BRA targets."""
    addr_to_idx: dict[int, int] = {}
    addr_re = re.compile(r"/\*([0-9a-fA-F]+)\*/")
    bra_re = re.compile(r"\bBRA\s+`?\(?0x([0-9a-fA-F]+)")

    for idx, line in enumerate(lines):
        m = addr_re.search(line)
        if m:
            addr_to_idx[int(m.group(1), 16)] = idx

    loops: list[tuple[int, int]] = []
    for idx, line in enumerate(lines):
        m_cur = addr_re.search(line)
        m_bra = bra_re.search(line)
        if m_cur and m_bra:
            cur_addr = int(m_cur.group(1), 16)
            tgt_addr = int(m_bra.group(1), 16)
            if tgt_addr < cur_addr and tgt_addr in addr_to_idx:
                loops.append((addr_to_idx[tgt_addr], idx))
    return loops


def lint_kernels(
    target_substrings: tuple[str, ...],
    decode_substrings: tuple[str, ...] = (),
) -> bool:
    cuobjdump = _find_cuobjdump()
    pyd_path = _find_pyd()
    print(f"Linter target: {pyd_path}")
    print(f"cuobjdump:     {cuobjdump}")

    sass = subprocess.check_output([cuobjdump, "-sass", pyd_path], text=True)
    funcs = _split_functions(sass)

    matched_tc = {k: v for k, v in funcs.items() if any(sub in k for sub in target_substrings)}
    matched_dec = {
        k: v for k, v in funcs.items()
        if any(sub in k for sub in decode_substrings) and k not in matched_tc
    }
    if not matched_tc:
        print(f"ERROR: No SASS functions matched {target_substrings}")
        return False

    all_ok = True
    for name, lines in matched_tc.items():
        body = "\n".join(lines)
        hmma_cnt = len(re.findall(r"\bHMMA\.884\b", body))
        ldl_cnt = len(re.findall(r"\bLDL(?:\.\w+)?\b", body))
        stl_cnt = len(re.findall(r"\bSTL(?:\.\w+)?\b", body))

        loops = _find_inner_loop_indices(lines)
        loop_fp16_cnt = 0
        loop_hmma_cnt = 0
        for s_idx, e_idx in loops:
            loop_body = "\n".join(lines[s_idx : e_idx + 1])
            l_hmma = len(re.findall(r"\bHMMA\.884\b", loop_body))
            if l_hmma > 0:
                loop_hmma_cnt += l_hmma
                loop_fp16_cnt += len(re.findall(r"\b(?:HFMA2|HMUL2|HADD2)\b", loop_body))

        status = "PASS"
        if hmma_cnt == 0 or ldl_cnt > 0 or stl_cnt > 0 or loop_fp16_cnt > 0:
            status = "FAIL"
            all_ok = False

        short_name = next((sub for sub in target_substrings if sub in name), name[:40])
        if len(name) > len(short_name) + 20:
            idx = name.find(short_name)
            tail = name[idx:]
            short_name = tail[:60] + ("..." if len(tail) > 60 else "")
        print(
            f"[{status}] {short_name}\n"
            f"       HMMA.884={hmma_cnt} (in_loop={loop_hmma_cnt}), "
            f"LDL={ldl_cnt}, STL={stl_cnt}, loop_HFMA2/HMUL2/HADD2={loop_fp16_cnt}"
        )

    for name, lines in matched_dec.items():
        body = "\n".join(lines)
        ldl_cnt = len(re.findall(r"\bLDL(?:\.\w+)?\b", body))
        stl_cnt = len(re.findall(r"\bSTL(?:\.\w+)?\b", body))

        loops = _find_inner_loop_indices(lines)
        loop_fp16_cnt = 0
        for s_idx, e_idx in loops:
            loop_body = "\n".join(lines[s_idx : e_idx + 1])
            loop_fp16_cnt += len(re.findall(r"\b(?:HFMA2|HMUL2|HADD2)\b", loop_body))

        status = "PASS"
        if ldl_cnt > 0 or stl_cnt > 0 or loop_fp16_cnt > 0:
            status = "FAIL"
            all_ok = False

        short_name = next((sub for sub in decode_substrings if sub in name), name[:40])
        if len(name) > len(short_name) + 20:
            idx = name.find(short_name)
            tail = name[idx:]
            short_name = tail[:60] + ("..." if len(tail) > 60 else "")
        print(
            f"[{status}] [DECODE] {short_name}\n"
            f"       LDL={ldl_cnt}, STL={stl_cnt}, loop_HFMA2/HMUL2/HADD2={loop_fp16_cnt}"
        )

    return all_ok


if __name__ == "__main__":
    default_targets = (
        "virtual_bf16_gemm_general_kernel",
        "vbf16_128x128x32",
        "vbf16_256x128x32",
        "fp8_256x128x64_1cta_nt",
        "fp8_128x128x64_2cta_nt",
        "fp8_gmem_unpack_256x256x32_f16acc_1cta_nt",
        "fp8_gmem_unpack_256x128x32_1cta_nt",
        "fp8_gmem_unpack_128x128x32_2cta_nt",
        "fp8_gmem_unpack_128x128x32_2cta_nn",
        "fp8_block128_128x128x64_1cta_nt",
        "fp8_gemm_general_kernel",
        "nvfp4_gmem_unpack_256x256x32_f16acc_1cta_nt",
        "nvfp4_gmem_unpack_256x128x32_1cta_nt",
        "nvfp4_gmem_unpack_128x128x32_2cta_nt",
        "nvfp4_narrow_64x64_nt",
        "nvfp4_bwd_dx_128x128x32_2cta",
        "nvfp4_bwd_dx_kernel",
        "nvfp4_gemm_general_kernel",
        "volta_flash_attn_fwd_kernel",
        "volta_flash_attn_bwd_dq_kernel",
        "volta_flash_attn_bwd_dkv_kernel",
    )
    decode_targets = (
        "vbf16_decode_warp_nt",
        "fp8_decode_warp_nt",
        "nvfp4_decode_warp_nt",
    )
    if len(sys.argv) > 1:
        ok = lint_kernels(tuple(sys.argv[1:]))
    else:
        ok = lint_kernels(default_targets, decode_targets)
    sys.exit(0 if ok else 1)
