"""Zero-fallback enforcement and profiler verification helpers."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable
import volta_native


class ZeroFallbackError(RuntimeError):
    pass


DEFAULT_FORBIDDEN_FALLBACK_PATTERNS: tuple[str, ...] = (
    "sgemm",
    "cutlass::simt",
    "native_math_sdpa",
    "sdpa_math",
)

_VOLTA_COMPUTE_KEYS: tuple[str, ...] = (
    "bf16_mm_calls",
    "bf16_addmm_calls",
    "bf16_bmm_calls",
    "fp8_scaled_mm_calls",
    "nvfp4_mm_calls",
    "sdpa_calls",
    "fp8_quant_calls",
    "fp8_dequant_calls",
    "nvfp4_quant_calls",
    "nvfp4_dequant_calls",
)


@contextmanager
def ZeroFallbackGuard(
    expect_bf16_ops: bool = False,
    expect_fp8_ops: bool = False,
    expect_nvfp4_ops: bool = False,
    expect_sdpa_ops: bool = False,
    expect_zero_volta_ops: bool = False,
    strict: bool = False,
):
    """Assert zero fallback_calls occurred during the guarded block."""
    prev_strict = volta_native.is_strict()
    if strict:
        volta_native.strict_mode(True)
    volta_native.reset_stats()
    captured_stats: dict[str, int] = {}
    try:
        yield captured_stats
    finally:
        if strict:
            volta_native.strict_mode(prev_strict)

    stats = volta_native.get_stats()
    captured_stats.update(stats)
    if stats["fallback_calls"] > 0:
        raise ZeroFallbackError(f"Detected {stats['fallback_calls']} fallback calls: {stats}")
    if expect_zero_volta_ops:
        nonzero = {k: stats[k] for k in _VOLTA_COMPUTE_KEYS if stats.get(k, 0) != 0}
        if nonzero:
            raise ZeroFallbackError(f"Expected 0 volta_native op calls, got {nonzero}: {stats}")
    if expect_bf16_ops:
        total_bf16 = stats["bf16_mm_calls"] + stats["bf16_addmm_calls"] + stats["bf16_bmm_calls"]
        if total_bf16 == 0:
            raise ZeroFallbackError(f"Expected >= 1 volta_native BF16 GEMM call, got 0: {stats}")
    if expect_fp8_ops:
        if stats["fp8_scaled_mm_calls"] == 0:
            raise ZeroFallbackError(f"Expected >= 1 volta_native FP8 GEMM call, got 0: {stats}")
    if expect_nvfp4_ops:
        if stats["nvfp4_mm_calls"] == 0:
            raise ZeroFallbackError(f"Expected >= 1 volta_native NVFP4 GEMM call, got 0: {stats}")
    if expect_sdpa_ops:
        if stats["sdpa_calls"] == 0:
            raise ZeroFallbackError(f"Expected >= 1 volta_native SDPA call, got 0: {stats}")


def get_cuda_kernel_names(prof) -> list[str]:
    """Extract executed CUDA kernel names from a torch.profiler.profile session."""
    return [e.key for e in prof.key_averages() if getattr(e, "device_time_total", 0) > 0]


def assert_volta_kernels_used(
    prof,
    required_substrings: Iterable[str | tuple[str, ...]],
    forbidden_substrings: tuple[str, ...] = DEFAULT_FORBIDDEN_FALLBACK_PATTERNS,
) -> list[str]:
    """Assert expected volta-native CUDA kernels executed and no forbidden fallback kernels ran."""
    names = get_cuda_kernel_names(prof)
    lower_names = [n.lower() for n in names]

    for req in required_substrings:
        alts = (req,) if isinstance(req, str) else tuple(req)
        if not any(any(alt.lower() in ln for ln in lower_names) for alt in alts):
            raise ZeroFallbackError(
                f"Expected CUDA kernel matching {alts!r}, executed kernels={names}"
            )

    for bad in forbidden_substrings:
        bad_l = bad.lower()
        hits = [n for n, ln in zip(names, lower_names) if bad_l in ln]
        if hits:
            raise ZeroFallbackError(
                f"Detected forbidden fallback kernel(s) matching {bad!r}: {hits} (all={names})"
            )

    return names
