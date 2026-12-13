"""Zero-fallback enforcement and profiler verification helpers."""

from __future__ import annotations

from contextlib import contextmanager
import volta_native


class ZeroFallbackError(RuntimeError):
    pass


@contextmanager
def ZeroFallbackGuard(
    expect_bf16_ops: bool = False,
    expect_fp8_ops: bool = False,
    expect_nvfp4_ops: bool = False,
    expect_sdpa_ops: bool = False,
):
    """Assert zero fallback_calls occurred during the guarded block."""
    volta_native.reset_stats()
    yield
    stats = volta_native.get_stats()
    if stats["fallback_calls"] > 0:
        raise ZeroFallbackError(f"Detected {stats['fallback_calls']} fallback calls: {stats}")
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
