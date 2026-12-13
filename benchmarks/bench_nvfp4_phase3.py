"""Phase 3 NVFP4 (E2M1 + 1x16 E4M3FN + FP32 Scale) Wide-M & Narrow-M Benchmark on Tesla V100 (sm_70)."""

from __future__ import annotations

import torch
import comfy_kitchen as ck
from comfy_kitchen.backends import eager as ck_eager
from comfy_kitchen.float_utils import roundup
import volta_native


def bench_op(fn, warmups: int = 10, iters: int = 50) -> float:
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times_ms[iters // 2]


def main():
    dev = torch.device("cuda:0")
    assert torch.cuda.get_device_capability(dev) == (7, 0)
    print(f"Device: {torch.cuda.get_device_name(dev)}")
    print()

    wide_shapes = [
        ("4096x4096x4096", 4096, 4096, 4096),
        ("8192x8192x8192", 8192, 8192, 8192),
        ("DiT 4096x3072x3072", 4096, 3072, 3072),
        ("DiT 4096x12288x3072", 4096, 12288, 3072),
        ("DiT 16384x3072x3072", 16384, 3072, 3072),
        ("LLM 512x4096x4096", 512, 4096, 4096),
        ("LLM 2048x4096x4096", 2048, 4096, 4096),
        ("LLM 2048x14336x4096", 2048, 14336, 4096),
    ]

    print("=== Wide-M NVFP4 GEMM (TFLOPS) ===")
    print(f"{'Shape':<24} | {'FP16 TC':>9} | {'CK Eager':>9} | {'Volta NVFP4':>11} | {'vs Eager':>8}")
    print("-" * 74)

    for label, M, N, K in wide_shapes:
        flops = 2.0 * M * N * K
        a16 = torch.randn(M, K, device=dev, dtype=torch.float16)
        b16 = torch.randn(N, K, device=dev, dtype=torch.float16).t()

        ms_fp16 = bench_op(lambda: torch.mm(a16, b16))
        tf_fp16 = flops / (ms_fp16 * 1e-3) / 1e12

        sa = (torch.amax(a16.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)
        sb = (torch.amax(b16.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)
        qa, bsa = ck.quantize_nvfp4(a16, sa)
        qb, bsb = ck.quantize_nvfp4(b16.t().contiguous(), sb)

        def ck_eager_fn():
            da = ck_eager.dequantize_nvfp4(qa, sa, bsa, torch.float16)
            db = ck_eager.dequantize_nvfp4(qb, sb, bsb, torch.float16)
            return torch.mm(da, db.t())

        ms_eager = bench_op(ck_eager_fn, warmups=3, iters=10)
        tf_eager = flops / (ms_eager * 1e-3) / 1e12

        ms_nv4 = bench_op(lambda: ck.scaled_mm_nvfp4(qa, qb, sa, sb, bsa, bsb, out_dtype=torch.bfloat16))
        tf_nv4 = flops / (ms_nv4 * 1e-3) / 1e12
        speedup = tf_nv4 / tf_eager

        print(f"{label:<24} | {tf_fp16:6.2f} TF | {tf_eager:6.2f} TF | {tf_nv4:8.2f} TF | {speedup:6.2f}x")

    print()
    print("=== Narrow-M NVFP4 Decode (Effective Weight Read Bandwidth GB/s) ===")
    print(f"{'Shape':<22} | {'FP16 (us)':>10} | {'NVFP4 (us)':>10} | {'Eager (us)':>10} | {'NVFP4 BW':>10} | {'vs FP16':>8}")
    print("-" * 86)

    narrow_shapes = [
        ("1x4096x4096", 1, 4096, 4096),
        ("4x4096x4096", 4, 4096, 4096),
        ("8x4096x4096", 8, 4096, 4096),
        ("16x4096x4096", 16, 4096, 4096),
        ("32x4096x4096", 32, 4096, 4096),
        ("1x14336x4096", 1, 14336, 4096),
        ("8x14336x4096", 8, 14336, 4096),
        ("16x14336x4096", 16, 14336, 4096),
        ("1x5120x17408", 1, 5120, 17408),
        ("8x5120x17408", 8, 5120, 17408),
        ("16x3072x12288", 16, 3072, 12288),
    ]

    for label, M, N, K in narrow_shapes:
        a16 = torch.randn(M, K, device=dev, dtype=torch.float16)
        b16 = torch.randn(N, K, device=dev, dtype=torch.float16).t()

        ms_fp16 = bench_op(lambda: torch.mm(a16, b16))

        sa = (torch.amax(a16.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)
        sb = (torch.amax(b16.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)
        qa, bsa = ck.quantize_nvfp4(a16, sa)
        qb, bsb = ck.quantize_nvfp4(b16.t().contiguous(), sb)

        def ck_eager_fn():
            da = ck_eager.dequantize_nvfp4(qa, sa, bsa, torch.float16)
            db = ck_eager.dequantize_nvfp4(qb, sb, bsb, torch.float16)
            return torch.mm(da, db.t())

        ms_eager = bench_op(ck_eager_fn, warmups=3, iters=10)
        ms_nv4 = bench_op(lambda: ck.scaled_mm_nvfp4(qa, qb, sa, sb, bsa, bsb, out_dtype=torch.bfloat16))

        weight_bytes = (N * K // 2) + (roundup(N, 128) * roundup(K // 16, 4))
        bw_gbs = weight_bytes / (ms_nv4 * 1e-3) / 1e9
        speedup_fp16 = ms_fp16 / ms_nv4

        print(
            f"{label:<22} | {ms_fp16*1e3:7.1f} us | {ms_nv4*1e3:7.1f} us | {ms_eager*1e3:7.1f} us | "
            f"{bw_gbs:6.1f} GB/s | {speedup_fp16:6.2f}x"
        )


if __name__ == "__main__":
    main()
