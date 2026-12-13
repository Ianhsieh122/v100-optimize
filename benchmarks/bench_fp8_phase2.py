"""Phase 2 FP8 (E4M3FN & E5M2) Roofline Benchmark on Tesla V100 (sm_70)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import comfy_kitchen as ck
from comfy_kitchen.backends import eager as ck_eager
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

    shapes = [
        ("4096x4096x4096 (PT)", 4096, 4096, 4096, "tensor"),
        ("4096x4096x4096 (RW)", 4096, 4096, 4096, "row"),
        ("4096x4096x4096 (Blk128)", 4096, 4096, 4096, "block128"),
        ("8192x8192x8192 (PT)", 8192, 8192, 8192, "tensor"),
        ("DiT 4096x3072x3072", 4096, 3072, 3072, "tensor"),
        ("DiT 4096x12288x3072", 4096, 12288, 3072, "tensor"),
        ("DiT 16384x3072x3072", 16384, 3072, 3072, "tensor"),
        ("LLM 512x4096x4096", 512, 4096, 4096, "tensor"),
        ("LLM 2048x4096x4096", 2048, 4096, 4096, "tensor"),
        ("LLM 2048x14336x4096", 2048, 14336, 4096, "tensor"),
    ]

    print(
        f"{'Shape':<26} | {'FP16 TC':>9} | {'CK Eager':>9} | {'Volta E4M3':>10} | {'Volta E5M2':>10} | {'vs Eager':>8}"
    )
    print("-" * 86)

    tf_4096_e4m3 = 0.0
    tf_4096_e5m2 = 0.0
    tf_4096_blk = 0.0

    for label, M, N, K, mode in shapes:
        flops = 2.0 * M * N * K
        a16 = torch.randn(M, K, device=dev, dtype=torch.float16)
        b16 = torch.randn(N, K, device=dev, dtype=torch.float16).t()

        a_e4 = a16.to(torch.float8_e4m3fn)
        b_e4 = b16.to(torch.float8_e4m3fn)
        a_e5 = a16.to(torch.float8_e5m2)
        b_e5 = b16.to(torch.float8_e5m2)

        ms_fp16 = bench_op(lambda: torch.mm(a16, b16))
        tf_fp16 = flops / (ms_fp16 * 1e-3) / 1e12

        s_one = torch.tensor(1.0, device=dev, dtype=torch.float32)

        def ck_eager_fn():
            da = ck_eager.dequantize_per_tensor_fp8(a_e4, s_one, torch.float16)
            db = ck_eager.dequantize_per_tensor_fp8(b_e4, s_one, torch.float16)
            return torch.mm(da, db)

        ms_eager = bench_op(ck_eager_fn, warmups=5, iters=20)
        tf_eager = flops / (ms_eager * 1e-3) / 1e12

        if mode == "tensor":
            sa = torch.tensor(1.0, device=dev, dtype=torch.float32)
            sb = torch.tensor(1.0, device=dev, dtype=torch.float32)
            ms_e4 = bench_op(lambda: torch._scaled_mm(a_e4, b_e4, sa, sb, out_dtype=torch.bfloat16))
            ms_e5 = bench_op(lambda: torch._scaled_mm(a_e5, b_e5, sa, sb, out_dtype=torch.bfloat16))
        elif mode == "row":
            sa = torch.ones(M, 1, device=dev, dtype=torch.float32)
            sb = torch.ones(1, N, device=dev, dtype=torch.float32)
            ms_e4 = bench_op(lambda: torch._scaled_mm(a_e4, b_e4, sa, sb, out_dtype=torch.bfloat16))
            ms_e5 = bench_op(lambda: torch._scaled_mm(a_e5, b_e5, sa, sb, out_dtype=torch.bfloat16))
        else:
            sa = torch.ones(M, K // 128, device=dev, dtype=torch.float32)
            sb = torch.ones(K // 128, N // 128, device=dev, dtype=torch.float32)
            ms_e4 = bench_op(
                lambda: F.scaled_mm(
                    a_e4, b_e4,
                    scale_a=sa, scale_recipe_a=F.ScalingType.BlockWise1x128,
                    scale_b=sb, scale_recipe_b=F.ScalingType.BlockWise128x128,
                    output_dtype=torch.bfloat16,
                )
            )
            ms_e5 = bench_op(
                lambda: F.scaled_mm(
                    a_e5, b_e5,
                    scale_a=sa, scale_recipe_a=F.ScalingType.BlockWise1x128,
                    scale_b=sb, scale_recipe_b=F.ScalingType.BlockWise128x128,
                    output_dtype=torch.bfloat16,
                )
            )

        tf_e4 = flops / (ms_e4 * 1e-3) / 1e12
        tf_e5 = flops / (ms_e5 * 1e-3) / 1e12
        speedup = tf_e4 / tf_eager

        print(
            f"{label:<26} | {tf_fp16:6.2f} TF | {tf_eager:6.2f} TF | {tf_e4:7.2f} TF | {tf_e5:7.2f} TF | {speedup:6.2f}x"
        )

        if label == "4096x4096x4096 (PT)":
            tf_4096_e4m3 = tf_e4
            tf_4096_e5m2 = tf_e5
        elif label == "4096x4096x4096 (Blk128)":
            tf_4096_blk = tf_e4

    print("-" * 86)
    print(
        f"4096^3 PT E4M3: {tf_4096_e4m3:.2f} TF | E5M2: {tf_4096_e5m2:.2f} TF | Blk128 E4M3: {tf_4096_blk:.2f} TF"
    )


if __name__ == "__main__":
    main()
