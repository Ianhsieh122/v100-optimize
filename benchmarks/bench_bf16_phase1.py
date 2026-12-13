"""Phase 1 Virtual BF16 Roofline Benchmark on Tesla V100 (sm_70)."""

from __future__ import annotations

import torch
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
        ("4096x4096x4096 (NN)", 4096, 4096, 4096, False),
        ("4096x4096x4096 (NT)", 4096, 4096, 4096, True),
        ("8192x8192x8192 (NT)", 8192, 8192, 8192, True),
        ("DiT 4096x3072x3072", 4096, 3072, 3072, True),
        ("DiT 4096x12288x3072", 4096, 12288, 3072, True),
        ("DiT 16384x3072x3072", 16384, 3072, 3072, True),
        ("LLM 512x4096x4096", 512, 4096, 4096, True),
        ("LLM 2048x4096x4096", 2048, 4096, 4096, True),
        ("LLM 2048x14336x4096", 2048, 14336, 4096, True),
    ]

    print(
        f"{'Shape':<24} | {'FP16 TC':>10} | {'Stock BF16':>10} | {'Volta BF16':>10} | {'Speedup':>8}"
    )
    print("-" * 74)

    tflops_4096_nn = 0.0
    tflops_4096_nt = 0.0

    for label, M, N, K, nt in shapes:
        flops = 2.0 * M * N * K
        a16 = torch.randn(M, K, device=dev, dtype=torch.float16)
        b16 = torch.randn(N, K, device=dev, dtype=torch.float16).t() if nt else torch.randn(K, N, device=dev, dtype=torch.float16)

        a_bf = a16.bfloat16()
        b_bf = torch.randn(N, K, device=dev, dtype=torch.bfloat16).t() if nt else b16.bfloat16()

        ms_fp16 = bench_op(lambda: torch.mm(a16, b16))
        tf_fp16 = flops / (ms_fp16 * 1e-3) / 1e12

        volta_native.disable()
        ms_stock_bf = bench_op(lambda: torch.mm(a_bf, b_bf), warmups=3, iters=10)
        tf_stock_bf = flops / (ms_stock_bf * 1e-3) / 1e12

        volta_native.enable()
        ms_volta_bf = bench_op(lambda: torch.mm(a_bf, b_bf))
        tf_volta_bf = flops / (ms_volta_bf * 1e-3) / 1e12

        speedup = tf_volta_bf / tf_stock_bf
        print(
            f"{label:<24} | {tf_fp16:7.2f} TF | {tf_stock_bf:7.2f} TF | {tf_volta_bf:7.2f} TF | {speedup:6.2f}x"
        )

        if label == "4096x4096x4096 (NN)":
            tflops_4096_nn = tf_volta_bf
        elif label == "4096x4096x4096 (NT)":
            tflops_4096_nt = tf_volta_bf

    print("-" * 74)
    print(f"4096^3 NN: {tflops_4096_nn:.2f} TFLOPS | 4096^3 NT: {tflops_4096_nt:.2f} TFLOPS")


if __name__ == "__main__":
    main()
