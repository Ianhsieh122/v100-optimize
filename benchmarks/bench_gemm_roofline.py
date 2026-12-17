"""Suite E: Unified GEMM Roofline Benchmark on Tesla V100 (sm_70).

Compares:
  1. Stock PyTorch FP16 TC
  2. Stock PyTorch BF16 (SIMT FP32 fallback)
  3. volta-native Virtual BF16
  4. volta-native FP8 (E4M3FN)
  5. volta-native NVFP4 (E2M1 + 1x16 E4M3FN + FP32 scale)
"""

from __future__ import annotations

import argparse
import gc
import torch
import comfy_kitchen as ck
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


def measure_peak_vram_mb(dev: torch.device, setup_and_run) -> tuple[float, float]:
    """Run setup_and_run() cleanly and return (median_ms, peak_vram_mb)."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    ms = setup_and_run()
    torch.cuda.synchronize(dev)
    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
    gc.collect()
    torch.cuda.empty_cache()
    return ms, peak_mb


def run_shape(dev: torch.device, label: str, M: int, N: int, K: int) -> dict:
    flops = 2.0 * M * N * K

    def run_fp16():
        a16 = torch.randn(M, K, device=dev, dtype=torch.float16)
        b16_t = torch.randn(N, K, device=dev, dtype=torch.float16).t()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        return bench_op(lambda: torch.mm(a16, b16_t))

    ms_fp16, vram_fp16 = measure_peak_vram_mb(dev, run_fp16)
    tf_fp16 = flops / (ms_fp16 * 1e-3) / 1e12

    def run_stock_bf16():
        a_bf = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        b_bf_t = torch.randn(N, K, device=dev, dtype=torch.bfloat16).t()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        volta_native.disable()
        try:
            w, it = (2, 5) if flops > 5e11 else (3, 15)
            return bench_op(lambda: torch.mm(a_bf, b_bf_t), warmups=w, iters=it)
        finally:
            volta_native.enable()

    ms_stock_bf, vram_stock_bf = measure_peak_vram_mb(dev, run_stock_bf16)
    tf_stock_bf = flops / (ms_stock_bf * 1e-3) / 1e12

    def run_volta_bf16():
        a_bf = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        b_bf_t = torch.randn(N, K, device=dev, dtype=torch.bfloat16).t()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        return bench_op(lambda: torch.mm(a_bf, b_bf_t))

    ms_vbf, vram_vbf = measure_peak_vram_mb(dev, run_volta_bf16)
    tf_vbf = flops / (ms_vbf * 1e-3) / 1e12

    def run_fp8():
        a16 = torch.randn(M, K, device=dev, dtype=torch.float16)
        b16 = torch.randn(N, K, device=dev, dtype=torch.float16)
        a8 = a16.to(torch.float8_e4m3fn)
        b8_t = b16.to(torch.float8_e4m3fn).t()
        del a16, b16
        sa = torch.tensor(1.0, device=dev, dtype=torch.float32)
        sb = torch.tensor(1.0, device=dev, dtype=torch.float32)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        return bench_op(lambda: torch._scaled_mm(a8, b8_t, sa, sb, out_dtype=torch.bfloat16))

    ms_fp8, vram_fp8 = measure_peak_vram_mb(dev, run_fp8)
    tf_fp8 = flops / (ms_fp8 * 1e-3) / 1e12

    def run_nvfp4():
        a16 = torch.randn(M, K, device=dev, dtype=torch.float16)
        b16 = torch.randn(N, K, device=dev, dtype=torch.float16)
        sa = (torch.amax(a16.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)
        sb = (torch.amax(b16.abs()).float() / (448.0 * 6.0)).clamp(min=1e-6)
        qa, bsa = ck.quantize_nvfp4(a16, sa, pad_16x=(M % 16 != 0))
        qb, bsb = ck.quantize_nvfp4(b16, sb, pad_16x=(N % 16 != 0))
        del a16, b16
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        return bench_op(lambda: ck.scaled_mm_nvfp4(qa, qb, sa, sb, bsa, bsb, out_dtype=torch.bfloat16))

    ms_nv4, vram_nv4 = measure_peak_vram_mb(dev, run_nvfp4)
    tf_nv4 = flops / (ms_nv4 * 1e-3) / 1e12

    return {
        "label": label,
        "M": M,
        "N": N,
        "K": K,
        "fp16": (ms_fp16, tf_fp16, vram_fp16),
        "stock_bf16": (ms_stock_bf, tf_stock_bf, vram_stock_bf),
        "volta_bf16": (ms_vbf, tf_vbf, vram_vbf),
        "fp8": (ms_fp8, tf_fp8, vram_fp8),
        "nvfp4": (ms_nv4, tf_nv4, vram_nv4),
    }


def _print_table(title: str, rows: list[dict]) -> None:
    print(f"\n### {title}")
    print(
        "| Shape (`M×N×K`) | Stock FP16 TC | Stock BF16 (SIMT) | `volta-native` BF16 | `volta-native` FP8 | `volta-native` NVFP4 | BF16 Speedup | FP8 % FP16 | Peak VRAM (BF16 / FP8 / NVFP4 MB) |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        ms16, tf16, _ = r["fp16"]
        mss, tfs, _ = r["stock_bf16"]
        msv, tfv, vrv = r["volta_bf16"]
        ms8, tf8, vr8 = r["fp8"]
        ms4, tf4, vr4 = r["nvfp4"]
        sp_bf = tfv / max(tfs, 1e-9)
        pct_fp8 = (tf8 / max(tf16, 1e-9)) * 100.0
        print(
            f"| `{r['label']}` | "
            f"{ms16:.3f} ms ({tf16:.1f} TF) | "
            f"{mss:.3f} ms ({tfs:.1f} TF) | "
            f"**{msv:.3f} ms ({tfv:.1f} TF)** | "
            f"**{ms8:.3f} ms ({tf8:.1f} TF)** | "
            f"**{ms4:.3f} ms ({tf4:.1f} TF)** | "
            f"**{sp_bf:.2f}×** | "
            f"{pct_fp8:.1f}% | "
            f"{vrv:.1f} / {vr8:.1f} / {vr4:.1f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    assert torch.cuda.get_device_capability(dev) == (7, 0), f"Expected sm_70, got {torch.cuda.get_device_capability(dev)}"
    print(f"Device: {torch.cuda.get_device_name(dev)} ({dev})")

    square_shapes = [
        ("4096×4096×4096", 4096, 4096, 4096),
    ]

    diffusion_shapes = []
    for M in (1024, 4096, 16384):
        for N, K in ((3072, 3072), (12288, 3072), (3072, 12288), (5120, 13824)):
            diffusion_shapes.append((f"{M}×{N}×{K}", M, N, K))

    llm_shapes = []
    for M in (1, 8, 32, 512, 2048):
        for N, K in ((4096, 4096), (14336, 4096), (5120, 17408)):
            llm_shapes.append((f"{M}×{N}×{K}", M, N, K))

    sq_rows = [run_shape(dev, lbl, m, n, k) for lbl, m, n, k in square_shapes]
    diff_rows = [run_shape(dev, lbl, m, n, k) for lbl, m, n, k in diffusion_shapes]
    llm_rows = [run_shape(dev, lbl, m, n, k) for lbl, m, n, k in llm_shapes]

    _print_table("Square Reference Shape", sq_rows)
    _print_table("Diffusion Shapes (FLUX / Wan / DiT)", diff_rows)
    _print_table("LLM Prefill & Decode Shapes", llm_rows)


if __name__ == "__main__":
    main()
