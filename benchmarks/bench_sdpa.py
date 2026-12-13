"""Phase 4 SDPA benchmark: volta-native FlashAttention vs PyTorch MATH fallback."""

from __future__ import annotations

import statistics
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import volta_native


def _median_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def _peak_mb(fn, dev: torch.device) -> float:
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    out = fn()
    torch.cuda.synchronize(dev)
    peak = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
    del out
    return peak


def _pick_v100() -> torch.device:
    for i in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(i) == (7, 0):
            return torch.device(f"cuda:{i}")
    raise RuntimeError("No sm_70 GPU found")


def main() -> None:
    dev = _pick_v100()
    torch.cuda.set_device(dev)
    print(f"Benchmarking SDPA on {dev} ({torch.cuda.get_device_name(dev)})")
    print()

    configs = [
        (1, 16, 1024, 128),
        (1, 16, 2048, 128),
        (1, 16, 4096, 128),
        (1, 16, 8192, 128),
        (1, 4, 16384, 128),
        (1, 16, 16384, 128),
    ]

    rows = []
    for dt in (torch.bfloat16, torch.float16):
        dt_name = "BF16" if dt == torch.bfloat16 else "FP16"
        for is_causal in (False, True):
            for B, H, S, D in configs:
                q = torch.randn(B, H, S, D, device=dev, dtype=dt)
                k = torch.randn(B, H, S, D, device=dev, dtype=dt)
                v = torch.randn(B, H, S, D, device=dev, dtype=dt)

                volta_native.enable()
                v_ms = _median_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=is_causal))
                v_mb = _peak_mb(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=is_causal), dev)

                flops = (2.0 if is_causal else 4.0) * B * H * (S ** 2) * D
                v_tf = (flops / (v_ms * 1e-3)) / 1e12

                volta_native.disable()
                m_ms_str = "OOM"
                m_mb_str = "OOM"
                speedup_str = "N/A (OOM)"
                vram_red_str = "N/A"
                try:
                    with sdpa_kernel(SDPBackend.MATH):
                        m_ms = _median_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=is_causal))
                        m_mb = _peak_mb(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=is_causal), dev)
                    m_ms_str = f"{m_ms:.2f}"
                    m_mb_str = f"{m_mb:.1f}"
                    speedup_str = f"{m_ms / v_ms:.2f}x"
                    vram_red_str = f"{(1.0 - v_mb / m_mb) * 100.0:.1f}%"
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                finally:
                    volta_native.enable()

                del q, k, v
                torch.cuda.empty_cache()

                line = (
                    f"{dt_name:4s} | causal={str(is_causal):5s} | B={B} H={H:2d} S={S:5d} D={D} | "
                    f"volta={v_ms:6.2f} ms ({v_tf:5.1f} TF, {v_mb:6.1f} MB) | "
                    f"math={m_ms_str:>7s} ms ({m_mb_str:>7s} MB) | "
                    f"speedup={speedup_str:>9s} | vram_red={vram_red_str:>6s}"
                )
                print(line)
                rows.append((dt_name, is_causal, B, H, S, D, v_ms, v_tf, v_mb, m_ms_str, m_mb_str, speedup_str, vram_red_str))


if __name__ == "__main__":
    main()
