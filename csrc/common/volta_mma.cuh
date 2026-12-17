#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace volta_native {

// Volta (sm_70) HMMA.884 inline PTX wrappers.
// A warp executes 4 independent 8x8x4 tiles (forming a 16x16x4 warp tile):
//   tile_id = (lane >> 2) & 3 -> tile_r = (tile_id >> 1) * 8, tile_c = (tile_id & 1) * 8
//   half_t  = (lane >> 4) & 1
//
// Accumulator D[8] mapping:
//   row(reg) = tile_r + half_t * 4 + (lane & 1) + (reg & 2)
//   col(reg) = tile_c + (reg & 4) + (lane & 2) + (reg & 1)
//   (reg 0,1), (reg 2,3), (reg 4,5), (reg 6,7) are contiguous float2 pairs.

__device__ __forceinline__ void mma_m8n8k4_row_col_f32(
    float* d, const uint32_t* a, const uint32_t* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
          "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));
}

__device__ __forceinline__ void mma_m8n8k4_row_row_f32(
    float* d, const uint32_t* a, const uint32_t* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
          "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));
}

__device__ __forceinline__ void mma_m8n8k4_col_col_f32(
    float* d, const uint32_t* a, const uint32_t* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.col.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
          "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));
}

__device__ __forceinline__ void mma_m8n8k4_col_row_f32(
    float* d, const uint32_t* a, const uint32_t* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
          "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));
}

// Volta HMMA.884 with FP16 accumulation (4 packed f16x2 regs per 16x16 warp tile = half acc regs).
// Verified accumulator D[4] (8 contiguous FP16 elements in a single row):
//   row      = tile_r + half_t * 4 + (lane & 3)
//   col(i,h) = tile_c + i * 2 + h   for i in 0..3, h in 0..1 (lo/hi half of D[i])
__device__ __forceinline__ void mma_m8n8k4_row_col_f16(
    uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16 "
        "{%0, %1, %2, %3}, "
        "{%4, %5}, {%6, %7}, "
        "{%8, %9, %10, %11};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

}  // namespace volta_native
