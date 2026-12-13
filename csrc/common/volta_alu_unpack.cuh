#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace volta_native {

// Pure INT32 ALU BF16 -> exponent-shifted FP16 conversion (ZERO FP16-pipe ops).
// Maps bf16 exponent E -> (E - E_shift) in FP16, where E_shift = E_max - 30.
// Underflowed / zero exponents flush cleanly to 0; Inf/NaN (E == 255) map to FP16 Inf/NaN.
__device__ __forceinline__ uint16_t bf16_to_shifted_fp16(uint16_t x, int E_shift) {
    uint32_t sign = static_cast<uint32_t>(x) & 0x8000u;
    uint32_t mag  = static_cast<uint32_t>(x) & 0x7FFFu;
    int exp_bf16  = static_cast<int>(mag >> 7);
    int exp_fp16  = exp_bf16 - E_shift;
    if (exp_bf16 == 0 || exp_fp16 <= 0) {
        return 0u;
    }
    if (exp_bf16 == 255) {
        uint32_t mant = (mag & 0x7Fu) << 3;
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (mant | 0x0200u) : 0u));
    }
    uint32_t shifted = (static_cast<uint32_t>(exp_fp16) << 10) | ((mag & 0x7Fu) << 3);
    return static_cast<uint16_t>(sign | shifted);
}

// Branchless pure INT32 ALU BF16 -> shifted FP16 (zero FP16-pipe ops, zero BSSY/BSYNC).
__device__ __forceinline__ uint32_t bf16_to_shifted_fp16_u32(uint32_t x, int shift_bits) {
    uint32_t mag  = x & 0x7FFFu;
    uint32_t sign = x & 0x8000u;
    int diff = static_cast<int>(mag) - shift_bits;
    bool valid = (mag >= 0x0080u) && (diff >= 0x0080);
    uint32_t out = valid ? (sign | (static_cast<uint32_t>(diff) << 3)) : 0u;
    return out;
}

// Vectorized 2x BF16 -> 2x shifted FP16 packed in uint32_t (pure INT32 ALU, zero BSSY/BSYNC).
__device__ __forceinline__ uint32_t bf16x2_to_shifted_fp16x2(uint32_t bf16x2, int E_shift) {
    int shift_bits = E_shift << 7;
    uint32_t lo = bf16_to_shifted_fp16_u32(bf16x2 & 0xFFFFu, shift_bits);
    uint32_t hi = bf16_to_shifted_fp16_u32(bf16x2 >> 16, shift_bits);
    return lo | (hi << 16);
}

// Construct exact power-of-two FP32 scale factor for a row/col with max BF16 exponent E_max in [0..254].
// True scale is 2^(E_max - 142). For E_max >= 16, this is a single normal FP32 power of two.
// For E_max in [1..15] (values < 1e-34), returns exact FP32 subnormal power of two.
__device__ __forceinline__ float make_pow2_scale(int E_max) {
    int d = E_max - 142;  // [-141, +112]
    uint32_t bits = (E_max <= 0) ? 0u
                  : (d >= -126)  ? (static_cast<uint32_t>(d + 127) << 23)
                                 : (1u << (d + 149));
    return __uint_as_float(bits);
}

// Round-to-nearest-even FP32 -> BF16 (pure INT32 ALU, handles NaN/Inf).
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float val) {
    uint32_t u = __float_as_uint(val);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN: force quiet NaN
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rn(float v0, float v1) {
    uint32_t b0 = f32_to_bf16_rn(v0);
    uint32_t b1 = f32_to_bf16_rn(v1);
    return b0 | (b1 << 16);
}

// ============================================================================
// Pure-INT32 ALU Zero-__hmul2 FP8 Unpackers (zero FP16-pipe ops, zero branches)
// ============================================================================

// Unpack 4x E5M2 bytes -> 4x FP16 (exact 1.0x, scale factor = 1.0f).
__device__ __forceinline__ uint2 fp8_e5m2x4_to_fp16x4(uint32_t packed4) {
    uint2 out;
    out.x = __byte_perm(packed4, 0u, 0x1404u);
    out.y = __byte_perm(packed4, 0u, 0x3424u);
    return out;
}

// Input has byte 0 in [15:8], byte 1 in [31:24], zeros in [7:0] and [23:16].
// Maps E4M3FN -> exact 2^-8 * FP16 for all 254 finite values (normals, subnormals, +-0).
__device__ __forceinline__ uint32_t fp8_e4m3x2_to_fp16x2_shifted(uint32_t packed_hi_bytes) {
    uint32_t u = packed_hi_bytes >> 1;
    uint32_t s = u & 0x40004000u;
    return u + s;
}

// Unpack 4x E4M3FN bytes -> 4x (2^-8 * FP16) (exact for normal, subnormal, and zero).
__device__ __forceinline__ uint2 fp8_e4m3x4_to_fp16x4_shifted(uint32_t packed4) {
    uint32_t t_lo = __byte_perm(packed4, 0u, 0x1404u);
    uint32_t t_hi = __byte_perm(packed4, 0u, 0x3424u);
    return make_uint2(fp8_e4m3x2_to_fp16x2_shifted(t_lo), fp8_e4m3x2_to_fp16x2_shifted(t_hi));
}

template <bool IS_E4M3>
__device__ __forceinline__ uint2 fp8x4_to_fp16x4(uint32_t packed4) {
    if constexpr (IS_E4M3) {
        return fp8_e4m3x4_to_fp16x4_shifted(packed4);
    } else {
        return fp8_e5m2x4_to_fp16x4(packed4);
    }
}

// Epilogue conversion helpers (outside inner K-loops only)
__device__ __forceinline__ uint16_t f32_to_fp16_rn(float val) {
    __half h = __float2half_rn(val);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ uint32_t f32x2_to_fp16x2_rn(float v0, float v1) {
    __half2 h2 = __floats2half2_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

}  // namespace volta_native
