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

// ============================================================================
// Pure-ALU NVFP4 (E2M1 + 1x16 E4M3FN SWIZZLE_32_4_4) Unpack & Quant Helpers
// ============================================================================

// Exact flat byte offset matching comfy_kitchen.float_utils.to_blocked (SWIZZLE_32_4_4).
__device__ __forceinline__ int64_t swizzle_32_4_4_offset(int r, int c, int n_col_blocks) {
    int64_t tile_idx = static_cast<int64_t>(r >> 7) * n_col_blocks + (c >> 2);
    return (tile_idx << 9) | ((r & 31) << 4) | (((r >> 5) & 3) << 2) | (c & 3);
}

// Bit-exact E4M3FN -> FP32 for all 254 finite codes (pure INT32 ALU + FP32, zero FP16 pipe).
__device__ __forceinline__ float e4m3_to_f32_fast(uint32_t b) {
    uint32_t sign = (b & 0x80u) << 24;
    uint32_t mag  = b & 0x7Fu;
    if (mag >= 8u) {
        return __uint_as_float(sign | ((mag + (120u << 3)) << 20));
    }
    float sub = static_cast<float>(mag) * 0.001953125f;  // 2^-9
    return __uint_as_float(__float_as_uint(sub) | sign);
}

// Bit-exact E4M3FN * 0.25f -> FP32 for all 254 finite codes (branchless, zero F2F/HMUL2).
__device__ __forceinline__ float e4m3_to_f32_x025(uint32_t b) {
    uint32_t sign = (b & 0x80u) << 24;
    uint32_t mag  = b & 0x7Fu;
    float norm_f = __uint_as_float(sign | ((mag + (118u << 3)) << 20));
    float sub_f  = __uint_as_float(__float_as_uint(static_cast<float>(mag) * 0.00048828125f) | sign);
    return (mag >= 8u) ? norm_f : sub_f;
}

// Pure INT32 ALU E2M1 nibble -> exact 4.0f * E2M1(nib) in FP32 (+-{0, 2, 4, 6, 8, 12, 16, 24}).
__device__ __forceinline__ float e2m1_nibble_to_f32_x4(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag  = nib & 7u;
    uint32_t f_bits = (mag >= 2u) ? (0x40000000u | (mag << 22)) : (mag << 30);
    return __uint_as_float(sign | f_bits);
}

// Unpack 8 packed E2M1 elements (1 uint32_t word = 4 bytes) + pre-scaled float s -> 8 scaled FP16 (uint4).
template <bool HI_FIRST>
__device__ __forceinline__ uint4 nvfp4_u1_to_scaled_fp16_u4(uint32_t word, float s) {
    uint32_t p[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t n0 = HI_FIRST ? ((word >> (i * 8 + 4)) & 0xFu) : ((word >> (i * 8)) & 0xFu);
        uint32_t n1 = HI_FIRST ? ((word >> (i * 8)) & 0xFu) : ((word >> (i * 8 + 4)) & 0xFu);
        float f0 = e2m1_nibble_to_f32_x4(n0) * s;
        float f1 = e2m1_nibble_to_f32_x4(n1) * s;
        __half2 h2 = __floats2half2_rn(f0, f1);
        p[i] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    return make_uint4(p[0], p[1], p[2], p[3]);
}

// Unpack 16 packed E2M1 elements (uint2 = 8 bytes) + 1 E4M3FN scale -> 16 exact scaled FP16 (2 x uint4).
// Zero HMUL2/HFMA2/HADD2; scaling runs on FP32 FMA pipe, conversion via F2F.F16.F32.
template <bool HI_FIRST>
__device__ __forceinline__ void nvfp4_u2_to_scaled_fp16_u4x2(
    uint2 packed, uint32_t scale_e4m3_byte, uint4& out0, uint4& out1
) {
    float s = e4m3_to_f32_x025(scale_e4m3_byte);
    out0 = nvfp4_u1_to_scaled_fp16_u4<HI_FIRST>(packed.x, s);
    out1 = nvfp4_u1_to_scaled_fp16_u4<HI_FIRST>(packed.y, s);
}

// Branchless IEEE-754 RNE quantization to E2M1 matching comfy_kitchen._f32_to_floatx_unpacked(x, 2, 1).
__device__ __forceinline__ uint32_t f32_to_e2m1_rn(float val) {
    uint32_t u = __float_as_uint(val);
    uint32_t sign = (u >> 28) & 8u;
    float a = fabsf(val);
    uint32_t code = static_cast<uint32_t>(a > 0.25f)
                  + static_cast<uint32_t>(a >= 0.75f)
                  + static_cast<uint32_t>(a > 1.25f)
                  + static_cast<uint32_t>(a >= 1.75f)
                  + static_cast<uint32_t>(a > 2.5f)
                  + static_cast<uint32_t>(a >= 3.5f)
                  + static_cast<uint32_t>(a > 5.0f);
    return sign | code;
}

// 4-instruction xorshift32 PRNG for software stochastic rounding.
__device__ __forceinline__ uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

// Unbiased stochastic rounding to E2M1 over {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
__device__ __forceinline__ uint32_t f32_to_e2m1_sr(float val, uint32_t& rng_state) {
    uint32_t u = __float_as_uint(val);
    uint32_t sign = (u >> 28) & 8u;
    float a = fabsf(val);
    uint32_t r = xorshift32(rng_state);
    if (a >= 6.0f) {
        return sign | 7u;
    }
    uint32_t base_code;
    float lo, inv_span;
    if (a < 2.0f) {
        // Steps of 0.5: [0, 0.5, 1.0, 1.5, 2.0)
        float scaled = a * 2.0f;
        base_code = static_cast<uint32_t>(scaled);
        lo = static_cast<float>(base_code) * 0.5f;
        inv_span = 2.0f;
    } else if (a < 4.0f) {
        // Steps of 1.0: [2.0, 3.0, 4.0)
        base_code = (a < 3.0f) ? 4u : 5u;
        lo = (a < 3.0f) ? 2.0f : 3.0f;
        inv_span = 1.0f;
    } else {
        // [4.0, 6.0)
        base_code = 6u;
        lo = 4.0f;
        inv_span = 0.5f;
    }
    float prob = (a - lo) * inv_span;
    float rand_u = static_cast<float>(r & 0xFFFFFFu) * (1.0f / 16777216.0f);
    uint32_t code = base_code + static_cast<uint32_t>(rand_u < prob);
    return sign | code;
}

}  // namespace volta_native
