#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "volta_alu_unpack.cuh"

namespace volta_native {

namespace {

template <int IN_DTYPE>
__device__ __forceinline__ float load_as_f32_nv4(const void* src, int64_t idx) {
    if constexpr (IN_DTYPE == 0) {
        return bf16_to_f32(reinterpret_cast<const uint16_t*>(src)[idx]);
    } else if constexpr (IN_DTYPE == 1) {
        return fp16_to_f32(reinterpret_cast<const uint16_t*>(src)[idx]);
    } else {
        return reinterpret_cast<const float*>(src)[idx];
    }
}

template <int OUT_DTYPE>
__device__ __forceinline__ void store_from_f32_nv4(void* dst, int64_t idx, float v) {
    if constexpr (OUT_DTYPE == 0) {
        reinterpret_cast<uint16_t*>(dst)[idx] = f32_to_bf16_rn(v);
    } else if constexpr (OUT_DTYPE == 1) {
        reinterpret_cast<uint16_t*>(dst)[idx] = f32_to_fp16_rn(v);
    } else {
        reinterpret_cast<float*>(dst)[idx] = v;
    }
}

template <int IN_DTYPE, bool HI_FIRST, bool USE_SR>
__global__ void quantize_nvfp4_kernel(
    const void* __restrict__ src,
    const float* __restrict__ per_tensor_scale_ptr,
    uint8_t* __restrict__ qx,
    uint8_t* __restrict__ block_scales,
    float epsilon,
    int orig_rows, int orig_cols,
    int padded_rows, int padded_cols,
    uint32_t seed
) {
    int blocks_per_row = padded_cols >> 4;
    int64_t total_blocks = static_cast<int64_t>(padded_rows) * blocks_per_row;
    int64_t block_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block_idx >= total_blocks) return;

    int r = static_cast<int>(block_idx / blocks_per_row);
    int kb = static_cast<int>(block_idx - static_cast<int64_t>(r) * blocks_per_row);
    int c_base = kb << 4;

    float vals[16];
    if (r < orig_rows && (c_base + 16) <= orig_cols && ((orig_cols & 15) == 0)) {
        int64_t elem_off = static_cast<int64_t>(r) * orig_cols + c_base;
        if constexpr (IN_DTYPE == 0 || IN_DTYPE == 1) {
            const uint4* s4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint16_t*>(src) + elem_off);
            uint4 v0 = s4[0];
            uint4 v1 = s4[1];
            const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&v0);
            const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&v1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                vals[j]     = (IN_DTYPE == 0) ? bf16_to_f32(p0[j]) : fp16_to_f32(p0[j]);
                vals[j + 8] = (IN_DTYPE == 0) ? bf16_to_f32(p1[j]) : fp16_to_f32(p1[j]);
            }
        } else {
            const float4* s4 = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(src) + elem_off);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 fv = s4[i];
                vals[i * 4 + 0] = fv.x;
                vals[i * 4 + 1] = fv.y;
                vals[i * 4 + 2] = fv.z;
                vals[i * 4 + 3] = fv.w;
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int c = c_base + j;
            vals[j] = (r < orig_rows && c < orig_cols)
                ? load_as_f32_nv4<IN_DTYPE>(src, static_cast<int64_t>(r) * orig_cols + c)
                : 0.0f;
        }
    }

    float max_abs = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        max_abs = fmaxf(max_abs, fabsf(vals[j]));
    }

    float per_tensor_scale = *per_tensor_scale_ptr;
    float denom = per_tensor_scale + epsilon;
    float block_scale = __fdiv_rn(max_abs, 6.0f);
    float scaled_bs = (denom != 0.0f) ? __fdiv_rn(block_scale, denom) : 0.0f;
    float clamped_bs = fminf(448.0f, scaled_bs);
    uint8_t s_fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped_bs, __NV_SATFINITE, __NV_E4M3));

    int n_col_blocks = (blocks_per_row + 3) >> 2;
    block_scales[swizzle_32_4_4_offset(r, kb, n_col_blocks)] = s_fp8;

    float total_scale = per_tensor_scale * e4m3_to_f32_fast(s_fp8);
    union {
        uint2 u2;
        uint8_t bytes[8];
    } out_pack;

    if (total_scale == 0.0f) {
        out_pack.u2 = make_uint2(0u, 0u);
    } else {
        uint32_t rng = seed ^ (static_cast<uint32_t>(block_idx) * 747796405u + 2891336453u);
        if (rng == 0u) rng = 0x9E3779B9u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v0 = fminf(6.0f, fmaxf(-6.0f, __fdiv_rn(vals[j * 2 + 0], total_scale)));
            float v1 = fminf(6.0f, fmaxf(-6.0f, __fdiv_rn(vals[j * 2 + 1], total_scale)));
            uint32_t n0, n1;
            if constexpr (USE_SR) {
                n0 = f32_to_e2m1_sr(v0, rng);
                n1 = f32_to_e2m1_sr(v1, rng);
            } else {
                n0 = f32_to_e2m1_rn(v0);
                n1 = f32_to_e2m1_rn(v1);
            }
            out_pack.bytes[j] = HI_FIRST
                ? static_cast<uint8_t>((n0 << 4) | n1)
                : static_cast<uint8_t>((n1 << 4) | n0);
        }
    }

    int64_t qx_off = static_cast<int64_t>(r) * (padded_cols >> 1) + (kb << 3);
    *reinterpret_cast<uint2*>(qx + qx_off) = out_pack.u2;
}

template <int OUT_DTYPE, bool HI_FIRST>
__global__ void dequantize_nvfp4_kernel(
    const uint8_t* __restrict__ qx,
    const float* __restrict__ per_tensor_scale_ptr,
    const uint8_t* __restrict__ block_scales,
    void* __restrict__ dst,
    int num_rows, int num_cols
) {
    int blocks_per_row = num_cols >> 4;
    int64_t total_blocks = static_cast<int64_t>(num_rows) * blocks_per_row;
    int64_t block_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block_idx >= total_blocks) return;

    int r = static_cast<int>(block_idx / blocks_per_row);
    int kb = static_cast<int>(block_idx - static_cast<int64_t>(r) * blocks_per_row);
    int n_col_blocks = (blocks_per_row + 3) >> 2;

    int64_t qx_off = static_cast<int64_t>(r) * (num_cols >> 1) + (kb << 3);
    union {
        uint2 u2;
        uint8_t bytes[8];
    } in_pack;
    in_pack.u2 = *reinterpret_cast<const uint2*>(qx + qx_off);

    uint32_t s_fp8 = block_scales[swizzle_32_4_4_offset(r, kb, n_col_blocks)];
    float total_scale_x025 = (*per_tensor_scale_ptr) * e4m3_to_f32_x025(s_fp8);

    float out_f[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t b = in_pack.bytes[j];
        uint32_t n0 = HI_FIRST ? ((b >> 4) & 0xFu) : (b & 0xFu);
        uint32_t n1 = HI_FIRST ? (b & 0xFu) : ((b >> 4) & 0xFu);
        out_f[j * 2 + 0] = e2m1_nibble_to_f32_x4(n0) * total_scale_x025;
        out_f[j * 2 + 1] = e2m1_nibble_to_f32_x4(n1) * total_scale_x025;
    }

    int64_t dst_off = static_cast<int64_t>(r) * num_cols + (kb << 4);
    if constexpr (OUT_DTYPE == 0 || OUT_DTYPE == 1) {
        union {
            uint4 u4[2];
            uint16_t vals[16];
        } out_pack;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out_pack.vals[j] = (OUT_DTYPE == 0) ? f32_to_bf16_rn(out_f[j]) : f32_to_fp16_rn(out_f[j]);
        }
        uint4* d4 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(dst) + dst_off);
        d4[0] = out_pack.u4[0];
        d4[1] = out_pack.u4[1];
    } else {
        float4* d4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(dst) + dst_off);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            d4[i] = make_float4(out_f[i * 4 + 0], out_f[i * 4 + 1], out_f[i * 4 + 2], out_f[i * 4 + 3]);
        }
    }
}

template <int DTYPE>
__global__ void hadamard_transform_16_kernel(
    const void* __restrict__ src,
    const float* __restrict__ signs,
    void* __restrict__ dst,
    int64_t total_blocks
) {
    int64_t block_idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 4;
    const bool valid = block_idx < total_blocks;

    int lane16 = threadIdx.x & 15;
    int64_t idx = valid ? (block_idx * 16 + lane16) : 0;
    float v = valid ? load_as_f32_nv4<DTYPE>(src, idx) : 0.0f;
    if (valid && signs != nullptr) {
        v *= signs[lane16];
    }

    #pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = ((lane16 & mask) == 0) ? (v + other) : (other - v);
    }

    v *= 0.25f;
    if (valid) {
        store_from_f32_nv4<DTYPE>(dst, idx, v);
    }
}

template <int IN_DTYPE, bool HI_FIRST, bool USE_SR>
void launch_quant_nv4_typed(
    const void* src, const float* per_tensor_scale,
    uint8_t* qx, uint8_t* block_scales,
    float epsilon, int orig_rows, int orig_cols, int padded_rows, int padded_cols,
    uint32_t seed, cudaStream_t stream
) {
    int64_t total_blocks = static_cast<int64_t>(padded_rows) * (padded_cols >> 4);
    if (total_blocks <= 0) return;
    constexpr int kThreads = 128;
    int blocks = static_cast<int>((total_blocks + kThreads - 1) / kThreads);
    quantize_nvfp4_kernel<IN_DTYPE, HI_FIRST, USE_SR><<<blocks, kThreads, 0, stream>>>(
        src, per_tensor_scale, qx, block_scales, epsilon,
        orig_rows, orig_cols, padded_rows, padded_cols, seed);
}

template <int OUT_DTYPE, bool HI_FIRST>
void launch_dequant_nv4_typed(
    const uint8_t* qx, const float* per_tensor_scale, const uint8_t* block_scales,
    void* dst, int num_rows, int num_cols, cudaStream_t stream
) {
    int64_t total_blocks = static_cast<int64_t>(num_rows) * (num_cols >> 4);
    if (total_blocks <= 0) return;
    constexpr int kThreads = 128;
    int blocks = static_cast<int>((total_blocks + kThreads - 1) / kThreads);
    dequantize_nvfp4_kernel<OUT_DTYPE, HI_FIRST><<<blocks, kThreads, 0, stream>>>(
        qx, per_tensor_scale, block_scales, dst, num_rows, num_cols);
}

}  // namespace

void launch_quantize_nvfp4_raw(
    const void* src, const float* per_tensor_scale,
    uint8_t* qx, uint8_t* block_scales,
    float epsilon, int orig_rows, int orig_cols, int padded_rows, int padded_cols,
    int in_dtype, bool hi_first, bool use_sr, uint32_t seed, cudaStream_t stream
) {
    auto dispatch_sr = [&](auto dt_tag, auto hf_tag) {
        constexpr int DT = decltype(dt_tag)::value;
        constexpr bool HF = decltype(hf_tag)::value;
        if (use_sr) {
            launch_quant_nv4_typed<DT, HF, true>(
                src, per_tensor_scale, qx, block_scales, epsilon,
                orig_rows, orig_cols, padded_rows, padded_cols, seed, stream);
        } else {
            launch_quant_nv4_typed<DT, HF, false>(
                src, per_tensor_scale, qx, block_scales, epsilon,
                orig_rows, orig_cols, padded_rows, padded_cols, seed, stream);
        }
    };
    auto dispatch_hf = [&](auto dt_tag) {
        if (hi_first) dispatch_sr(dt_tag, std::true_type{});
        else          dispatch_sr(dt_tag, std::false_type{});
    };
    if (in_dtype == 0)      dispatch_hf(std::integral_constant<int, 0>{});
    else if (in_dtype == 1) dispatch_hf(std::integral_constant<int, 1>{});
    else                    dispatch_hf(std::integral_constant<int, 2>{});
}

void launch_dequantize_nvfp4_raw(
    const uint8_t* qx, const float* per_tensor_scale, const uint8_t* block_scales,
    void* dst, int num_rows, int num_cols,
    int out_dtype, bool hi_first, cudaStream_t stream
) {
    if (hi_first) {
        if (out_dtype == 0)      launch_dequant_nv4_typed<0, true>(qx, per_tensor_scale, block_scales, dst, num_rows, num_cols, stream);
        else if (out_dtype == 1) launch_dequant_nv4_typed<1, true>(qx, per_tensor_scale, block_scales, dst, num_rows, num_cols, stream);
        else                     launch_dequant_nv4_typed<2, true>(qx, per_tensor_scale, block_scales, dst, num_rows, num_cols, stream);
    } else {
        if (out_dtype == 0)      launch_dequant_nv4_typed<0, false>(qx, per_tensor_scale, block_scales, dst, num_rows, num_cols, stream);
        else if (out_dtype == 1) launch_dequant_nv4_typed<1, false>(qx, per_tensor_scale, block_scales, dst, num_rows, num_cols, stream);
        else                     launch_dequant_nv4_typed<2, false>(qx, per_tensor_scale, block_scales, dst, num_rows, num_cols, stream);
    }
}

void launch_hadamard_transform_16_raw(
    const void* src, const float* signs, void* dst,
    int64_t numel, int dtype_code, cudaStream_t stream
) {
    int64_t total_blocks = numel >> 4;
    if (total_blocks <= 0) return;
    constexpr int kThreads = 128;
    int blocks = static_cast<int>((total_blocks * 16 + kThreads - 1) / kThreads);
    if (dtype_code == 0) {
        hadamard_transform_16_kernel<0><<<blocks, kThreads, 0, stream>>>(src, signs, dst, total_blocks);
    } else if (dtype_code == 1) {
        hadamard_transform_16_kernel<1><<<blocks, kThreads, 0, stream>>>(src, signs, dst, total_blocks);
    } else {
        hadamard_transform_16_kernel<2><<<blocks, kThreads, 0, stream>>>(src, signs, dst, total_blocks);
    }
}

}  // namespace volta_native
