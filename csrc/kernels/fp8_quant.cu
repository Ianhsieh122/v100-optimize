#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "volta_alu_unpack.cuh"

namespace volta_native {

namespace {

template <int IN_DTYPE>
__device__ __forceinline__ float load_as_f32(const void* src, int64_t idx) {
    if constexpr (IN_DTYPE == 0) {
        return bf16_to_f32(reinterpret_cast<const uint16_t*>(src)[idx]);
    } else if constexpr (IN_DTYPE == 1) {
        return fp16_to_f32(reinterpret_cast<const uint16_t*>(src)[idx]);
    } else {
        return reinterpret_cast<const float*>(src)[idx];
    }
}

template <bool OUT_E4M3>
__device__ __forceinline__ uint8_t f32_to_fp8_sat(float val_f32, float scale) {
    constexpr float kFP8Max = OUT_E4M3 ? 448.0f : 57344.0f;
    float scaled = val_f32 / scale;
    float clamped = fminf(kFP8Max, fmaxf(-kFP8Max, scaled));
    if constexpr (OUT_E4M3) {
        return static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
    } else {
        return static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E5M2));
    }
}

template <bool IN_E4M3>
__device__ __forceinline__ float fp8_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(b, IN_E4M3 ? __NV_E4M3 : __NV_E5M2);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

template <int IN_DTYPE, bool OUT_E4M3>
__global__ void quantize_fp8_vec16_kernel(
    const void* __restrict__ src,
    uint8_t* __restrict__ dst,
    const float* __restrict__ scale_ptr,
    int64_t numel
) {
    int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 16;
    if (idx >= numel) return;

    float scale = *scale_ptr;
    if (idx + 16 <= numel) {
        union {
            uint4 u4;
            uint8_t bytes[16];
        } out_pack;

        if constexpr (IN_DTYPE == 0 || IN_DTYPE == 1) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src) + (idx >> 3);
            uint4 v0 = s4[0];
            uint4 v1 = s4[1];
            const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&v0);
            const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&v1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float f0 = (IN_DTYPE == 0) ? bf16_to_f32(p0[j]) : fp16_to_f32(p0[j]);
                float f1 = (IN_DTYPE == 0) ? bf16_to_f32(p1[j]) : fp16_to_f32(p1[j]);
                out_pack.bytes[j]     = f32_to_fp8_sat<OUT_E4M3>(f0, scale);
                out_pack.bytes[j + 8] = f32_to_fp8_sat<OUT_E4M3>(f1, scale);
            }
        } else {
            const float4* s4 = reinterpret_cast<const float4*>(src) + (idx >> 2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 fv = s4[i];
                out_pack.bytes[i * 4 + 0] = f32_to_fp8_sat<OUT_E4M3>(fv.x, scale);
                out_pack.bytes[i * 4 + 1] = f32_to_fp8_sat<OUT_E4M3>(fv.y, scale);
                out_pack.bytes[i * 4 + 2] = f32_to_fp8_sat<OUT_E4M3>(fv.z, scale);
                out_pack.bytes[i * 4 + 3] = f32_to_fp8_sat<OUT_E4M3>(fv.w, scale);
            }
        }
        *reinterpret_cast<uint4*>(dst + idx) = out_pack.u4;
    } else {
        for (int64_t i = idx; i < numel; ++i) {
            dst[i] = f32_to_fp8_sat<OUT_E4M3>(load_as_f32<IN_DTYPE>(src, i), scale);
        }
    }
}

template <int IN_DTYPE, bool OUT_E4M3>
__global__ void quantize_fp8_scalar_kernel(
    const void* __restrict__ src,
    uint8_t* __restrict__ dst,
    const float* __restrict__ scale_ptr,
    int64_t numel
) {
    float scale = *scale_ptr;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += stride) {
        dst[i] = f32_to_fp8_sat<OUT_E4M3>(load_as_f32<IN_DTYPE>(src, i), scale);
    }
}

template <bool IN_E4M3, int OUT_DTYPE>
__device__ __forceinline__ void store_from_f32(void* dst, int64_t idx, float v) {
    if constexpr (OUT_DTYPE == 0) {
        reinterpret_cast<uint16_t*>(dst)[idx] = f32_to_bf16_rn(v);
    } else if constexpr (OUT_DTYPE == 1) {
        reinterpret_cast<uint16_t*>(dst)[idx] = f32_to_fp16_rn(v);
    } else {
        reinterpret_cast<float*>(dst)[idx] = v;
    }
}

template <bool IN_E4M3, int OUT_DTYPE>
__global__ void dequantize_fp8_vec8_kernel(
    const uint8_t* __restrict__ src,
    void* __restrict__ dst,
    const float* __restrict__ scale_ptr,
    int64_t numel
) {
    int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (idx >= numel) return;

    float scale = *scale_ptr;
    if (idx + 8 <= numel) {
        union {
            uint2 u2;
            uint8_t bytes[8];
        } in_pack;
        in_pack.u2 = *reinterpret_cast<const uint2*>(src + idx);

        if constexpr (OUT_DTYPE == 0 || OUT_DTYPE == 1) {
            union {
                uint4 u4;
                uint16_t vals[8];
            } out_pack;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float res = fp8_to_f32<IN_E4M3>(in_pack.bytes[j]) * scale;
                out_pack.vals[j] = (OUT_DTYPE == 0) ? f32_to_bf16_rn(res) : f32_to_fp16_rn(res);
            }
            *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(dst) + idx) = out_pack.u4;
        } else {
            union {
                float4 f4[2];
                float vals[8];
            } out_pack;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_pack.vals[j] = fp8_to_f32<IN_E4M3>(in_pack.bytes[j]) * scale;
            }
            float4* d4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(dst) + idx);
            d4[0] = out_pack.f4[0];
            d4[1] = out_pack.f4[1];
        }
    } else {
        for (int64_t i = idx; i < numel; ++i) {
            float res = fp8_to_f32<IN_E4M3>(src[i]) * scale;
            store_from_f32<IN_E4M3, OUT_DTYPE>(dst, i, res);
        }
    }
}

template <bool IN_E4M3, int OUT_DTYPE>
__global__ void dequantize_fp8_scalar_kernel(
    const uint8_t* __restrict__ src,
    void* __restrict__ dst,
    const float* __restrict__ scale_ptr,
    int64_t numel
) {
    float scale = *scale_ptr;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += stride) {
        float res = fp8_to_f32<IN_E4M3>(src[i]) * scale;
        store_from_f32<IN_E4M3, OUT_DTYPE>(dst, i, res);
    }
}

template <int IN_DTYPE, bool OUT_E4M3>
void launch_quant_typed(
    const void* src, uint8_t* dst, const float* scale, int64_t numel, cudaStream_t stream
) {
    constexpr int kThreads = 128;
    bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
    if (aligned) {
        int blocks = static_cast<int>((numel + (kThreads * 16) - 1) / (kThreads * 16));
        quantize_fp8_vec16_kernel<IN_DTYPE, OUT_E4M3><<<blocks, kThreads, 0, stream>>>(src, dst, scale, numel);
    } else {
        int blocks = static_cast<int>(min(int64_t(65535), (numel + kThreads - 1) / kThreads));
        quantize_fp8_scalar_kernel<IN_DTYPE, OUT_E4M3><<<blocks, kThreads, 0, stream>>>(src, dst, scale, numel);
    }
}

template <bool IN_E4M3, int OUT_DTYPE>
void launch_dequant_typed(
    const uint8_t* src, void* dst, const float* scale, int64_t numel, cudaStream_t stream
) {
    constexpr int kThreads = 128;
    bool aligned = ((reinterpret_cast<uintptr_t>(src) & 7u) == 0)
                && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
    if (aligned) {
        int blocks = static_cast<int>((numel + (kThreads * 8) - 1) / (kThreads * 8));
        dequantize_fp8_vec8_kernel<IN_E4M3, OUT_DTYPE><<<blocks, kThreads, 0, stream>>>(src, dst, scale, numel);
    } else {
        int blocks = static_cast<int>(min(int64_t(65535), (numel + kThreads - 1) / kThreads));
        dequantize_fp8_scalar_kernel<IN_E4M3, OUT_DTYPE><<<blocks, kThreads, 0, stream>>>(src, dst, scale, numel);
    }
}

}  // namespace

void launch_quantize_per_tensor_fp8_raw(
    const void* src, void* dst, const float* scale, int64_t numel,
    int in_dtype, bool out_e4m3, cudaStream_t stream
) {
    if (numel <= 0) return;
    uint8_t* d = reinterpret_cast<uint8_t*>(dst);
    if (out_e4m3) {
        if (in_dtype == 0)      launch_quant_typed<0, true>(src, d, scale, numel, stream);
        else if (in_dtype == 1) launch_quant_typed<1, true>(src, d, scale, numel, stream);
        else                    launch_quant_typed<2, true>(src, d, scale, numel, stream);
    } else {
        if (in_dtype == 0)      launch_quant_typed<0, false>(src, d, scale, numel, stream);
        else if (in_dtype == 1) launch_quant_typed<1, false>(src, d, scale, numel, stream);
        else                    launch_quant_typed<2, false>(src, d, scale, numel, stream);
    }
}

void launch_dequantize_per_tensor_fp8_raw(
    const uint8_t* src, void* dst, const float* scale, int64_t numel,
    bool in_e4m3, int out_dtype, cudaStream_t stream
) {
    if (numel <= 0) return;
    if (in_e4m3) {
        if (out_dtype == 0)      launch_dequant_typed<true, 0>(src, dst, scale, numel, stream);
        else if (out_dtype == 1) launch_dequant_typed<true, 1>(src, dst, scale, numel, stream);
        else                     launch_dequant_typed<true, 2>(src, dst, scale, numel, stream);
    } else {
        if (out_dtype == 0)      launch_dequant_typed<false, 0>(src, dst, scale, numel, stream);
        else if (out_dtype == 1) launch_dequant_typed<false, 1>(src, dst, scale, numel, stream);
        else                     launch_dequant_typed<false, 2>(src, dst, scale, numel, stream);
    }
}

}  // namespace volta_native
