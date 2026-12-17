#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <atomic>

#include "volta_mma.cuh"
#include "volta_alu_unpack.cuh"

namespace volta_native {

namespace {

__device__ __forceinline__ int swizzle_c4(int row, int c4) {
    return c4 ^ ((row >> 1) & 3) ^ ((row & 8) >> 2);
}

__device__ __forceinline__ int swizzle_c8(int row, int c8) {
    return c8 ^ (row & 7);
}

template <int WM_TILES, int WN_TILES>
__device__ __forceinline__ void nvfp4_hmma_tile_k4(
    float C_acc[WM_TILES][WN_TILES][8],
    const uint2 fa[WM_TILES],
    const uint2 fb[WN_TILES]
) {
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        uint32_t a[2] = {fa[wm].x, fa[wm].y};
        if ((wm & 1) == 0) {
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn) {
                uint32_t b[2] = {fb[wn].x, fb[wn].y};
                mma_m8n8k4_row_col_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
            }
        } else {
            #pragma unroll
            for (int wn = WN_TILES - 1; wn >= 0; --wn) {
                uint32_t b[2] = {fb[wn].x, fb[wn].y};
                mma_m8n8k4_row_col_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
            }
        }
    }
}

template <int WM_TILES, int WN_TILES>
__device__ __forceinline__ void nvfp4_hmma_tile_k4_f16(
    uint32_t C_acc[WM_TILES][WN_TILES][4],
    const uint2 fa[WM_TILES],
    const uint2 fb[WN_TILES]
) {
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        uint32_t a[2] = {fa[wm].x, fa[wm].y};
        if ((wm & 1) == 0) {
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn) {
                uint32_t b[2] = {fb[wn].x, fb[wn].y};
                mma_m8n8k4_row_col_f16(C_acc[wm][wn], a, b, C_acc[wm][wn]);
            }
        } else {
            #pragma unroll
            for (int wn = WN_TILES - 1; wn >= 0; --wn) {
                uint32_t b[2] = {fb[wn].x, fb[wn].y};
                mma_m8n8k4_row_col_f16(C_acc[wm][wn], a, b, C_acc[wm][wn]);
            }
        }
    }
}

__device__ __forceinline__ float load_bias_elem(const void* bias_ptr, int idx, int bias_dtype) {
    if (bias_dtype == 0) {
        return bf16_to_f32(reinterpret_cast<const uint16_t*>(bias_ptr)[idx]);
    } else if (bias_dtype == 1) {
        return fp16_to_f32(reinterpret_cast<const uint16_t*>(bias_ptr)[idx]);
    } else {
        return reinterpret_cast<const float*>(bias_ptr)[idx];
    }
}

__device__ __forceinline__ void store_pair_aligned(
    void* C, int64_t offset, int out_dtype, float v0, float v1
) {
    if (out_dtype == 0) {
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(C) + offset) = f32x2_to_bf16x2_rn(v0, v1);
    } else if (out_dtype == 1) {
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(C) + offset) = f32x2_to_fp16x2_rn(v0, v1);
    } else {
        *reinterpret_cast<float2*>(reinterpret_cast<float*>(C) + offset) = make_float2(v0, v1);
    }
}

__device__ __forceinline__ void store_elem(
    void* C, int64_t offset, int out_dtype, float v
) {
    if (out_dtype == 0) {
        reinterpret_cast<uint16_t*>(C)[offset] = f32_to_bf16_rn(v);
    } else if (out_dtype == 1) {
        reinterpret_cast<uint16_t*>(C)[offset] = f32_to_fp16_rn(v);
    } else {
        reinterpret_cast<float*>(C)[offset] = v;
    }
}

__device__ __forceinline__ float resolve_global_scale(
    const float* scale_a, const float* scale_b, const float* alpha_ptr
) {
    return (alpha_ptr != nullptr) ? (*alpha_ptr) : ((*scale_a) * (*scale_b));
}

template <int WM_TILES, int WN_TILES, int OUT_DTYPE, bool HAS_BIAS>
__device__ __forceinline__ void nvfp4_epilogue_aligned_typed(
    const float C_acc[WM_TILES][WN_TILES][8],
    float global_scale,
    const void* bias_ptr, int bias_dtype,
    void* C, int64_t stride_cm,
    int m_base, int n_base, int warp_m, int warp_n,
    int tile_r, int tile_c, int half_t, int lane
) {
    #pragma unroll
    for (int wn = 0; wn < WN_TILES; ++wn) {
        int c0 = n_base + warp_n * (WN_TILES * 16) + wn * 16 + tile_c + (lane & 2);
        int c4 = c0 + 4;
        float b0 = 0.0f, b1 = 0.0f, b4 = 0.0f, b5 = 0.0f;
        if constexpr (HAS_BIAS) {
            b0 = load_bias_elem(bias_ptr, c0, bias_dtype);
            b1 = load_bias_elem(bias_ptr, c0 + 1, bias_dtype);
            b4 = load_bias_elem(bias_ptr, c4, bias_dtype);
            b5 = load_bias_elem(bias_ptr, c4 + 1, bias_dtype);
        }
        #pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
            int r0 = m_base + warp_m * (WM_TILES * 16) + wm * 16 + tile_r + half_t * 4 + (lane & 1);
            int r2 = r0 + 2;
            float v0 = C_acc[wm][wn][0] * global_scale;
            float v1 = C_acc[wm][wn][1] * global_scale;
            float v2 = C_acc[wm][wn][2] * global_scale;
            float v3 = C_acc[wm][wn][3] * global_scale;
            float v4 = C_acc[wm][wn][4] * global_scale;
            float v5 = C_acc[wm][wn][5] * global_scale;
            float v6 = C_acc[wm][wn][6] * global_scale;
            float v7 = C_acc[wm][wn][7] * global_scale;

            if constexpr (HAS_BIAS) {
                v0 += b0; v1 += b1; v4 += b4; v5 += b5;
                v2 += b0; v3 += b1; v6 += b4; v7 += b5;
            }

            int64_t row0_off = static_cast<int64_t>(r0) * stride_cm;
            int64_t row2_off = static_cast<int64_t>(r2) * stride_cm;
            if constexpr (OUT_DTYPE == 0) {
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(C) + row0_off + c0) = f32x2_to_bf16x2_rn(v0, v1);
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(C) + row0_off + c4) = f32x2_to_bf16x2_rn(v4, v5);
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(C) + row2_off + c0) = f32x2_to_bf16x2_rn(v2, v3);
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(C) + row2_off + c4) = f32x2_to_bf16x2_rn(v6, v7);
            } else if constexpr (OUT_DTYPE == 1) {
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(C) + row0_off + c0) = f32x2_to_fp16x2_rn(v0, v1);
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(C) + row0_off + c4) = f32x2_to_fp16x2_rn(v4, v5);
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(C) + row2_off + c0) = f32x2_to_fp16x2_rn(v2, v3);
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(C) + row2_off + c4) = f32x2_to_fp16x2_rn(v6, v7);
            } else {
                *reinterpret_cast<float2*>(reinterpret_cast<float*>(C) + row0_off + c0) = make_float2(v0, v1);
                *reinterpret_cast<float2*>(reinterpret_cast<float*>(C) + row0_off + c4) = make_float2(v4, v5);
                *reinterpret_cast<float2*>(reinterpret_cast<float*>(C) + row2_off + c0) = make_float2(v2, v3);
                *reinterpret_cast<float2*>(reinterpret_cast<float*>(C) + row2_off + c4) = make_float2(v6, v7);
            }
        }
    }
}

template <int WM_TILES, int WN_TILES>
__device__ __forceinline__ void nvfp4_epilogue_aligned(
    const float C_acc[WM_TILES][WN_TILES][8],
    float global_scale,
    const void* bias_ptr, int bias_dtype,
    void* C, int out_dtype, int64_t stride_cm,
    int m_base, int n_base, int warp_m, int warp_n,
    int tile_r, int tile_c, int half_t, int lane
) {
    if (bias_ptr == nullptr) {
        if (out_dtype == 0) {
            nvfp4_epilogue_aligned_typed<WM_TILES, WN_TILES, 0, false>(
                C_acc, global_scale, nullptr, 0, C, stride_cm, m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
        } else if (out_dtype == 1) {
            nvfp4_epilogue_aligned_typed<WM_TILES, WN_TILES, 1, false>(
                C_acc, global_scale, nullptr, 0, C, stride_cm, m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
        } else {
            nvfp4_epilogue_aligned_typed<WM_TILES, WN_TILES, 2, false>(
                C_acc, global_scale, nullptr, 0, C, stride_cm, m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
        }
    } else {
        if (out_dtype == 0) {
            nvfp4_epilogue_aligned_typed<WM_TILES, WN_TILES, 0, true>(
                C_acc, global_scale, bias_ptr, bias_dtype, C, stride_cm, m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
        } else if (out_dtype == 1) {
            nvfp4_epilogue_aligned_typed<WM_TILES, WN_TILES, 1, true>(
                C_acc, global_scale, bias_ptr, bias_dtype, C, stride_cm, m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
        } else {
            nvfp4_epilogue_aligned_typed<WM_TILES, WN_TILES, 2, true>(
                C_acc, global_scale, bias_ptr, bias_dtype, C, stride_cm, m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
        }
    }
}

// ============================================================================
// Wide-M Ultra-Fast Path: 256x256x32 NT (8 warps = 2x4, 128x64 warp tile,
// 64 KB Dynamic SMEM, HMMA.884.F16.F16, 2^-7 shifted PRMT-LUT, STG.128)
// ============================================================================
template <bool HI_FIRST, int OUT_DTYPE>
__global__ void __launch_bounds__(256, 1) nvfp4_gmem_unpack_256x256x32_f16acc_1cta_nt(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ block_scale_a,
    const uint8_t* __restrict__ block_scale_b,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ alpha_ptr,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bn, int64_t stride_cm
) {
    constexpr int BM = 256, BN = 256, BK = 32;
    constexpr int A_ELEMS = BM * BK;
    constexpr int B_ELEMS = BN * BK;
    constexpr int B_BASE  = 2 * A_ELEMS;

    // Direct integer indexing into extern __shared__ keeps 32-bit shared space (0 stack, 0 spills!)
    extern __shared__ __align__(16) uint16_t smem_raw[];

    int grid_m = M >> 8;
    int grid_n = N >> 8;
    int linear_id = blockIdx.y * gridDim.x + blockIdx.x;
    constexpr int GROUP_M = 8;
    int width_in_group = GROUP_M * grid_n;
    int group_id = linear_id / width_in_group;
    int first_m = group_id * GROUP_M;
    int group_size_m = min(grid_m - first_m, GROUP_M);
    int block_m = first_m + ((linear_id % width_in_group) % group_size_m);
    int block_n = (linear_id % width_in_group) / group_size_m;

    int m_base = block_m * BM;
    int n_base = block_n * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;  // 0..1
    int warp_n = warp_id & 3;   // 0..3

    int tile_id = (lane >> 2) & 3;
    int tile_r = (tile_id >> 1) * 8;
    int tile_c = (tile_id & 1) * 8;
    int half_t = (lane >> 4) & 1;
    int a_row_local = tile_r + half_t * 4 + (lane & 3);
    int b_col_local = tile_c + half_t * 4 + (lane & 3);

    int load_r0 = tid >> 1;  // 0..127
    int load_c2 = tid & 1;   // 0..1
    int st_0 = load_r0 * 32 + swizzle_c4(load_r0, load_c2 * 2) * 8;
    int st_1 = load_r0 * 32 + swizzle_c4(load_r0, load_c2 * 2 + 1) * 8;

    int ar0 = warp_m * 128 + a_row_local;
    int bc0 = warp_n * 64 + b_col_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_b_swz = ((bc0 >> 1) & 3) ^ ((bc0 & 8) >> 2);
    int ld_a_base = ar0 * 32;
    int ld_b_base = bc0 * 32;

    const uint8_t* gA0 = A + static_cast<int64_t>(m_base + load_r0) * stride_am + load_c2 * 8;
    const uint8_t* gB0 = B + static_cast<int64_t>(n_base + load_r0) * stride_bn + load_c2 * 8;

    int n_col_blocks = ((K >> 4) + 3) >> 2;
    int64_t sa0_base = swizzle_32_4_4_offset(m_base + load_r0, load_c2, n_col_blocks);
    int64_t s1_delta = static_cast<int64_t>(n_col_blocks) * 512;
    int64_t sb0_base = swizzle_32_4_4_offset(n_base + load_r0, load_c2, n_col_blocks);

    uint32_t C_acc[8][4][4];
    #pragma unroll
    for (int wm = 0; wm < 8; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                C_acc[wm][wn][r] = 0u;

    {
        uint2 a0 = *reinterpret_cast<const uint2*>(gA0);
        uint2 a1 = *reinterpret_cast<const uint2*>(gA0 + static_cast<int64_t>(128) * stride_am);
        uint2 b0 = *reinterpret_cast<const uint2*>(gB0);
        uint2 b1 = *reinterpret_cast<const uint2*>(gB0 + static_cast<int64_t>(128) * stride_bn);
        uint32_t sa0 = block_scale_a[sa0_base];
        uint32_t sa1 = block_scale_a[sa0_base + s1_delta];
        uint32_t sb0 = block_scale_b[sb0_base];
        uint32_t sb1 = block_scale_b[sb0_base + s1_delta];

        uint4 u0, u1;
        nvfp4_u2_to_scaled_fp16_u4x2_div128<HI_FIRST>(a0, sa0, u0, u1);
        *reinterpret_cast<uint4*>(&smem_raw[st_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_raw[st_1]) = u1;
        nvfp4_u2_to_scaled_fp16_u4x2_div128<HI_FIRST>(a1, sa1, u0, u1);
        *reinterpret_cast<uint4*>(&smem_raw[st_0 + 4096]) = u0;
        *reinterpret_cast<uint4*>(&smem_raw[st_1 + 4096]) = u1;
        nvfp4_u2_to_scaled_fp16_u4x2_div128<HI_FIRST>(b0, sb0, u0, u1);
        *reinterpret_cast<uint4*>(&smem_raw[B_BASE + st_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_raw[B_BASE + st_1]) = u1;
        nvfp4_u2_to_scaled_fp16_u4x2_div128<HI_FIRST>(b1, sb1, u0, u1);
        *reinterpret_cast<uint4*>(&smem_raw[B_BASE + st_0 + 4096]) = u0;
        *reinterpret_cast<uint4*>(&smem_raw[B_BASE + st_1 + 4096]) = u1;
    }
    __syncthreads();

    auto load_ab_kk = [&](int s, int kk, uint2 out_fa[8], uint2 out_fb[4]) {
        int c4 = kk >> 1;
        int sub = (kk & 1) * 4;
        int oa = s * A_ELEMS + ld_a_base + (ld_a_swz ^ c4) * 8 + sub;
        int ob = B_BASE + s * B_ELEMS + ld_b_base + (ld_b_swz ^ c4) * 8 + sub;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_fa[i] = *reinterpret_cast<const uint2*>(&smem_raw[oa + i * 512]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_fb[i] = *reinterpret_cast<const uint2*>(&smem_raw[ob + i * 512]);
        }
    };

    uint2 fa[2][8];
    uint2 fb[2][4];
    load_ab_kk(0, 0, fa[0], fb[0]);

    int num_k = K >> 5;
    int stage = 0;
    int64_t sa_off = sa0_base;
    int64_t sb_off = sb0_base;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < num_k);

        uint2 pre_a0, pre_a1, pre_b0, pre_b1;
        uint32_t pre_sa0 = 0, pre_sa1 = 0, pre_sb0 = 0, pre_sb1 = 0;
        if (has_next) {
            int64_t ko = static_cast<int64_t>(kt + 1) * (BK / 2);
            pre_a0 = *reinterpret_cast<const uint2*>(gA0 + ko);
            pre_a1 = *reinterpret_cast<const uint2*>(gA0 + static_cast<int64_t>(128) * stride_am + ko);
            pre_b0 = *reinterpret_cast<const uint2*>(gB0 + ko);
            pre_b1 = *reinterpret_cast<const uint2*>(gB0 + static_cast<int64_t>(128) * stride_bn + ko);

            int64_t delta = ((kt & 1) == 0) ? 2 : 510;
            sa_off += delta;
            sb_off += delta;
            pre_sa0 = block_scale_a[sa_off];
            pre_sa1 = block_scale_a[sa_off + s1_delta];
            pre_sb0 = block_scale_b[sb_off];
            pre_sb1 = block_scale_b[sb_off + s1_delta];
        }

        int nxt_a = nxt * A_ELEMS;
        int nxt_b = B_BASE + nxt * B_ELEMS;

        load_ab_kk(cur, 1, fa[1], fb[1]);
        nvfp4_hmma_tile_k4_f16<8, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        nvfp4_hmma_tile_k4_f16<8, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2_div128<HI_FIRST>(pre_a0, pre_sa0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_raw[nxt_a + st_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_raw[nxt_a + st_1]) = u1;
        }
        nvfp4_hmma_tile_k4_f16<8, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2_div128<HI_FIRST>(pre_a1, pre_sa1, u0, u1);
            *reinterpret_cast<uint4*>(&smem_raw[nxt_a + st_0 + 4096]) = u0;
            *reinterpret_cast<uint4*>(&smem_raw[nxt_a + st_1 + 4096]) = u1;
        }
        nvfp4_hmma_tile_k4_f16<8, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2_div128<HI_FIRST>(pre_b0, pre_sb0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_raw[nxt_b + st_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_raw[nxt_b + st_1]) = u1;
        }
        nvfp4_hmma_tile_k4_f16<8, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2_div128<HI_FIRST>(pre_b1, pre_sb1, u0, u1);
            *reinterpret_cast<uint4*>(&smem_raw[nxt_b + st_0 + 4096]) = u0;
            *reinterpret_cast<uint4*>(&smem_raw[nxt_b + st_1 + 4096]) = u1;
        }
        nvfp4_hmma_tile_k4_f16<8, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 7, fa[1], fb[1]);
        nvfp4_hmma_tile_k4_f16<8, 4>(C_acc, fa[0], fb[0]);

        nvfp4_hmma_tile_k4_f16<8, 4>(C_acc, fa[1], fb[1]);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kk(nxt, 0, fa[0], fb[0]);
        }
    }

    float gscale = resolve_global_scale(scale_a, scale_b, alpha_ptr) * 16384.0f;
    uint16_t* C16 = reinterpret_cast<uint16_t*>(C);

    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        int c0 = n_base + warp_n * 64 + wn * 16 + tile_c;
        float b_vec[8];
        if (bias_ptr != nullptr) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                b_vec[j] = load_bias_elem(bias_ptr, c0 + j, bias_dtype);
            }
        }
        #pragma unroll
        for (int wm = 0; wm < 8; ++wm) {
            int r0 = m_base + warp_m * 128 + wm * 16 + tile_r + half_t * 4 + (lane & 3);
            int64_t row_off = static_cast<int64_t>(r0) * stride_cm + c0;
            uint32_t out_w[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t p = C_acc[wm][wn][i];
                float v0 = fp16_to_f32(static_cast<uint16_t>(p & 0xFFFFu)) * gscale;
                float v1 = fp16_to_f32(static_cast<uint16_t>(p >> 16)) * gscale;
                if (bias_ptr != nullptr) {
                    v0 += b_vec[i * 2 + 0];
                    v1 += b_vec[i * 2 + 1];
                }
                if constexpr (OUT_DTYPE == 0) {
                    out_w[i] = f32x2_to_bf16x2_rn(v0, v1);
                } else {
                    out_w[i] = f32x2_to_fp16x2_rn(v0, v1);
                }
            }
            *reinterpret_cast<uint4*>(C16 + row_off) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
    }
}

// ============================================================================
// Wide-M Fast Path A: 256x128x32 NT (8 warps = 4x2, 64x64 warp tile, 48 KB SMEM)
// Zero-F2F / Zero-FMUL PRMT-LUT unpack evenly spread across kk=2..7 (single live LUT).
// ============================================================================
template <bool HI_FIRST>
__global__ void __launch_bounds__(256, 1) nvfp4_gmem_unpack_256x128x32_1cta_nt(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ block_scale_a,
    const uint8_t* __restrict__ block_scale_b,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ alpha_ptr,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    int out_dtype,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bn, int64_t stride_cm
) {
    constexpr int BM = 256, BN = 128, BK = 32;
    constexpr int A_ELEMS = BM * BK;
    constexpr int B_ELEMS = BN * BK;

    int grid_m = M >> 8;
    int grid_n = N >> 7;
    int linear_id = blockIdx.y * gridDim.x + blockIdx.x;
    constexpr int GROUP_M = 8;
    int width_in_group = GROUP_M * grid_n;
    int group_id = linear_id / width_in_group;
    int first_m = group_id * GROUP_M;
    int group_size_m = min(grid_m - first_m, GROUP_M);
    int block_m = first_m + ((linear_id % width_in_group) % group_size_m);
    int block_n = (linear_id % width_in_group) / group_size_m;

    int m_base = block_m * BM;
    int n_base = block_n * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1;  // 0..3
    int warp_n = warp_id & 1;   // 0..1

    int tile_id = (lane >> 2) & 3;
    int tile_r = (tile_id >> 1) * 8;
    int tile_c = (tile_id & 1) * 8;
    int half_t = (lane >> 4) & 1;
    int a_row_local = tile_r + half_t * 4 + (lane & 3);
    int b_col_local = tile_c + half_t * 4 + (lane & 3);

    __shared__ uint16_t smem_A[2][A_ELEMS];
    __shared__ uint16_t smem_B[2][B_ELEMS];

    // 256 threads load 256x32 A (2 uint2s/thread) and 128x32 B (1 uint2/thread)
    int load_r0 = tid >> 1;  // 0..127
    int load_c2 = tid & 1;   // 0..1 (16 FP4 elements = 8 bytes per uint2)
    int st_0 = load_r0 * 32 + swizzle_c4(load_r0, load_c2 * 2) * 8;
    int st_1 = load_r0 * 32 + swizzle_c4(load_r0, load_c2 * 2 + 1) * 8;

    int ar0 = warp_m * 64 + a_row_local;
    int bc0 = warp_n * 64 + b_col_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_b_swz = ((bc0 >> 1) & 3) ^ ((bc0 & 8) >> 2);
    int ld_a_base = ar0 * 32;
    int ld_b_base = bc0 * 32;

    const uint8_t* gA0 = A + static_cast<int64_t>(m_base + load_r0) * stride_am + load_c2 * 8;
    const uint8_t* gB0 = B + static_cast<int64_t>(n_base + load_r0) * stride_bn + load_c2 * 8;

    int n_col_blocks = ((K >> 4) + 3) >> 2;
    int64_t sa0_base = swizzle_32_4_4_offset(m_base + load_r0, load_c2, n_col_blocks);
    int64_t sa1_delta = static_cast<int64_t>(n_col_blocks) * 512;
    int64_t sb0_base = swizzle_32_4_4_offset(n_base + load_r0, load_c2, n_col_blocks);

    float C_acc[4][4][8];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_acc[wm][wn][r] = 0.0f;

    {
        uint2 a0 = *reinterpret_cast<const uint2*>(gA0);
        uint2 a1 = *reinterpret_cast<const uint2*>(gA0 + static_cast<int64_t>(128) * stride_am);
        uint2 b0 = *reinterpret_cast<const uint2*>(gB0);
        uint32_t sa0 = block_scale_a[sa0_base];
        uint32_t sa1 = block_scale_a[sa0_base + sa1_delta];
        uint32_t sb0 = block_scale_b[sb0_base];

        uint4 u0, u1;
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(a0, sa0, u0, u1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_1]) = u1;
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(a1, sa1, u0, u1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 4096]) = u0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_1 + 4096]) = u1;
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(b0, sb0, u0, u1);
        *reinterpret_cast<uint4*>(&smem_B[0][st_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_B[0][st_1]) = u1;
    }
    __syncthreads();

    auto load_ab_kk = [&](int s, int kk, uint2 out_fa[4], uint2 out_fb[4]) {
        int c4 = kk >> 1;
        int sub = (kk & 1) * 4;
        int oa = ld_a_base + (ld_a_swz ^ c4) * 8 + sub;
        int ob = ld_b_base + (ld_b_swz ^ c4) * 8 + sub;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_fa[i] = *reinterpret_cast<const uint2*>(&smem_A[s][oa + i * 512]);
            out_fb[i] = *reinterpret_cast<const uint2*>(&smem_B[s][ob + i * 512]);
        }
    };

    uint2 fa[2][4];
    uint2 fb[2][4];
    load_ab_kk(0, 0, fa[0], fb[0]);

    int num_k = K >> 5;
    int stage = 0;
    int64_t sa_off = sa0_base;
    int64_t sb_off = sb0_base;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < num_k);

        uint2 pre_a0, pre_a1, pre_b0;
        uint32_t pre_sa0 = 0, pre_sa1 = 0, pre_sb0 = 0;
        if (has_next) {
            int64_t ko = static_cast<int64_t>(kt + 1) * (BK / 2);
            pre_a0 = *reinterpret_cast<const uint2*>(gA0 + ko);
            pre_a1 = *reinterpret_cast<const uint2*>(gA0 + static_cast<int64_t>(128) * stride_am + ko);
            pre_b0 = *reinterpret_cast<const uint2*>(gB0 + ko);

            int64_t delta = ((kt & 1) == 0) ? 2 : 510;
            sa_off += delta;
            sb_off += delta;
            pre_sa0 = block_scale_a[sa_off];
            pre_sa1 = block_scale_a[sa_off + sa1_delta];
            pre_sb0 = block_scale_b[sb_off];
        }

        load_ab_kk(cur, 1, fa[1], fb[1]);
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(pre_a0, pre_sa0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_1]) = u1;
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(pre_a1, pre_sa1, u0, u1);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 4096]) = u0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_1 + 4096]) = u1;
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(pre_b0, pre_sb0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_1]) = u1;
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 7, fa[1], fb[1]);
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kk(nxt, 0, fa[0], fb[0]);
        }
    }

    float gscale = resolve_global_scale(scale_a, scale_b, alpha_ptr);
    nvfp4_epilogue_aligned<4, 4>(
        C_acc, gscale, bias_ptr, bias_dtype, C, out_dtype, stride_cm,
        m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

// ============================================================================
// Wide-M Fast Path B: 128x128x32 NT (4 warps = 2x2, 64x64 warp tile, 32 KB SMEM, 2 CTAs/SM)
// ============================================================================
template <bool HI_FIRST>
__global__ void __launch_bounds__(128, 2) nvfp4_gmem_unpack_128x128x32_2cta_nt(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ block_scale_a,
    const uint8_t* __restrict__ block_scale_b,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ alpha_ptr,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    int out_dtype,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bn, int64_t stride_cm
) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int A_ELEMS = BM * BK;
    constexpr int B_ELEMS = BN * BK;

    int grid_m = M >> 7;
    int grid_n = N >> 7;
    int linear_id = blockIdx.y * gridDim.x + blockIdx.x;
    constexpr int GROUP_M = 8;
    int width_in_group = GROUP_M * grid_n;
    int group_id = linear_id / width_in_group;
    int first_m = group_id * GROUP_M;
    int group_size_m = min(grid_m - first_m, GROUP_M);
    int block_m = first_m + ((linear_id % width_in_group) % group_size_m);
    int block_n = (linear_id % width_in_group) / group_size_m;

    int m_base = block_m * BM;
    int n_base = block_n * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1;  // 0..1
    int warp_n = warp_id & 1;   // 0..1

    int tile_id = (lane >> 2) & 3;
    int tile_r = (tile_id >> 1) * 8;
    int tile_c = (tile_id & 1) * 8;
    int half_t = (lane >> 4) & 1;
    int a_row_local = tile_r + half_t * 4 + (lane & 3);
    int b_col_local = tile_c + half_t * 4 + (lane & 3);

    __shared__ uint16_t smem_A[2][A_ELEMS];
    __shared__ uint16_t smem_B[2][B_ELEMS];

    // 128 threads load 128x32 A (2 uint2s/thread) and 128x32 B (2 uint2s/thread)
    int load_r0 = tid >> 1;  // 0..63
    int load_c2 = tid & 1;   // 0..1
    int st_0 = load_r0 * 32 + swizzle_c4(load_r0, load_c2 * 2) * 8;
    int st_1 = load_r0 * 32 + swizzle_c4(load_r0, load_c2 * 2 + 1) * 8;

    int ar0 = warp_m * 64 + a_row_local;
    int bc0 = warp_n * 64 + b_col_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_b_swz = ((bc0 >> 1) & 3) ^ ((bc0 & 8) >> 2);
    int ld_a_base = ar0 * 32;
    int ld_b_base = bc0 * 32;

    const uint8_t* gA0 = A + static_cast<int64_t>(m_base + load_r0) * stride_am + load_c2 * 8;
    const uint8_t* gB0 = B + static_cast<int64_t>(n_base + load_r0) * stride_bn + load_c2 * 8;

    int n_col_blocks = ((K >> 4) + 3) >> 2;
    int64_t sa0_base = swizzle_32_4_4_offset(m_base + load_r0, load_c2, n_col_blocks);
    int64_t sb0_base = swizzle_32_4_4_offset(n_base + load_r0, load_c2, n_col_blocks);

    float C_acc[4][4][8];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_acc[wm][wn][r] = 0.0f;

    {
        uint2 a0 = *reinterpret_cast<const uint2*>(gA0);
        uint2 a1 = *reinterpret_cast<const uint2*>(gA0 + static_cast<int64_t>(64) * stride_am);
        uint2 b0 = *reinterpret_cast<const uint2*>(gB0);
        uint2 b1 = *reinterpret_cast<const uint2*>(gB0 + static_cast<int64_t>(64) * stride_bn);
        uint32_t sa0 = block_scale_a[sa0_base];
        uint32_t sa1 = block_scale_a[sa0_base + 8];
        uint32_t sb0 = block_scale_b[sb0_base];
        uint32_t sb1 = block_scale_b[sb0_base + 8];

        uint4 u0, u1;
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(a0, sa0, u0, u1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_1]) = u1;
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(a1, sa1, u0, u1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 2048]) = u0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_1 + 2048]) = u1;
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(b0, sb0, u0, u1);
        *reinterpret_cast<uint4*>(&smem_B[0][st_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_B[0][st_1]) = u1;
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(b1, sb1, u0, u1);
        *reinterpret_cast<uint4*>(&smem_B[0][st_0 + 2048]) = u0;
        *reinterpret_cast<uint4*>(&smem_B[0][st_1 + 2048]) = u1;
    }
    __syncthreads();

    auto load_ab_kk = [&](int s, int kk, uint2 out_fa[4], uint2 out_fb[4]) {
        int c4 = kk >> 1;
        int sub = (kk & 1) * 4;
        int oa = ld_a_base + (ld_a_swz ^ c4) * 8 + sub;
        int ob = ld_b_base + (ld_b_swz ^ c4) * 8 + sub;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_fa[i] = *reinterpret_cast<const uint2*>(&smem_A[s][oa + i * 512]);
            out_fb[i] = *reinterpret_cast<const uint2*>(&smem_B[s][ob + i * 512]);
        }
    };

    uint2 fa[2][4];
    uint2 fb[2][4];
    load_ab_kk(0, 0, fa[0], fb[0]);

    int num_k = K >> 5;
    int stage = 0;
    int64_t sa_off = sa0_base;
    int64_t sb_off = sb0_base;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < num_k);

        uint2 pre_a0, pre_a1, pre_b0, pre_b1;
        uint32_t pre_sa0 = 0, pre_sa1 = 0, pre_sb0 = 0, pre_sb1 = 0;
        if (has_next) {
            int64_t ko = static_cast<int64_t>(kt + 1) * (BK / 2);
            pre_a0 = *reinterpret_cast<const uint2*>(gA0 + ko);
            pre_a1 = *reinterpret_cast<const uint2*>(gA0 + static_cast<int64_t>(64) * stride_am + ko);
            pre_b0 = *reinterpret_cast<const uint2*>(gB0 + ko);
            pre_b1 = *reinterpret_cast<const uint2*>(gB0 + static_cast<int64_t>(64) * stride_bn + ko);

            int64_t delta = ((kt & 1) == 0) ? 2 : 510;
            sa_off += delta;
            sb_off += delta;
            pre_sa0 = block_scale_a[sa_off];
            pre_sa1 = block_scale_a[sa_off + 8];
            pre_sb0 = block_scale_b[sb_off];
            pre_sb1 = block_scale_b[sb_off + 8];
        }

        load_ab_kk(cur, 1, fa[1], fb[1]);
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(pre_a0, pre_sa0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_1]) = u1;
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(pre_a1, pre_sa1, u0, u1);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 2048]) = u0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_1 + 2048]) = u1;
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(pre_b0, pre_sb0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_1]) = u1;
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(pre_b1, pre_sb1, u0, u1);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0 + 2048]) = u0;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_1 + 2048]) = u1;
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 7, fa[1], fb[1]);
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kk(nxt, 0, fa[0], fb[0]);
        }
    }

    float gscale = resolve_global_scale(scale_a, scale_b, alpha_ptr);
    nvfp4_epilogue_aligned<4, 4>(
        C_acc, gscale, bias_ptr, bias_dtype, C, out_dtype, stride_cm,
        m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

// ============================================================================
// ============================================================================
// Warp-Cooperative Decode Kernel for M <= 16 (Zero workspace, 100% coalesced B)
// 8 warps/CTA (256 threads), BN=8 (1 warp = 1 output column n), BK=1024 (M<=8) or 512 (M<=16).
// Bank-conflict-free float4 SMEM layout for A, streaming 4-elem B unpack, precomputed swizzle.
// ============================================================================
__device__ __forceinline__ float e4m3_to_f32_x025_alu(uint32_t b) {
    uint32_t sign = (b & 0x80u) << 24;
    uint32_t mag  = (b & 0x7Fu) << 20;
    return __uint_as_float(sign | mag) * 0x1p118f;
}

template <int MAX_M, int BK, bool HI_FIRST>
__global__ void __launch_bounds__(256, (MAX_M <= 1 ? 4 : 3)) nvfp4_decode_warp_nt(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ block_scale_a,
    const uint8_t* __restrict__ block_scale_b,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ alpha_ptr,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    int out_dtype,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bn, int64_t stride_cm
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    // Sector-coalesced SWIZZLE_32_4_4 row mapping when N is multiple of 128:
    // Each CTA covers 2 consecutive r_low x 4 r_high ({0,32,64,96}) inside one 128-row swizzle tile,
    // so all 8 warps use 100% of every 32-byte HBM2/L2 sector fetched from block_scale_b!
    int n;
    if ((N & 127) == 0) {
        int tile128 = blockIdx.x >> 4;        // 16 CTAs per 128-row swizzle tile
        int sub16   = blockIdx.x & 15;        // 0..15 -> pairs of r_low: 2*sub16, 2*sub16+1
        n = (tile128 << 7) + (sub16 << 1) + (warp_id >> 2) + ((warp_id & 3) << 5);
    } else {
        n = blockIdx.x * 8 + warp_id;
    }

    // Bank-conflict-free layout: [MAX_M][CHUNKS * 8][32] of float4 (lane innermost -> 0 conflicts)
    constexpr int CHUNKS = BK / 1024;  // 4 (BK=4096) or 2 (BK=2048)
    constexpr int VECS_PER_LANE = CHUNKS * 8;
    __shared__ float4 smem_A[MAX_M][VECS_PER_LANE][32];

    int total_k_blocks = K >> 4;
    int n_col_blocks = (total_k_blocks + 3) >> 2;
    constexpr int BLOCKS_PER_TILE = BK >> 4;  // 256 (BK=4096) or 128 (BK=2048)

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }

    int num_k_tiles = (K + BK - 1) / BK;
    bool n_valid = (n < N);
    const uint8_t* gB_row = n_valid ? (B + static_cast<int64_t>(n) * stride_bn) : nullptr;

    // Precompute n-dependent part of SWIZZLE_32_4_4 offset once outside K-loop
    int64_t sb_row_base = n_valid
        ? ((static_cast<int64_t>(n >> 7) * n_col_blocks << 9)
           | ((n & 31) << 4)
           | (((n >> 5) & 3) << 2))
        : 0;

    // Ultra-fast PRMT E2M1 -> 4x FP32 (exact 4.0f * E2M1) unpacker: 2.0 INT32 ops/elem, 0 branches!
    auto accum_block_16 = [&](uint32_t w0, uint32_t w1, int v_off, float sb) {
        auto accum_u32 = [&](uint32_t bw, int vo, float part[MAX_M]) {
            uint32_t s_hi = bw & 0x80808080u;
            uint32_t s_lo = (bw << 4) & 0x80808080u;
            uint32_t sgn0 = __byte_perm(s_lo, s_hi, 0x5140u);
            uint32_t sgn1 = __byte_perm(s_lo, s_hi, 0x7362u);

            uint32_t sel0 = bw & 0x7777u;
            uint32_t lo4_0 = __byte_perm(0xC0800000u, 0xC0804000u, sel0);
            uint32_t hi4_0 = __byte_perm(0x40404000u, 0x41414141u, sel0) ^ sgn0;

            uint32_t sel1 = (bw >> 16) & 0x7777u;
            uint32_t lo4_1 = __byte_perm(0xC0800000u, 0xC0804000u, sel1);
            uint32_t hi4_1 = __byte_perm(0x40404000u, 0x41414141u, sel1) ^ sgn1;

            uint32_t bf01, bf23, bf45, bf67;
            if constexpr (HI_FIRST) {
                bf01 = __byte_perm(lo4_0, hi4_0, 0x4051u);
                bf23 = __byte_perm(lo4_0, hi4_0, 0x6273u);
                bf45 = __byte_perm(lo4_1, hi4_1, 0x4051u);
                bf67 = __byte_perm(lo4_1, hi4_1, 0x6273u);
            } else {
                bf01 = __byte_perm(lo4_0, hi4_0, 0x5140u);
                bf23 = __byte_perm(lo4_0, hi4_0, 0x7362u);
                bf45 = __byte_perm(lo4_1, hi4_1, 0x5140u);
                bf67 = __byte_perm(lo4_1, hi4_1, 0x7362u);
            }
            float f0 = __uint_as_float(bf01 << 16);
            float f1 = __uint_as_float(bf01 & 0xFFFF0000u);
            float f2 = __uint_as_float(bf23 << 16);
            float f3 = __uint_as_float(bf23 & 0xFFFF0000u);
            float f4 = __uint_as_float(bf45 << 16);
            float f5 = __uint_as_float(bf45 & 0xFFFF0000u);
            float f6 = __uint_as_float(bf67 << 16);
            float f7 = __uint_as_float(bf67 & 0xFFFF0000u);

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float4 a0 = smem_A[m][vo + 0][lane];
                    float4 a1 = smem_A[m][vo + 1][lane];
                    float p = part[m];
                    p = fmaf(a0.x, f0, p);
                    p = fmaf(a0.y, f1, p);
                    p = fmaf(a0.z, f2, p);
                    p = fmaf(a0.w, f3, p);
                    p = fmaf(a1.x, f4, p);
                    p = fmaf(a1.y, f5, p);
                    p = fmaf(a1.z, f6, p);
                    p = fmaf(a1.w, f7, p);
                    part[m] = p;
                }
            }
        };
        float part[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) part[m] = 0.0f;
        accum_u32(w0, v_off + 0, part);
        accum_u32(w1, v_off + 2, part);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                acc[m] = fmaf(part[m], sb, acc[m]);
            }
        }
    };

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int kb_tile_base = kt * BLOCKS_PER_TILE;

        // Cooperatively unpack A[M, BK] into bank-conflict-free smem_A[m][c*8+v][dst_lane]
        int total_a_blocks = M * BLOCKS_PER_TILE;
        for (int idx = tid; idx < total_a_blocks; idx += 256) {
            int m = idx / BLOCKS_PER_TILE;
            int bk = idx - m * BLOCKS_PER_TILE;
            int kb = kb_tile_base + bk;
            int c = bk >> 6;                  // chunk 0..CHUNKS-1 (64 blocks/chunk)
            int bk_in_c = bk & 63;            // 0..63
            int dst_lane = bk_in_c >> 1;      // 0..31
            int v_base = c * 8 + (bk_in_c & 1) * 4;
            if (kb < total_k_blocks) {
                uint2 a_raw = *reinterpret_cast<const uint2*>(
                    A + static_cast<int64_t>(m) * stride_am + static_cast<int64_t>(kb) * 8);
                uint32_t sa = block_scale_a[swizzle_32_4_4_offset(m, kb, n_col_blocks)];
                float s = e4m3_to_f32_x025_alu(sa);
                auto unpack_4 = [&](uint32_t b_lo, uint32_t b_hi) -> float4 {
                    if constexpr (HI_FIRST) {
                        return make_float4(
                            e2m1_nibble_to_f32_x4((b_lo >> 4) & 0xFu) * s,
                            e2m1_nibble_to_f32_x4(b_lo & 0xFu) * s,
                            e2m1_nibble_to_f32_x4((b_hi >> 4) & 0xFu) * s,
                            e2m1_nibble_to_f32_x4(b_hi & 0xFu) * s);
                    } else {
                        return make_float4(
                            e2m1_nibble_to_f32_x4(b_lo & 0xFu) * s,
                            e2m1_nibble_to_f32_x4((b_lo >> 4) & 0xFu) * s,
                            e2m1_nibble_to_f32_x4(b_hi & 0xFu) * s,
                            e2m1_nibble_to_f32_x4((b_hi >> 4) & 0xFu) * s);
                    }
                };
                smem_A[m][v_base + 0][dst_lane] = unpack_4(a_raw.x & 0xFFu, (a_raw.x >> 8) & 0xFFu);
                smem_A[m][v_base + 1][dst_lane] = unpack_4((a_raw.x >> 16) & 0xFFu, a_raw.x >> 24);
                smem_A[m][v_base + 2][dst_lane] = unpack_4(a_raw.y & 0xFFu, (a_raw.y >> 8) & 0xFFu);
                smem_A[m][v_base + 3][dst_lane] = unpack_4((a_raw.y >> 16) & 0xFFu, a_raw.y >> 24);
            } else {
                float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                smem_A[m][v_base + 0][dst_lane] = z;
                smem_A[m][v_base + 1][dst_lane] = z;
                smem_A[m][v_base + 2][dst_lane] = z;
                smem_A[m][v_base + 3][dst_lane] = z;
            }
        }
        __syncthreads();

        if (n_valid) {
            if (kb_tile_base + BLOCKS_PER_TILE <= total_k_blocks) {
                // Full tile fast path: issue ALL CHUNKS coalesced LDG.128 loads upfront for MLP!
                uint4 b_raw[CHUNKS];
                uint16_t sb_pair[CHUNKS];
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    int kb0 = kb_tile_base + c * 64 + lane * 2;
                    b_raw[c] = *reinterpret_cast<const uint4*>(
                        gB_row + static_cast<int64_t>(kb0) * 8);
                    int64_t sb_off = sb_row_base + (static_cast<int64_t>(kb0 >> 2) << 9) + (kb0 & 3);
                    sb_pair[c] = *reinterpret_cast<const uint16_t*>(&block_scale_b[sb_off]);
                }
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float sb0 = e4m3_to_f32_x025_alu(sb_pair[c] & 0xFFu);
                    float sb1 = e4m3_to_f32_x025_alu(sb_pair[c] >> 8);
                    accum_block_16(b_raw[c].x, b_raw[c].y, c * 8 + 0, sb0);
                    accum_block_16(b_raw[c].z, b_raw[c].w, c * 8 + 4, sb1);
                }
            } else {
                // Tail tile path
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    int kb0 = kb_tile_base + c * 64 + lane * 2;
                    if (kb0 + 1 < total_k_blocks) {
                        uint4 b_raw = *reinterpret_cast<const uint4*>(
                            gB_row + static_cast<int64_t>(kb0) * 8);
                        int64_t sb_off = sb_row_base + (static_cast<int64_t>(kb0 >> 2) << 9) + (kb0 & 3);
                        uint16_t sb_pair = *reinterpret_cast<const uint16_t*>(&block_scale_b[sb_off]);
                        accum_block_16(b_raw.x, b_raw.y, c * 8 + 0, e4m3_to_f32_x025_alu(sb_pair & 0xFFu));
                        accum_block_16(b_raw.z, b_raw.w, c * 8 + 4, e4m3_to_f32_x025_alu(sb_pair >> 8));
                    } else if (kb0 < total_k_blocks) {
                        uint2 b_raw = *reinterpret_cast<const uint2*>(
                            gB_row + static_cast<int64_t>(kb0) * 8);
                        int64_t sb_off = sb_row_base + (static_cast<int64_t>(kb0 >> 2) << 9) + (kb0 & 3);
                        accum_block_16(b_raw.x, b_raw.y, c * 8 + 0, e4m3_to_f32_x025_alu(block_scale_b[sb_off]));
                    }
                }
            }
        }
        if (kt + 1 < num_k_tiles) {
            __syncthreads();
        }
    }

    if (n_valid) {
        float gscale = resolve_global_scale(scale_a, scale_b, alpha_ptr);
        float bias_v = (bias_ptr != nullptr && lane == 0) ? load_bias_elem(bias_ptr, n, bias_dtype) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float val = acc[m];
                val += __shfl_down_sync(0xFFFFFFFFu, val, 16);
                val += __shfl_down_sync(0xFFFFFFFFu, val, 8);
                val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
                val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
                val += __shfl_down_sync(0xFFFFFFFFu, val, 1);
                if (lane == 0) {
                    store_elem(C, static_cast<int64_t>(m) * stride_cm + n, out_dtype, val * gscale + bias_v);
                }
            }
        }
    }
}

// ============================================================================
// Narrow-M (M <= 32, LLM Decode) Split-K HMMA.884 Kernel: BM x 64 x 64
// 4 warps (128 threads), 4 CTAs/SM, coalesced 16B weight loads + Split-K.
// ============================================================================
template <int BM, bool HI_FIRST>
__global__ void __launch_bounds__(128, 4) nvfp4_narrow_64x64_nt(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ block_scale_a,
    const uint8_t* __restrict__ block_scale_b,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ alpha_ptr,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    float* __restrict__ workspace,
    int out_dtype,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bn, int64_t stride_cm,
    int split_k, int k_tiles_per_split
) {
    constexpr int BN = 64, BK = 64;
    constexpr int WM_TILES = BM / 16;  // 1 or 2
    constexpr int WN_TILES = 1;

    int block_n = blockIdx.x;
    int split_idx = blockIdx.z;
    int n_base = block_n * BN;

    int num_k_tiles = (K + BK - 1) / BK;
    int k_start = split_idx * k_tiles_per_split;
    int k_end = min(num_k_tiles, k_start + k_tiles_per_split);
    if (k_start >= k_end) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_n = warp_id;  // 0..3

    int tile_id = (lane >> 2) & 3;
    int tile_r = (tile_id >> 1) * 8;
    int tile_c = (tile_id & 1) * 8;
    int half_t = (lane >> 4) & 1;
    int a_row_local = tile_r + half_t * 4 + (lane & 3);
    int b_col_local = tile_c + half_t * 4 + (lane & 3);

    __shared__ uint16_t smem_A[2][BM * BK];
    __shared__ uint16_t smem_B[2][BN * BK];

    // 128 threads load 64x64 B: 1 uint4 (16 bytes = 32 FP4 = 2 blocks of 16) per thread
    int load_r = tid >> 1;  // 0..63
    int load_c2 = tid & 1;  // 0..1
    int st_b0 = load_r * 64 + swizzle_c8(load_r, load_c2 * 4 + 0) * 8;
    int st_b1 = load_r * 64 + swizzle_c8(load_r, load_c2 * 4 + 1) * 8;
    int st_b2 = load_r * 64 + swizzle_c8(load_r, load_c2 * 4 + 2) * 8;
    int st_b3 = load_r * 64 + swizzle_c8(load_r, load_c2 * 4 + 3) * 8;

    int total_k_blocks = K >> 4;
    int n_col_blocks = (total_k_blocks + 3) >> 2;
    bool b_row_valid = (n_base + load_r < N);

    auto stage_tile = [&](int s, int kt) {
        int kb0 = kt * 4 + load_c2 * 2;
        int64_t ko = static_cast<int64_t>(kt) * (BK / 2) + load_c2 * 16;

        uint4 b_raw = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sb_pair = 0u;
        if (b_row_valid && kb0 < total_k_blocks) {
            if (kb0 + 1 < total_k_blocks) {
                b_raw = *reinterpret_cast<const uint4*>(
                    B + static_cast<int64_t>(n_base + load_r) * stride_bn + ko);
                int64_t sb_off = swizzle_32_4_4_offset(n_base + load_r, kb0, n_col_blocks);
                sb_pair = *reinterpret_cast<const uint16_t*>(&block_scale_b[sb_off]);
            } else {
                uint2 lo = *reinterpret_cast<const uint2*>(
                    B + static_cast<int64_t>(n_base + load_r) * stride_bn + ko);
                b_raw.x = lo.x; b_raw.y = lo.y;
                sb_pair = block_scale_b[swizzle_32_4_4_offset(n_base + load_r, kb0, n_col_blocks)];
            }
        }
        uint4 u0, u1, u2, u3;
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(make_uint2(b_raw.x, b_raw.y), sb_pair & 0xFFu, u0, u1);
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(make_uint2(b_raw.z, b_raw.w), sb_pair >> 8, u2, u3);
        *reinterpret_cast<uint4*>(&smem_B[s][st_b0]) = u0;
        *reinterpret_cast<uint4*>(&smem_B[s][st_b1]) = u1;
        *reinterpret_cast<uint4*>(&smem_B[s][st_b2]) = u2;
        *reinterpret_cast<uint4*>(&smem_B[s][st_b3]) = u3;

        if (tid < BM * 2) {
            uint4 a_raw = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sa_pair = 0u;
            if (load_r < M && kb0 < total_k_blocks) {
                if (kb0 + 1 < total_k_blocks) {
                    a_raw = *reinterpret_cast<const uint4*>(
                        A + static_cast<int64_t>(load_r) * stride_am + ko);
                    int64_t sa_off = swizzle_32_4_4_offset(load_r, kb0, n_col_blocks);
                    sa_pair = *reinterpret_cast<const uint16_t*>(&block_scale_a[sa_off]);
                } else {
                    uint2 lo = *reinterpret_cast<const uint2*>(
                        A + static_cast<int64_t>(load_r) * stride_am + ko);
                    a_raw.x = lo.x; a_raw.y = lo.y;
                    sa_pair = block_scale_a[swizzle_32_4_4_offset(load_r, kb0, n_col_blocks)];
                }
            }
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(make_uint2(a_raw.x, a_raw.y), sa_pair & 0xFFu, u0, u1);
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(make_uint2(a_raw.z, a_raw.w), sa_pair >> 8, u2, u3);
            *reinterpret_cast<uint4*>(&smem_A[s][st_b0]) = u0;
            *reinterpret_cast<uint4*>(&smem_A[s][st_b1]) = u1;
            *reinterpret_cast<uint4*>(&smem_A[s][st_b2]) = u2;
            *reinterpret_cast<uint4*>(&smem_A[s][st_b3]) = u3;
        }
    };

    float C_acc[WM_TILES][WN_TILES][8];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm)
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            C_acc[wm][0][r] = 0.0f;

    int ld_a_swz = a_row_local & 7;
    int bc0 = warp_n * 16 + b_col_local;
    int ld_b_swz = bc0 & 7;
    int ld_a_base = a_row_local * 64;
    int ld_b_base = bc0 * 64;

    int stage = 0;
    stage_tile(0, k_start);
    __syncthreads();

    for (int kt = k_start; kt < k_end; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < k_end);

        // Prefetch next B & A tile from GMEM while computing current tile
        uint4 pre_b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t pre_sb = 0u;
        uint4 pre_a = make_uint4(0u, 0u, 0u, 0u);
        uint32_t pre_sa = 0u;
        if (has_next) {
            int nkt = kt + 1;
            int kb0 = nkt * 4 + load_c2 * 2;
            int64_t ko = static_cast<int64_t>(nkt) * (BK / 2) + load_c2 * 16;
            if (b_row_valid && kb0 < total_k_blocks) {
                if (kb0 + 1 < total_k_blocks) {
                    pre_b = *reinterpret_cast<const uint4*>(
                        B + static_cast<int64_t>(n_base + load_r) * stride_bn + ko);
                    int64_t sb_off = swizzle_32_4_4_offset(n_base + load_r, kb0, n_col_blocks);
                    pre_sb = *reinterpret_cast<const uint16_t*>(&block_scale_b[sb_off]);
                } else {
                    uint2 lo = *reinterpret_cast<const uint2*>(
                        B + static_cast<int64_t>(n_base + load_r) * stride_bn + ko);
                    pre_b.x = lo.x; pre_b.y = lo.y;
                    pre_sb = block_scale_b[swizzle_32_4_4_offset(n_base + load_r, kb0, n_col_blocks)];
                }
            }
            if (tid < BM * 2 && load_r < M && kb0 < total_k_blocks) {
                if (kb0 + 1 < total_k_blocks) {
                    pre_a = *reinterpret_cast<const uint4*>(
                        A + static_cast<int64_t>(load_r) * stride_am + ko);
                    int64_t sa_off = swizzle_32_4_4_offset(load_r, kb0, n_col_blocks);
                    pre_sa = *reinterpret_cast<const uint16_t*>(&block_scale_a[sa_off]);
                } else {
                    uint2 lo = *reinterpret_cast<const uint2*>(
                        A + static_cast<int64_t>(load_r) * stride_am + ko);
                    pre_a.x = lo.x; pre_a.y = lo.y;
                    pre_sa = block_scale_a[swizzle_32_4_4_offset(load_r, kb0, n_col_blocks)];
                }
            }
        }

        uint2 fa[WM_TILES], fb[1];
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            int c8 = kk >> 1;
            int sub = (kk & 1) * 4;
            int oa = ld_a_base + (ld_a_swz ^ c8) * 8 + sub;
            int ob = ld_b_base + (ld_b_swz ^ c8) * 8 + sub;
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm) {
                fa[wm] = *reinterpret_cast<const uint2*>(&smem_A[cur][oa + wm * 1024]);
            }
            fb[0] = *reinterpret_cast<const uint2*>(&smem_B[cur][ob]);
            nvfp4_hmma_tile_k4<WM_TILES, 1>(C_acc, fa, fb);
        }

        if (has_next) {
            uint4 u0, u1, u2, u3;
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(make_uint2(pre_b.x, pre_b.y), pre_sb & 0xFFu, u0, u1);
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(make_uint2(pre_b.z, pre_b.w), pre_sb >> 8, u2, u3);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b0]) = u0;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b1]) = u1;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b2]) = u2;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b3]) = u3;

            if (tid < BM * 2) {
                nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(make_uint2(pre_a.x, pre_a.y), pre_sa & 0xFFu, u0, u1);
                nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(make_uint2(pre_a.z, pre_a.w), pre_sa >> 8, u2, u3);
                *reinterpret_cast<uint4*>(&smem_A[nxt][st_b0]) = u0;
                *reinterpret_cast<uint4*>(&smem_A[nxt][st_b1]) = u1;
                *reinterpret_cast<uint4*>(&smem_A[nxt][st_b2]) = u2;
                *reinterpret_cast<uint4*>(&smem_A[nxt][st_b3]) = u3;
            }
            __syncthreads();
            stage = nxt;
        }
    }

    if (split_k == 1) {
        float gscale = resolve_global_scale(scale_a, scale_b, alpha_ptr);
        int c0 = n_base + warp_n * 16 + tile_c + (lane & 2);
        int c4 = c0 + 4;
        float b0 = (bias_ptr != nullptr && c0 < N)     ? load_bias_elem(bias_ptr, c0, bias_dtype) : 0.0f;
        float b1 = (bias_ptr != nullptr && c0 + 1 < N) ? load_bias_elem(bias_ptr, c0 + 1, bias_dtype) : 0.0f;
        float b4 = (bias_ptr != nullptr && c4 < N)     ? load_bias_elem(bias_ptr, c4, bias_dtype) : 0.0f;
        float b5 = (bias_ptr != nullptr && c4 + 1 < N) ? load_bias_elem(bias_ptr, c4 + 1, bias_dtype) : 0.0f;

        #pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
            int r0 = wm * 16 + tile_r + half_t * 4 + (lane & 1);
            int r2 = r0 + 2;
            if (r0 < M) {
                int64_t off = static_cast<int64_t>(r0) * stride_cm;
                if (c0 < N)     store_elem(C, off + c0, out_dtype, C_acc[wm][0][0] * gscale + b0);
                if (c0 + 1 < N) store_elem(C, off + c0 + 1, out_dtype, C_acc[wm][0][1] * gscale + b1);
                if (c4 < N)     store_elem(C, off + c4, out_dtype, C_acc[wm][0][4] * gscale + b4);
                if (c4 + 1 < N) store_elem(C, off + c4 + 1, out_dtype, C_acc[wm][0][5] * gscale + b5);
            }
            if (r2 < M) {
                int64_t off = static_cast<int64_t>(r2) * stride_cm;
                if (c0 < N)     store_elem(C, off + c0, out_dtype, C_acc[wm][0][2] * gscale + b0);
                if (c0 + 1 < N) store_elem(C, off + c0 + 1, out_dtype, C_acc[wm][0][3] * gscale + b1);
                if (c4 < N)     store_elem(C, off + c4, out_dtype, C_acc[wm][0][6] * gscale + b4);
                if (c4 + 1 < N) store_elem(C, off + c4 + 1, out_dtype, C_acc[wm][0][7] * gscale + b5);
            }
        }
    } else {
        float* ws = workspace + static_cast<int64_t>(split_idx) * M * N;
        int c0 = n_base + warp_n * 16 + tile_c + (lane & 2);
        int c4 = c0 + 4;
        #pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
            int r0 = wm * 16 + tile_r + half_t * 4 + (lane & 1);
            int r2 = r0 + 2;
            if (r0 < M) {
                int64_t off = static_cast<int64_t>(r0) * N;
                if (c0 < N)     ws[off + c0]     = C_acc[wm][0][0];
                if (c0 + 1 < N) ws[off + c0 + 1] = C_acc[wm][0][1];
                if (c4 < N)     ws[off + c4]     = C_acc[wm][0][4];
                if (c4 + 1 < N) ws[off + c4 + 1] = C_acc[wm][0][5];
            }
            if (r2 < M) {
                int64_t off = static_cast<int64_t>(r2) * N;
                if (c0 < N)     ws[off + c0]     = C_acc[wm][0][2];
                if (c0 + 1 < N) ws[off + c0 + 1] = C_acc[wm][0][3];
                if (c4 < N)     ws[off + c4]     = C_acc[wm][0][6];
                if (c4 + 1 < N) ws[off + c4 + 1] = C_acc[wm][0][7];
            }
        }
    }
}

__global__ void nvfp4_splitk_reduce_kernel(
    const float* __restrict__ workspace,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ alpha_ptr,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    int out_dtype,
    int M, int N, int64_t stride_cm,
    int split_k
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(M) * N;
    if (idx >= total) return;

    int r = static_cast<int>(idx / N);
    int c = static_cast<int>(idx - static_cast<int64_t>(r) * N);

    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += workspace[static_cast<int64_t>(s) * total + idx];
    }
    float gscale = resolve_global_scale(scale_a, scale_b, alpha_ptr);
    float val = sum * gscale;
    if (bias_ptr != nullptr) {
        val += load_bias_elem(bias_ptr, c, bias_dtype);
    }
    store_elem(C, static_cast<int64_t>(r) * stride_cm + c, out_dtype, val);
}

// ============================================================================
// General Spill-Free Kernel (64x128x32, unaligned M/N, any K%16==0)
// ============================================================================
template <bool HI_FIRST>
__global__ void __launch_bounds__(256, 1) nvfp4_gemm_general_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ block_scale_a,
    const uint8_t* __restrict__ block_scale_b,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ alpha_ptr,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    int out_dtype,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bn, int64_t stride_cm
) {
    constexpr int BM = 64, BN = 128, BK = 32;
    constexpr int WM_TILES = 2, WN_TILES = 2;

    int block_m = blockIdx.y;
    int block_n = blockIdx.x;
    int m_base = block_m * BM;
    int n_base = block_n * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;  // 0..1
    int warp_n = warp_id & 3;   // 0..3

    int tile_id = (lane >> 2) & 3;
    int tile_r = (tile_id >> 1) * 8;
    int tile_c = (tile_id & 1) * 8;
    int half_t = (lane >> 4) & 1;
    int a_row_local = tile_r + half_t * 4 + (lane & 3);
    int b_col_local = tile_c + half_t * 4 + (lane & 3);

    __shared__ uint16_t smem_A[2][BM * BK];
    __shared__ uint16_t smem_B[2][BN * BK];

    int total_k_blocks = K >> 4;
    int n_col_blocks = (total_k_blocks + 3) >> 2;

    auto stage_half_tile = [&](
        const uint8_t* g_ptr, const uint8_t* s_ptr, int64_t s_row,
        int r_base, int max_r, int kt, uint16_t* s_tile, int rows_count
    ) {
        // 256 threads load rows_count * 2 blocks of 16 elements (128 or 256 blocks)
        int total_blocks = rows_count * 2;
        if (tid < total_blocks) {
            int r = tid >> 1;
            int c2 = tid & 1;
            int gr = r_base + r;
            int kb = kt * 2 + c2;
            int st0 = r * 32 + swizzle_c4(r, c2 * 2) * 8;
            int st1 = r * 32 + swizzle_c4(r, c2 * 2 + 1) * 8;
            if (gr < max_r && kb < total_k_blocks) {
                const uint8_t* p = g_ptr + static_cast<int64_t>(gr) * s_row + static_cast<int64_t>(kb) * 8;
                uint2 packed;
                if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
                    packed = *reinterpret_cast<const uint2*>(p);
                } else {
                    uint32_t w0 = static_cast<uint32_t>(p[0])
                                | (static_cast<uint32_t>(p[1]) << 8)
                                | (static_cast<uint32_t>(p[2]) << 16)
                                | (static_cast<uint32_t>(p[3]) << 24);
                    uint32_t w1 = static_cast<uint32_t>(p[4])
                                | (static_cast<uint32_t>(p[5]) << 8)
                                | (static_cast<uint32_t>(p[6]) << 16)
                                | (static_cast<uint32_t>(p[7]) << 24);
                    packed = make_uint2(w0, w1);
                }
                uint32_t sc = s_ptr[swizzle_32_4_4_offset(gr, kb, n_col_blocks)];
                uint4 u0, u1;
                nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(packed, sc, u0, u1);
                *reinterpret_cast<uint4*>(&s_tile[st0]) = u0;
                *reinterpret_cast<uint4*>(&s_tile[st1]) = u1;
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_tile[st0]) = z;
                *reinterpret_cast<uint4*>(&s_tile[st1]) = z;
            }
        }
    };

    float C_acc[WM_TILES][WN_TILES][8];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_acc[wm][wn][r] = 0.0f;

    int num_k_tiles = (K + BK - 1) / BK;
    int stage = 0;
    stage_half_tile(A, block_scale_a, stride_am, m_base, M, 0, smem_A[0], BM);
    stage_half_tile(B, block_scale_b, stride_bn, n_base, N, 0, smem_B[0], BN);
    __syncthreads();

    int ar0 = warp_m * 32 + a_row_local;
    int bc0 = warp_n * 32 + b_col_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_b_swz = ((bc0 >> 1) & 3) ^ ((bc0 & 8) >> 2);
    int ld_a_base = ar0 * 32;
    int ld_b_base = bc0 * 32;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < num_k_tiles);
        if (has_next) {
            stage_half_tile(A, block_scale_a, stride_am, m_base, M, kt + 1, smem_A[nxt], BM);
            stage_half_tile(B, block_scale_b, stride_bn, n_base, N, kt + 1, smem_B[nxt], BN);
        }

        uint2 fa[WM_TILES], fb[WN_TILES];
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            int c4 = kk >> 1;
            int sub = (kk & 1) * 4;
            int oa = ld_a_base + (ld_a_swz ^ c4) * 8 + sub;
            int ob = ld_b_base + (ld_b_swz ^ c4) * 8 + sub;
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm) {
                fa[wm] = *reinterpret_cast<const uint2*>(&smem_A[cur][oa + wm * 512]);
            }
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn) {
                fb[wn] = *reinterpret_cast<const uint2*>(&smem_B[cur][ob + wn * 512]);
            }
            nvfp4_hmma_tile_k4<WM_TILES, WN_TILES>(C_acc, fa, fb);
        }

        if (has_next) {
            __syncthreads();
            stage = nxt;
        }
    }

    float gscale = resolve_global_scale(scale_a, scale_b, alpha_ptr);
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        int r0 = m_base + warp_m * 32 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
        int r2 = r0 + 2;
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
            int c0 = n_base + warp_n * 32 + wn * 16 + tile_c + (lane & 2);
            int c4 = c0 + 4;
            float v0 = C_acc[wm][wn][0] * gscale;
            float v1 = C_acc[wm][wn][1] * gscale;
            float v2 = C_acc[wm][wn][2] * gscale;
            float v3 = C_acc[wm][wn][3] * gscale;
            float v4 = C_acc[wm][wn][4] * gscale;
            float v5 = C_acc[wm][wn][5] * gscale;
            float v6 = C_acc[wm][wn][6] * gscale;
            float v7 = C_acc[wm][wn][7] * gscale;

            if (bias_ptr != nullptr) {
                float b0 = (c0 < N)     ? load_bias_elem(bias_ptr, c0, bias_dtype) : 0.0f;
                float b1 = (c0 + 1 < N) ? load_bias_elem(bias_ptr, c0 + 1, bias_dtype) : 0.0f;
                float b4 = (c4 < N)     ? load_bias_elem(bias_ptr, c4, bias_dtype) : 0.0f;
                float b5 = (c4 + 1 < N) ? load_bias_elem(bias_ptr, c4 + 1, bias_dtype) : 0.0f;
                v0 += b0; v1 += b1; v4 += b4; v5 += b5;
                v2 += b0; v3 += b1; v6 += b4; v7 += b5;
            }

            if (r0 < M) {
                int64_t row_off = static_cast<int64_t>(r0) * stride_cm;
                if (c0 < N)     store_elem(C, row_off + c0, out_dtype, v0);
                if (c0 + 1 < N) store_elem(C, row_off + c0 + 1, out_dtype, v1);
                if (c4 < N)     store_elem(C, row_off + c4, out_dtype, v4);
                if (c4 + 1 < N) store_elem(C, row_off + c4 + 1, out_dtype, v5);
            }
            if (r2 < M) {
                int64_t row_off = static_cast<int64_t>(r2) * stride_cm;
                if (c0 < N)     store_elem(C, row_off + c0, out_dtype, v2);
                if (c0 + 1 < N) store_elem(C, row_off + c0 + 1, out_dtype, v3);
                if (c4 < N)     store_elem(C, row_off + c4, out_dtype, v6);
                if (c4 + 1 < N) store_elem(C, row_off + c4 + 1, out_dtype, v7);
            }
        }
    }
}

template <bool HI_FIRST>
void dispatch_nvfp4_gemm_typed(
    const uint8_t* A, const uint8_t* B,
    const uint8_t* block_scale_a, const uint8_t* block_scale_b,
    const float* scale_a, const float* scale_b, const float* alpha_ptr,
    const void* bias_ptr, int bias_dtype,
    void* C, float* workspace, int out_dtype,
    int M, int N, int K,
    int64_t sam, int64_t sbn, int64_t scm,
    int split_k, cudaStream_t stream
) {
    bool narrow_ptr_ok = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0)
                      && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0)
                      && (sam % 16 == 0) && (sbn % 16 == 0);

    // Zero-workspace warp-cooperative decode for M == 1 (4x MLP LDG.128 on B, sector-coalesced scales);
    // M in [2..32] uses Tensor Core HMMA.884 nvfp4_narrow_64x64_nt with per-stream persistent scratch.
    bool warp_decode_ok = (M == 1)
                       && ((reinterpret_cast<uintptr_t>(A) & 7u) == 0)
                       && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0)
                       && (sam % 8 == 0) && (sbn % 16 == 0)
                       && (N >= 640)
                       && (K >= 256);
    if (warp_decode_ok) {
        dim3 grid((N + 7) / 8);
        nvfp4_decode_warp_nt<1, 4096, HI_FIRST><<<grid, 256, 0, stream>>>(
            A, B, block_scale_a, block_scale_b, scale_a, scale_b, alpha_ptr,
            bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sbn, scm);
        return;
    }

    if (M <= 32 && narrow_ptr_ok && (K % 64 == 0)) {
        int grid_n = (N + 63) / 64;
        int num_k_tiles = (K + 63) / 64;
        int k_tiles_per_split = (num_k_tiles + split_k - 1) / split_k;
        dim3 grid(grid_n, 1, split_k);
        if (M <= 16) {
            nvfp4_narrow_64x64_nt<16, HI_FIRST><<<grid, 128, 0, stream>>>(
                A, B, block_scale_a, block_scale_b, scale_a, scale_b, alpha_ptr,
                bias_ptr, bias_dtype, C, workspace, out_dtype,
                M, N, K, sam, sbn, scm, split_k, k_tiles_per_split);
        } else {
            nvfp4_narrow_64x64_nt<32, HI_FIRST><<<grid, 128, 0, stream>>>(
                A, B, block_scale_a, block_scale_b, scale_a, scale_b, alpha_ptr,
                bias_ptr, bias_dtype, C, workspace, out_dtype,
                M, N, K, sam, sbn, scm, split_k, k_tiles_per_split);
        }
        if (split_k > 1) {
            int64_t total = static_cast<int64_t>(M) * N;
            int threads = 256;
            int blocks = static_cast<int>((total + threads - 1) / threads);
            nvfp4_splitk_reduce_kernel<<<blocks, threads, 0, stream>>>(
                workspace, scale_a, scale_b, alpha_ptr, bias_ptr, bias_dtype,
                C, out_dtype, M, N, scm, split_k);
        }
        return;
    }

    bool ptr_aligned = ((reinterpret_cast<uintptr_t>(A) & 7u) == 0)
                    && ((reinterpret_cast<uintptr_t>(B) & 7u) == 0)
                    && ((reinterpret_cast<uintptr_t>(C) & 7u) == 0);

    bool fast_nt = ptr_aligned
                && (sam % 8 == 0) && (sbn % 8 == 0) && (scm % 4 == 0)
                && (M > 32) && (M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0);

    if (fast_nt) {
        int tiles256 = (M / 256) * (N / 256);
        int waves256 = (tiles256 + 79) / 80;
        int waves128 = ((M / 256) * (N / 128) + 79) / 80;
        if ((out_dtype != 2) && ((reinterpret_cast<uintptr_t>(C) & 15u) == 0) && (scm % 8 == 0)
            && (M % 256 == 0) && (N % 256 == 0) && (tiles256 >= 80)
            && (waves128 * 112 > waves256 * 200)) {
            static std::atomic<uint64_t> smem_init_mask{0};
            int dev = 0;
            cudaGetDevice(&dev);
            uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
            if ((smem_init_mask.load(std::memory_order_relaxed) & bit) == 0) {
                cudaFuncSetAttribute(
                    nvfp4_gmem_unpack_256x256x32_f16acc_1cta_nt<HI_FIRST, 0>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                cudaFuncSetAttribute(
                    nvfp4_gmem_unpack_256x256x32_f16acc_1cta_nt<HI_FIRST, 1>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                smem_init_mask.fetch_or(bit, std::memory_order_relaxed);
            }
            dim3 grid(N / 256, M / 256);
            if (out_dtype == 0) {
                nvfp4_gmem_unpack_256x256x32_f16acc_1cta_nt<HI_FIRST, 0><<<grid, 256, 65536, stream>>>(
                    A, B, block_scale_a, block_scale_b, scale_a, scale_b, alpha_ptr,
                    bias_ptr, bias_dtype, C, M, N, K, sam, sbn, scm);
            } else {
                nvfp4_gmem_unpack_256x256x32_f16acc_1cta_nt<HI_FIRST, 1><<<grid, 256, 65536, stream>>>(
                    A, B, block_scale_a, block_scale_b, scale_a, scale_b, alpha_ptr,
                    bias_ptr, bias_dtype, C, M, N, K, sam, sbn, scm);
            }
            return;
        }
        if ((M % 256 == 0) && ((M / 256) * (N / 128) >= 80)) {
            dim3 grid(N / 128, M / 256);
            nvfp4_gmem_unpack_256x128x32_1cta_nt<HI_FIRST><<<grid, 256, 0, stream>>>(
                A, B, block_scale_a, block_scale_b, scale_a, scale_b, alpha_ptr,
                bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sbn, scm);
        } else {
            dim3 grid(N / 128, M / 128);
            nvfp4_gmem_unpack_128x128x32_2cta_nt<HI_FIRST><<<grid, 128, 0, stream>>>(
                A, B, block_scale_a, block_scale_b, scale_a, scale_b, alpha_ptr,
                bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sbn, scm);
        }
        return;
    }

    dim3 grid((N + 127) / 128, (M + 63) / 64);
    nvfp4_gemm_general_kernel<HI_FIRST><<<grid, 256, 0, stream>>>(
        A, B, block_scale_a, block_scale_b, scale_a, scale_b, alpha_ptr,
        bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sbn, scm);
}

}  // namespace

int compute_nvfp4_split_k(int M, int N, int K, const uint8_t* A, const uint8_t* B, int64_t sam, int64_t sbn) {
    bool warp_decode_ok = (M == 1)
                       && ((reinterpret_cast<uintptr_t>(A) & 7u) == 0)
                       && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0)
                       && (sam % 8 == 0) && (sbn % 16 == 0)
                       && (N >= 640)
                       && (K >= 256);
    if (warp_decode_ok) {
        return 1;
    }
    bool narrow_ptr_ok = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0)
                      && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0)
                      && (sam % 16 == 0) && (sbn % 16 == 0);
    if (M > 32 || !narrow_ptr_ok || (K % 64 != 0)) {
        return 1;
    }
    int grid_n = (N + 63) / 64;
    int num_k_tiles = (K + 63) / 64;
    int split_k = 1;
    for (int cand : {16, 8, 4, 2}) {
        if (num_k_tiles >= cand * 2 && grid_n * cand <= 1024) {
            if (grid_n * (cand / 2) < 320) {
                split_k = cand;
                break;
            }
        }
    }
    return split_k;
}

void launch_nvfp4_gemm_raw(
    const uint8_t* A, const uint8_t* B,
    const uint8_t* block_scale_a, const uint8_t* block_scale_b,
    const float* scale_a, const float* scale_b, const float* alpha_ptr,
    const void* bias_ptr, int bias_dtype,
    void* C, float* workspace, int out_dtype,
    int M, int N, int K,
    int64_t sam, int64_t sbn, int64_t scm,
    int split_k, bool hi_first, cudaStream_t stream
) {
    if (hi_first) {
        dispatch_nvfp4_gemm_typed<true>(
            A, B, block_scale_a, block_scale_b, scale_a, scale_b, alpha_ptr,
            bias_ptr, bias_dtype, C, workspace, out_dtype, M, N, K, sam, sbn, scm, split_k, stream);
    } else {
        dispatch_nvfp4_gemm_typed<false>(
            A, B, block_scale_a, block_scale_b, scale_a, scale_b, alpha_ptr,
            bias_ptr, bias_dtype, C, workspace, out_dtype, M, N, K, sam, sbn, scm, split_k, stream);
    }
}

// ============================================================================
// Zero-Copy NVFP4 QLoRA Backward dX Kernel: dX[M, K_orig] = G[M, N] @ W_dequant[N, K]
// Unpacks W tiles (32x128) on the fly in SMEM via pure-ALU PRMT LUT (0 full-weight HBM2 copy!),
// uses tile exponent-factored BF16 for G (preserves 1e-25..1e12 gradients) + HMMA.884.F32 row.row.
// ============================================================================
template <bool HI_FIRST>
__global__ void __launch_bounds__(256, 1) nvfp4_bwd_dx_kernel(
    const uint16_t* __restrict__ G,            // [M, N] BF16 (row-major)
    const uint8_t* __restrict__ W,             // [N_pad, K_pad/2] packed NVFP4
    const uint8_t* __restrict__ block_scale_w, // SWIZZLE_32_4_4 for [N_pad, K_pad/16]
    const float* __restrict__ weight_scale,    // scalar FP32
    uint16_t* __restrict__ dX,                 // [M, K_orig] BF16 (row-major)
    int M, int N, int K_orig, int K_pad,
    int64_t stride_gm, int64_t stride_wn, int64_t stride_dxm
) {
    constexpr int BM = 64;
    constexpr int BN = 128;  // output columns along K (8 blocks of 16)
    constexpr int BK = 32;   // reduction along N
    constexpr int G_STRIDE = BK + 8;  // 40
    constexpr int W_STRIDE = BN + 8;  // 136

    int m_base = blockIdx.y * BM;
    int k_base = blockIdx.x * BN;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;  // 0..1 (32 rows/warp -> 2x16)
    int warp_n = warp_id & 3;   // 0..3 (32 cols/warp -> 2x16)

    int tile_id = (lane >> 2) & 3;
    int tile_r = (tile_id >> 1) * 8;
    int tile_c = (tile_id & 1) * 8;
    int half_t = (lane >> 4) & 1;
    int a_row_local = tile_r + half_t * 4 + (lane & 3);
    int b_col_local_base = tile_c + half_t * 4;
    int k_lane = lane & 3;

    // 64*40*2 + 32*136*2 + 64*4 = 5120 + 8704 + 256 = 14080 bytes/stage -> 28160 bytes double-buffered
    __shared__ uint16_t smem_G[2][BM * G_STRIDE];
    __shared__ uint16_t smem_W[2][BK * W_STRIDE];
    __shared__ float smem_Gs[2][BM];

    int total_k_blocks = K_pad >> 4;
    int n_col_blocks = (total_k_blocks + 3) >> 2;
    int k_blk_base = k_base >> 4;

    float C_master[2][2][8];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_master[wm][wn][r] = 0.0f;

    auto stage_tile = [&](int n_off, int s) {
        // 1. Load G[64, 32] (BF16) -> per-row exponent-shifted FP16 on INT32 ALU
        for (int idx = tid; idx < BM * BK; idx += 256) {
            int r = idx >> 5;
            int c = idx & 31;
            int gr = m_base + r;
            int gc = n_off + c;
            uint16_t v = (gr < M && gc < N) ? G[static_cast<int64_t>(gr) * stride_gm + gc] : 0u;
            smem_G[s][r * G_STRIDE + c] = v;
        }
        // 2. Unpack W[32, 128] (256 blocks of 16 -> exactly 1 block per thread!)
        {
            int wr = tid >> 3;        // 0..31 along N
            int bk_loc = tid & 7;     // 0..7 along K
            int gn = n_off + wr;
            int kb = k_blk_base + bk_loc;
            uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 out1 = make_uint4(0u, 0u, 0u, 0u);
            if (gn < N && kb < total_k_blocks) {
                uint2 w_raw = *reinterpret_cast<const uint2*>(
                    W + static_cast<int64_t>(gn) * stride_wn + static_cast<int64_t>(kb) * 8);
                uint32_t sb = block_scale_w[swizzle_32_4_4_offset(gn, kb, n_col_blocks)];
                nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(w_raw, sb, out0, out1);
            }
            *reinterpret_cast<uint4*>(&smem_W[s][wr * W_STRIDE + bk_loc * 16 + 0]) = out0;
            *reinterpret_cast<uint4*>(&smem_W[s][wr * W_STRIDE + bk_loc * 16 + 8]) = out1;
        }
        __syncthreads();
        // Per-row E_max reduction over G[64, 32] (4 threads per row, 8 elems/thread)
        {
            int r = tid >> 2;         // 0..63
            int k_sub = (tid & 3) * 8;
            uint4 raw = *reinterpret_cast<const uint4*>(&smem_G[s][r * G_STRIDE + k_sub]);
            auto max_e = [](uint32_t u) {
                uint32_t e0 = (u >> 7) & 0xFFu;
                uint32_t e1 = (u >> 23) & 0xFFu;
                e0 = (e0 < 255u) ? e0 : 0u;
                e1 = (e1 < 255u) ? e1 : 0u;
                return static_cast<int>(max(e0, e1));
            };
            int emax = max(max(max_e(raw.x), max_e(raw.y)), max(max_e(raw.z), max_e(raw.w)));
            emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 1));
            emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 2));
            int eff_emax = (emax <= 0) ? 285 : (emax < 30 ? 30 : emax);
            int e_shift = eff_emax - 30;
            uint4 conv = make_uint4(
                bf16x2_to_shifted_fp16x2(raw.x, e_shift),
                bf16x2_to_shifted_fp16x2(raw.y, e_shift),
                bf16x2_to_shifted_fp16x2(raw.z, e_shift),
                bf16x2_to_shifted_fp16x2(raw.w, e_shift));
            *reinterpret_cast<uint4*>(&smem_G[s][r * G_STRIDE + k_sub]) = conv;
            if ((tid & 3) == 0) {
                smem_Gs[s][r] = (emax <= 0) ? 0.0f : make_pow2_scale(eff_emax);
            }
        }
    };

    int num_n_tiles = (N + BK - 1) / BK;
    int stage = 0;
    stage_tile(0, 0);
    __syncthreads();

    for (int nt = 0; nt < num_n_tiles; ++nt) {
        int cur = stage;
        int nxt = stage ^ 1;
        if (nt + 1 < num_n_tiles) {
            stage_tile((nt + 1) * BK, nxt);
        }

        float C_local[2][2][8];
        #pragma unroll
        for (int wm = 0; wm < 2; ++wm)
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn)
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    C_local[wm][wn][r] = 0.0f;

        uint32_t fa[2][2], fb[2][2];
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 4) {
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                uint2 ld = *reinterpret_cast<const uint2*>(
                    &smem_G[cur][(warp_m * 32 + wm * 16 + a_row_local) * G_STRIDE + kk]);
                fa[wm][0] = ld.x;
                fa[wm][1] = ld.y;
            }
            int bk = kk + k_lane;
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                uint2 ld = *reinterpret_cast<const uint2*>(
                    &smem_W[cur][bk * W_STRIDE + warp_n * 32 + wn * 16 + b_col_local_base]);
                fb[wn][0] = ld.x;
                fb[wn][1] = ld.y;
            }
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                #pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    mma_m8n8k4_row_row_f32(C_local[wm][wn], fa[wm], fb[wn], C_local[wm][wn]);
                }
            }
        }

        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            int r0 = warp_m * 32 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
            float gs0 = smem_Gs[cur][r0];
            float gs2 = smem_Gs[cur][r0 + 2];
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                C_master[wm][wn][0] = fmaf(C_local[wm][wn][0], gs0, C_master[wm][wn][0]);
                C_master[wm][wn][1] = fmaf(C_local[wm][wn][1], gs0, C_master[wm][wn][1]);
                C_master[wm][wn][2] = fmaf(C_local[wm][wn][2], gs2, C_master[wm][wn][2]);
                C_master[wm][wn][3] = fmaf(C_local[wm][wn][3], gs2, C_master[wm][wn][3]);
                C_master[wm][wn][4] = fmaf(C_local[wm][wn][4], gs0, C_master[wm][wn][4]);
                C_master[wm][wn][5] = fmaf(C_local[wm][wn][5], gs0, C_master[wm][wn][5]);
                C_master[wm][wn][6] = fmaf(C_local[wm][wn][6], gs2, C_master[wm][wn][6]);
                C_master[wm][wn][7] = fmaf(C_local[wm][wn][7], gs2, C_master[wm][wn][7]);
            }
        }

        if (nt + 1 < num_n_tiles) {
            __syncthreads();
            stage = nxt;
        }
    }

    float ws = *weight_scale;
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        int r0 = m_base + warp_m * 32 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
        int r2 = r0 + 2;
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            int c0 = k_base + warp_n * 32 + wn * 16 + tile_c + (lane & 2);
            int c4 = c0 + 4;
            if (r0 < M) {
                int64_t ro = static_cast<int64_t>(r0) * stride_dxm;
                if (c0 < K_orig)     dX[ro + c0]     = f32_to_bf16_rn(C_master[wm][wn][0] * ws);
                if (c0 + 1 < K_orig) dX[ro + c0 + 1] = f32_to_bf16_rn(C_master[wm][wn][1] * ws);
                if (c4 < K_orig)     dX[ro + c4]     = f32_to_bf16_rn(C_master[wm][wn][4] * ws);
                if (c4 + 1 < K_orig) dX[ro + c4 + 1] = f32_to_bf16_rn(C_master[wm][wn][5] * ws);
            }
            if (r2 < M) {
                int64_t ro = static_cast<int64_t>(r2) * stride_dxm;
                if (c0 < K_orig)     dX[ro + c0]     = f32_to_bf16_rn(C_master[wm][wn][2] * ws);
                if (c0 + 1 < K_orig) dX[ro + c0 + 1] = f32_to_bf16_rn(C_master[wm][wn][3] * ws);
                if (c4 < K_orig)     dX[ro + c4]     = f32_to_bf16_rn(C_master[wm][wn][6] * ws);
                if (c4 + 1 < K_orig) dX[ro + c4 + 1] = f32_to_bf16_rn(C_master[wm][wn][7] * ws);
            }
        }
    }
}

// Pre-pass: 1 warp per row of G[M, N] (N-contiguous BF16) for fast NVFP4 bwd_dx
__global__ void nvfp4_bwd_bf16_row_scales(
    const uint16_t* __restrict__ X,
    int rows, int K, int64_t stride_row,
    uint32_t* __restrict__ out_shift2,
    float* __restrict__ out_scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= rows) return;

    const uint16_t* row_ptr = X + static_cast<int64_t>(row) * stride_row;
    int k_vec = K >> 3;
    int local_max = 0;
    auto max_e2 = [](uint32_t u) {
        uint32_t e0 = (u >> 7) & 0xFFu;
        uint32_t e1 = (u >> 23) & 0xFFu;
        e0 = (e0 < 255u) ? e0 : 0u;
        e1 = (e1 < 255u) ? e1 : 0u;
        return static_cast<int>(max(e0, e1));
    };
    for (int v = lane; v < k_vec; v += 32) {
        uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + v * 8);
        local_max = max(local_max, max(max(max_e2(raw.x), max_e2(raw.y)), max(max_e2(raw.z), max_e2(raw.w))));
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        local_max = max(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    if (lane == 0) {
        int eff_emax = (local_max <= 0) ? 285 : (local_max < 30 ? 30 : local_max);
        uint32_t sh = static_cast<uint32_t>((eff_emax - 30) << 7);
        out_shift2[row] = sh | (sh << 16);
        out_scale[row] = (local_max <= 0) ? 0.0f : make_pow2_scale(eff_emax);
    }
}

__device__ __forceinline__ uint32_t nvfp4_bwd_bf16x2_shift(uint32_t x2, uint32_t sh2) {
    uint32_t mag  = x2 & 0x7FFF7FFFu;
    uint32_t sign = x2 & 0x80008000u;
    uint32_t ge   = __vsetgeu2(mag, sh2 + 0x00800080u);
    uint32_t nz   = __vsetgeu2(mag, 0x00800080u);
    uint32_t mask = (ge & nz) * 0xFFFFu;
    uint32_t diff = mag - sh2;
    return (sign | ((diff << 3) & 0x7FFF7FFFu)) & mask;
}

__device__ __forceinline__ uint4 nvfp4_bwd_conv_u4(uint4 raw, uint32_t sh2) {
    return make_uint4(
        nvfp4_bwd_bf16x2_shift(raw.x, sh2),
        nvfp4_bwd_bf16x2_shift(raw.y, sh2),
        nvfp4_bwd_bf16x2_shift(raw.z, sh2),
        nvfp4_bwd_bf16x2_shift(raw.w, sh2));
}

// Fast 128x128x32 2-CTA Zero-Copy NVFP4 QLoRA Backward dX Kernel (4 warps = 2x2 of 64x64, 32 KB SMEM)
// Pre-computes per-row BF16 scales on G, overlaps W PRMT unpack with HMMA.884.F32 row.row (~65 TF, 0 spills!)
template <bool HI_FIRST>
__global__ void __launch_bounds__(128, 2) nvfp4_bwd_dx_128x128x32_2cta(
    const uint16_t* __restrict__ G,
    const uint32_t* __restrict__ shift2_G,
    const float* __restrict__ scale_G,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ block_scale_w,
    const float* __restrict__ weight_scale,
    uint16_t* __restrict__ dX,
    int M, int N, int K,
    int64_t stride_gm, int64_t stride_wn, int64_t stride_dxm
) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int A_ELEMS = BM * BK;
    constexpr int B_ELEMS = BK * BN;

    int grid_m = M >> 7;
    int grid_n = K >> 7;
    int linear_id = blockIdx.y * gridDim.x + blockIdx.x;
    constexpr int GROUP_M = 8;
    int width_in_group = GROUP_M * grid_n;
    int group_id = linear_id / width_in_group;
    int first_m = group_id * GROUP_M;
    int group_size_m = min(grid_m - first_m, GROUP_M);
    int block_m = first_m + ((linear_id % width_in_group) % group_size_m);
    int block_k = (linear_id % width_in_group) / group_size_m;

    int m_base = block_m * BM;
    int k_base = block_k * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;

    int tile_id = (lane >> 2) & 3;
    int tile_r = (tile_id >> 1) * 8;
    int tile_c = (tile_id & 1) * 8;
    int half_t = (lane >> 4) & 1;
    int a_row_local = tile_r + half_t * 4 + (lane & 3);
    int b_col_local_base = tile_c + half_t * 4;

    __shared__ uint16_t smem_G[2][A_ELEMS];
    __shared__ uint16_t smem_W[2][B_ELEMS];

    // G[128, 32] load mapping (4 x uint4/thread)
    int load_ar0 = tid >> 2;  // 0..31
    int load_ac4 = tid & 3;   // 0..3
    uint32_t shG0 = shift2_G[m_base + load_ar0];
    uint32_t shG1 = shift2_G[m_base + load_ar0 + 32];
    uint32_t shG2 = shift2_G[m_base + load_ar0 + 64];
    uint32_t shG3 = shift2_G[m_base + load_ar0 + 96];
    int st_g0 = load_ar0 * 32 + swizzle_c4(load_ar0, load_ac4) * 8;

    // W[32, 128] load mapping (2 blocks of 16 per thread: rows wr0, wr0+16; 8 blocks along K)
    int load_wr0 = tid >> 3;   // 0..15
    int load_bk_loc = tid & 7; // 0..7
    int c8_0 = load_bk_loc * 2;
    int c8_1 = c8_0 + 1;
    auto swz_b = [](int k, int c8) { return c8 ^ ((k & 3) << 1); };
    int st_w0_0 = load_wr0 * BN + swz_b(load_wr0, c8_0) * 8;
    int st_w0_1 = load_wr0 * BN + swz_b(load_wr0, c8_1) * 8;
    int st_w1_0 = (load_wr0 + 16) * BN + swz_b(load_wr0, c8_0) * 8;
    int st_w1_1 = (load_wr0 + 16) * BN + swz_b(load_wr0, c8_1) * 8;

    int total_k_blocks = K >> 4;
    int n_col_blocks = (total_k_blocks + 3) >> 2;
    int kb_global = (k_base >> 4) + load_bk_loc;

    int ar0 = warp_m * 64 + a_row_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_a_base = ar0 * 32;

    int k_lane = lane & 3;
    int b_swz_xor = k_lane << 1;
    int bc_base = warp_n * 64 + b_col_local_base;
    int ld_b_col[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int bc = bc_base + i * 16;
        int c8 = bc >> 3;
        ld_b_col[i] = ((c8 ^ b_swz_xor) << 3) + (bc & 4);
    }

    const uint16_t* gG0 = G + static_cast<int64_t>(m_base + load_ar0) * stride_gm + load_ac4 * 8;
    const uint8_t* gW0 = W + static_cast<int64_t>(load_wr0) * stride_wn + static_cast<int64_t>(kb_global) * 8;

    float C_acc[4][4][8];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_acc[wm][wn][r] = 0.0f;

    {
        uint4 g0 = *reinterpret_cast<const uint4*>(gG0);
        uint4 g1 = *reinterpret_cast<const uint4*>(gG0 + static_cast<int64_t>(32) * stride_gm);
        uint4 g2 = *reinterpret_cast<const uint4*>(gG0 + static_cast<int64_t>(64) * stride_gm);
        uint4 g3 = *reinterpret_cast<const uint4*>(gG0 + static_cast<int64_t>(96) * stride_gm);
        uint2 w0 = *reinterpret_cast<const uint2*>(gW0);
        uint2 w1 = *reinterpret_cast<const uint2*>(gW0 + static_cast<int64_t>(16) * stride_wn);
        uint32_t sb0 = block_scale_w[swizzle_32_4_4_offset(load_wr0, kb_global, n_col_blocks)];
        uint32_t sb1 = block_scale_w[swizzle_32_4_4_offset(load_wr0 + 16, kb_global, n_col_blocks)];
        *reinterpret_cast<uint4*>(&smem_G[0][st_g0])        = nvfp4_bwd_conv_u4(g0, shG0);
        *reinterpret_cast<uint4*>(&smem_G[0][st_g0 + 1024]) = nvfp4_bwd_conv_u4(g1, shG1);
        *reinterpret_cast<uint4*>(&smem_G[0][st_g0 + 2048]) = nvfp4_bwd_conv_u4(g2, shG2);
        *reinterpret_cast<uint4*>(&smem_G[0][st_g0 + 3072]) = nvfp4_bwd_conv_u4(g3, shG3);
        uint4 u0, u1;
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(w0, sb0, u0, u1);
        *reinterpret_cast<uint4*>(&smem_W[0][st_w0_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_W[0][st_w0_1]) = u1;
        nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(w1, sb1, u0, u1);
        *reinterpret_cast<uint4*>(&smem_W[0][st_w1_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_W[0][st_w1_1]) = u1;
    }
    __syncthreads();

    auto hmma_nn_64x64_k4 = [&](const uint2 fa[4], const uint2 fb[4]) {
        #pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            uint32_t a[2] = {fa[wm].x, fa[wm].y};
            if ((wm & 1) == 0) {
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    uint32_t b[2] = {fb[wn].x, fb[wn].y};
                    mma_m8n8k4_row_row_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
                }
            } else {
                #pragma unroll
                for (int wn = 3; wn >= 0; --wn) {
                    uint32_t b[2] = {fb[wn].x, fb[wn].y};
                    mma_m8n8k4_row_row_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
                }
            }
        }
    };

    auto load_ab_kk = [&](int s, int kk, uint2 out_fa[4], uint2 out_fb[4]) {
        int c4 = kk >> 1;
        int sub = (kk & 1) * 4;
        int oa = ld_a_base + (ld_a_swz ^ c4) * 8 + sub;
        int bk = kk * 4 + k_lane;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_fa[i] = *reinterpret_cast<const uint2*>(&smem_G[s][oa + i * 512]);
            out_fb[i] = *reinterpret_cast<const uint2*>(&smem_W[s][bk * BN + ld_b_col[i]]);
        }
    };

    uint2 fa[2][4];
    uint2 fb[2][4];
    load_ab_kk(0, 0, fa[0], fb[0]);

    int num_n = N >> 5;
    int stage = 0;
    for (int nt = 0; nt < num_n; ++nt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (nt + 1 < num_n);
        int no = (nt + 1) * BK;

        uint4 pre_g0, pre_g1, pre_g2, pre_g3;
        uint2 pre_w0, pre_w1;
        uint32_t pre_sb0 = 0, pre_sb1 = 0;
        if (has_next) {
            pre_g0 = *reinterpret_cast<const uint4*>(gG0 + no);
            pre_g1 = *reinterpret_cast<const uint4*>(gG0 + static_cast<int64_t>(32) * stride_gm + no);
            pre_g2 = *reinterpret_cast<const uint4*>(gG0 + static_cast<int64_t>(64) * stride_gm + no);
            pre_g3 = *reinterpret_cast<const uint4*>(gG0 + static_cast<int64_t>(96) * stride_gm + no);
        }

        load_ab_kk(cur, 1, fa[1], fb[1]);
        hmma_nn_64x64_k4(fa[0], fb[0]);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        if (has_next) {
            pre_w0 = *reinterpret_cast<const uint2*>(gW0 + static_cast<int64_t>(no) * stride_wn);
            pre_w1 = *reinterpret_cast<const uint2*>(gW0 + static_cast<int64_t>(no + 16) * stride_wn);
            pre_sb0 = block_scale_w[swizzle_32_4_4_offset(no + load_wr0, kb_global, n_col_blocks)];
            pre_sb1 = block_scale_w[swizzle_32_4_4_offset(no + load_wr0 + 16, kb_global, n_col_blocks)];
        }
        hmma_nn_64x64_k4(fa[1], fb[1]);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_G[nxt][st_g0])        = nvfp4_bwd_conv_u4(pre_g0, shG0);
            *reinterpret_cast<uint4*>(&smem_G[nxt][st_g0 + 1024]) = nvfp4_bwd_conv_u4(pre_g1, shG1);
        }
        hmma_nn_64x64_k4(fa[0], fb[0]);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_G[nxt][st_g0 + 2048]) = nvfp4_bwd_conv_u4(pre_g2, shG2);
            *reinterpret_cast<uint4*>(&smem_G[nxt][st_g0 + 3072]) = nvfp4_bwd_conv_u4(pre_g3, shG3);
        }
        hmma_nn_64x64_k4(fa[1], fb[1]);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(pre_w0, pre_sb0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_W[nxt][st_w0_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_W[nxt][st_w0_1]) = u1;
        }
        hmma_nn_64x64_k4(fa[0], fb[0]);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        if (has_next) {
            uint4 u0, u1;
            nvfp4_u2_to_scaled_fp16_u4x2<HI_FIRST>(pre_w1, pre_sb1, u0, u1);
            *reinterpret_cast<uint4*>(&smem_W[nxt][st_w1_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_W[nxt][st_w1_1]) = u1;
        }
        hmma_nn_64x64_k4(fa[1], fb[1]);

        load_ab_kk(cur, 7, fa[1], fb[1]);
        hmma_nn_64x64_k4(fa[0], fb[0]);

        hmma_nn_64x64_k4(fa[1], fb[1]);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kk(nxt, 0, fa[0], fb[0]);
        }
    }

    float ws = *weight_scale;
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        int r0 = m_base + warp_m * 64 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
        float sg0 = scale_G[r0];
        float sg2 = scale_G[r0 + 2];
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            int c0 = k_base + warp_n * 64 + wn * 16 + tile_c + (lane & 2);
            *reinterpret_cast<uint32_t*>(dX + static_cast<int64_t>(r0) * stride_dxm + c0) =
                f32x2_to_bf16x2_rn((C_acc[wm][wn][0] * sg0) * ws, (C_acc[wm][wn][1] * sg0) * ws);
            *reinterpret_cast<uint32_t*>(dX + static_cast<int64_t>(r0) * stride_dxm + c0 + 4) =
                f32x2_to_bf16x2_rn((C_acc[wm][wn][4] * sg0) * ws, (C_acc[wm][wn][5] * sg0) * ws);
            *reinterpret_cast<uint32_t*>(dX + static_cast<int64_t>(r0 + 2) * stride_dxm + c0) =
                f32x2_to_bf16x2_rn((C_acc[wm][wn][2] * sg2) * ws, (C_acc[wm][wn][3] * sg2) * ws);
            *reinterpret_cast<uint32_t*>(dX + static_cast<int64_t>(r0 + 2) * stride_dxm + c0 + 4) =
                f32x2_to_bf16x2_rn((C_acc[wm][wn][6] * sg2) * ws, (C_acc[wm][wn][7] * sg2) * ws);
        }
    }
}

void launch_nvfp4_bwd_dx_raw(
    const uint16_t* G,
    const uint8_t* W,
    const uint8_t* block_scale_w,
    const float* weight_scale,
    uint16_t* dX,
    void* workspace_ptr,
    int M, int N, int K_orig, int K_pad,
    int64_t stride_gm, int64_t stride_wn, int64_t stride_dxm,
    bool hi_first, cudaStream_t stream
) {
    bool fast_ok = (workspace_ptr != nullptr)
                && ((reinterpret_cast<uintptr_t>(G) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(W) & 7u) == 0)
                && ((reinterpret_cast<uintptr_t>(dX) & 3u) == 0)
                && (M % 128 == 0) && (N % 32 == 0) && (K_orig == K_pad) && (K_orig % 128 == 0)
                && (stride_gm % 8 == 0) && (stride_wn % 8 == 0) && (stride_dxm % 4 == 0);
    if (fast_ok) {
        uint32_t* shG = reinterpret_cast<uint32_t*>(workspace_ptr);
        float* scG    = reinterpret_cast<float*>(shG + M);
        nvfp4_bwd_bf16_row_scales<<<(M + 7) / 8, 256, 0, stream>>>(G, M, N, stride_gm, shG, scG);
        dim3 grid(K_orig / 128, M / 128);
        if (hi_first) {
            nvfp4_bwd_dx_128x128x32_2cta<true><<<grid, 128, 0, stream>>>(
                G, shG, scG, W, block_scale_w, weight_scale, dX,
                M, N, K_orig, stride_gm, stride_wn, stride_dxm);
        } else {
            nvfp4_bwd_dx_128x128x32_2cta<false><<<grid, 128, 0, stream>>>(
                G, shG, scG, W, block_scale_w, weight_scale, dX,
                M, N, K_orig, stride_gm, stride_wn, stride_dxm);
        }
        return;
    }

    dim3 grid((K_orig + 127) / 128, (M + 63) / 64);
    if (hi_first) {
        nvfp4_bwd_dx_kernel<true><<<grid, 256, 0, stream>>>(
            G, W, block_scale_w, weight_scale, dX,
            M, N, K_orig, K_pad, stride_gm, stride_wn, stride_dxm);
    } else {
        nvfp4_bwd_dx_kernel<false><<<grid, 256, 0, stream>>>(
            G, W, block_scale_w, weight_scale, dX,
            M, N, K_orig, K_pad, stride_gm, stride_wn, stride_dxm);
    }
}

}  // namespace volta_native
