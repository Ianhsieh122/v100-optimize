#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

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

template <int WM_TILES, int WN_TILES>
__device__ __forceinline__ void nvfp4_epilogue_aligned(
    const float C_acc[WM_TILES][WN_TILES][8],
    float global_scale,
    const void* bias_ptr, int bias_dtype,
    void* C, int out_dtype, int64_t stride_cm,
    int m_base, int n_base, int warp_m, int warp_n,
    int tile_r, int tile_c, int half_t, int lane
) {
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        int r0 = m_base + warp_m * (WM_TILES * 16) + wm * 16 + tile_r + half_t * 4 + (lane & 1);
        int r2 = r0 + 2;
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
            int c0 = n_base + warp_n * (WN_TILES * 16) + wn * 16 + tile_c + (lane & 2);
            int c4 = c0 + 4;
            float v0 = C_acc[wm][wn][0] * global_scale;
            float v1 = C_acc[wm][wn][1] * global_scale;
            float v2 = C_acc[wm][wn][2] * global_scale;
            float v3 = C_acc[wm][wn][3] * global_scale;
            float v4 = C_acc[wm][wn][4] * global_scale;
            float v5 = C_acc[wm][wn][5] * global_scale;
            float v6 = C_acc[wm][wn][6] * global_scale;
            float v7 = C_acc[wm][wn][7] * global_scale;

            if (bias_ptr != nullptr) {
                float b0 = load_bias_elem(bias_ptr, c0, bias_dtype);
                float b1 = load_bias_elem(bias_ptr, c0 + 1, bias_dtype);
                float b4 = load_bias_elem(bias_ptr, c4, bias_dtype);
                float b5 = load_bias_elem(bias_ptr, c4 + 1, bias_dtype);
                v0 += b0; v1 += b1; v4 += b4; v5 += b5;
                v2 += b0; v3 += b1; v6 += b4; v7 += b5;
            }

            int64_t row0_off = static_cast<int64_t>(r0) * stride_cm;
            int64_t row2_off = static_cast<int64_t>(r2) * stride_cm;
            store_pair_aligned(C, row0_off + c0, out_dtype, v0, v1);
            store_pair_aligned(C, row0_off + c4, out_dtype, v4, v5);
            store_pair_aligned(C, row2_off + c0, out_dtype, v2, v3);
            store_pair_aligned(C, row2_off + c4, out_dtype, v6, v7);
        }
    }
}

// ============================================================================
// Wide-M Fast Path A: 256x128x32 NT (8 warps = 4x2, 64x64 warp tile, 48 KB SMEM)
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
        float s_a0 = 0.0f, s_a1 = 0.0f, s_b0 = 0.0f;
        if (has_next) {
            s_a0 = e4m3_to_f32_x025(pre_sa0);
            s_a1 = e4m3_to_f32_x025(pre_sa1);
            s_b0 = e4m3_to_f32_x025(pre_sb0);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0]) = nvfp4_u1_to_scaled_fp16_u4<HI_FIRST>(pre_a0.x, s_a0);
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_1]) = nvfp4_u1_to_scaled_fp16_u4<HI_FIRST>(pre_a0.y, s_a0);
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 4096]) = nvfp4_u1_to_scaled_fp16_u4<HI_FIRST>(pre_a1.x, s_a1);
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_1 + 4096]) = nvfp4_u1_to_scaled_fp16_u4<HI_FIRST>(pre_a1.y, s_a1);
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0]) = nvfp4_u1_to_scaled_fp16_u4<HI_FIRST>(pre_b0.x, s_b0);
        }
        nvfp4_hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_1]) = nvfp4_u1_to_scaled_fp16_u4<HI_FIRST>(pre_b0.y, s_b0);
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
// Warp-Cooperative Decode Kernel for M <= 16 (Zero workspace, 100% coalesced B)
// 8 warps/CTA (256 threads), BN=8 (1 warp = 1 output column n), BK in {512, 1024}.
// ============================================================================
template <int MAX_M, int BK, bool HI_FIRST>
__global__ void __launch_bounds__(256) nvfp4_decode_warp_nt(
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
    int n = blockIdx.x * 8 + warp_id;

    __shared__ float smem_A[MAX_M][BK];

    int total_k_blocks = K >> 4;
    int n_col_blocks = (total_k_blocks + 3) >> 2;
    constexpr int BLOCKS_PER_TILE = BK >> 4;  // 32 or 64

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }

    int num_k_tiles = (K + BK - 1) / BK;
    bool n_valid = (n < N);
    const uint8_t* gB_row = n_valid ? (B + static_cast<int64_t>(n) * stride_bn) : nullptr;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int kb_tile_base = kt * BLOCKS_PER_TILE;

        // Cooperatively unpack A tile [M, BK] into smem_A
        int total_a_blocks = M * BLOCKS_PER_TILE;
        for (int idx = tid; idx < total_a_blocks; idx += 256) {
            int m = idx / BLOCKS_PER_TILE;
            int bk = idx - m * BLOCKS_PER_TILE;
            int kb = kb_tile_base + bk;
            if (kb < total_k_blocks) {
                uint2 a_raw = *reinterpret_cast<const uint2*>(
                    A + static_cast<int64_t>(m) * stride_am + static_cast<int64_t>(kb) * 8);
                uint32_t sa = block_scale_a[swizzle_32_4_4_offset(m, kb, n_col_blocks)];
                float s = e4m3_to_f32_x025(sa);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0 = (a_raw.x >> (j * 8)) & 0xFFu;
                    uint32_t n0 = HI_FIRST ? ((b0 >> 4) & 0xFu) : (b0 & 0xFu);
                    uint32_t n1 = HI_FIRST ? (b0 & 0xFu) : ((b0 >> 4) & 0xFu);
                    smem_A[m][bk * 16 + j * 2 + 0] = e2m1_nibble_to_f32_x4(n0) * s;
                    smem_A[m][bk * 16 + j * 2 + 1] = e2m1_nibble_to_f32_x4(n1) * s;

                    uint32_t b1 = (a_raw.y >> (j * 8)) & 0xFFu;
                    uint32_t n2 = HI_FIRST ? ((b1 >> 4) & 0xFu) : (b1 & 0xFu);
                    uint32_t n3 = HI_FIRST ? (b1 & 0xFu) : ((b1 >> 4) & 0xFu);
                    smem_A[m][bk * 16 + 8 + j * 2 + 0] = e2m1_nibble_to_f32_x4(n2) * s;
                    smem_A[m][bk * 16 + 8 + j * 2 + 1] = e2m1_nibble_to_f32_x4(n3) * s;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    smem_A[m][bk * 16 + j] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (n_valid) {
            if constexpr (BK == 1024) {
                // 32 lanes x 2 blocks (1 uint4 = 16 bytes = 32 FP4 elems per lane)
                int kb0 = kb_tile_base + lane * 2;
                if (kb0 + 1 < total_k_blocks) {
                    uint4 b_raw = *reinterpret_cast<const uint4*>(
                        gB_row + static_cast<int64_t>(kb0) * 8);
                    uint16_t sb_pair = *reinterpret_cast<const uint16_t*>(
                        &block_scale_b[swizzle_32_4_4_offset(n, kb0, n_col_blocks)]);
                    float sb0 = e4m3_to_f32_x025(sb_pair & 0xFFu);
                    float sb1 = e4m3_to_f32_x025(sb_pair >> 8);
                    float b0[16], b1[16];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t x0 = (b_raw.x >> (j * 8)) & 0xFFu;
                        uint32_t x1 = (b_raw.y >> (j * 8)) & 0xFFu;
                        uint32_t x2 = (b_raw.z >> (j * 8)) & 0xFFu;
                        uint32_t x3 = (b_raw.w >> (j * 8)) & 0xFFu;
                        b0[j * 2 + 0]     = e2m1_nibble_to_f32_x4(HI_FIRST ? ((x0 >> 4) & 0xFu) : (x0 & 0xFu)) * sb0;
                        b0[j * 2 + 1]     = e2m1_nibble_to_f32_x4(HI_FIRST ? (x0 & 0xFu) : ((x0 >> 4) & 0xFu)) * sb0;
                        b0[8 + j * 2 + 0] = e2m1_nibble_to_f32_x4(HI_FIRST ? ((x1 >> 4) & 0xFu) : (x1 & 0xFu)) * sb0;
                        b0[8 + j * 2 + 1] = e2m1_nibble_to_f32_x4(HI_FIRST ? (x1 & 0xFu) : ((x1 >> 4) & 0xFu)) * sb0;
                        b1[j * 2 + 0]     = e2m1_nibble_to_f32_x4(HI_FIRST ? ((x2 >> 4) & 0xFu) : (x2 & 0xFu)) * sb1;
                        b1[j * 2 + 1]     = e2m1_nibble_to_f32_x4(HI_FIRST ? (x2 & 0xFu) : ((x2 >> 4) & 0xFu)) * sb1;
                        b1[8 + j * 2 + 0] = e2m1_nibble_to_f32_x4(HI_FIRST ? ((x3 >> 4) & 0xFu) : (x3 & 0xFu)) * sb1;
                        b1[8 + j * 2 + 1] = e2m1_nibble_to_f32_x4(HI_FIRST ? (x3 & 0xFu) : ((x3 >> 4) & 0xFu)) * sb1;
                    }
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            #pragma unroll
                            for (int j = 0; j < 16; ++j) {
                                acc[m] += smem_A[m][lane * 32 + j] * b0[j];
                                acc[m] += smem_A[m][lane * 32 + 16 + j] * b1[j];
                            }
                        }
                    }
                } else if (kb0 < total_k_blocks) {
                    uint2 b_raw = *reinterpret_cast<const uint2*>(
                        gB_row + static_cast<int64_t>(kb0) * 8);
                    float sb0 = e4m3_to_f32_x025(block_scale_b[swizzle_32_4_4_offset(n, kb0, n_col_blocks)]);
                    float b0[16];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t x0 = (b_raw.x >> (j * 8)) & 0xFFu;
                        uint32_t x1 = (b_raw.y >> (j * 8)) & 0xFFu;
                        b0[j * 2 + 0]     = e2m1_nibble_to_f32_x4(HI_FIRST ? ((x0 >> 4) & 0xFu) : (x0 & 0xFu)) * sb0;
                        b0[j * 2 + 1]     = e2m1_nibble_to_f32_x4(HI_FIRST ? (x0 & 0xFu) : ((x0 >> 4) & 0xFu)) * sb0;
                        b0[8 + j * 2 + 0] = e2m1_nibble_to_f32_x4(HI_FIRST ? ((x1 >> 4) & 0xFu) : (x1 & 0xFu)) * sb0;
                        b0[8 + j * 2 + 1] = e2m1_nibble_to_f32_x4(HI_FIRST ? (x1 & 0xFu) : ((x1 >> 4) & 0xFu)) * sb0;
                    }
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            #pragma unroll
                            for (int j = 0; j < 16; ++j) {
                                acc[m] += smem_A[m][lane * 32 + j] * b0[j];
                            }
                        }
                    }
                }
            } else {
                // BK == 512: 32 lanes x 1 block (1 uint2 = 8 bytes = 16 FP4 elems per lane)
                int kb0 = kb_tile_base + lane;
                if (kb0 < total_k_blocks) {
                    uint2 b_raw = *reinterpret_cast<const uint2*>(
                        gB_row + static_cast<int64_t>(kb0) * 8);
                    float sb0 = e4m3_to_f32_x025(block_scale_b[swizzle_32_4_4_offset(n, kb0, n_col_blocks)]);
                    float b0[16];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t x0 = (b_raw.x >> (j * 8)) & 0xFFu;
                        uint32_t x1 = (b_raw.y >> (j * 8)) & 0xFFu;
                        b0[j * 2 + 0]     = e2m1_nibble_to_f32_x4(HI_FIRST ? ((x0 >> 4) & 0xFu) : (x0 & 0xFu)) * sb0;
                        b0[j * 2 + 1]     = e2m1_nibble_to_f32_x4(HI_FIRST ? (x0 & 0xFu) : ((x0 >> 4) & 0xFu)) * sb0;
                        b0[8 + j * 2 + 0] = e2m1_nibble_to_f32_x4(HI_FIRST ? ((x1 >> 4) & 0xFu) : (x1 & 0xFu)) * sb0;
                        b0[8 + j * 2 + 1] = e2m1_nibble_to_f32_x4(HI_FIRST ? (x1 & 0xFu) : ((x1 >> 4) & 0xFu)) * sb0;
                    }
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            #pragma unroll
                            for (int j = 0; j < 16; ++j) {
                                acc[m] += smem_A[m][lane * 16 + j] * b0[j];
                            }
                        }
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
        float bias_v = (bias_ptr != nullptr) ? load_bias_elem(bias_ptr, n, bias_dtype) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float val = acc[m];
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
                }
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

}  // namespace volta_native
