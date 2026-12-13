#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "volta_mma.cuh"
#include "volta_alu_unpack.cuh"

namespace volta_native {

namespace {

template <bool A_E4M3, bool B_E4M3>
__device__ __forceinline__ constexpr float fp8_unpack_scale() {
    if constexpr (A_E4M3 && B_E4M3) {
        return 65536.0f;
    } else if constexpr (A_E4M3 || B_E4M3) {
        return 256.0f;
    } else {
        return 1.0f;
    }
}

__device__ __forceinline__ int swizzle_c4(int row, int c4) {
    return c4 ^ ((row >> 1) & 3) ^ ((row & 8) >> 2);
}

// Execute 1 k_pair (two k=4 steps: .x then .y) across a 64x64 warp tile (4x4 of 16x16).
// Unpacks B (4x4=16 half2) once per k=4 step and A per wm in serpentine order to keep regs < 220.
template <bool A_E4M3, bool B_E4M3>
__device__ __forceinline__ void fp8_hmma_64x64_k8(
    float C_acc[4][4][8],
    const uint2 fa_raw[4],
    const uint2 fb_raw[4]
) {
    // k_sub = 0 (.x)
    {
        uint2 fb_u2[4];
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            fb_u2[wn] = fp8x4_to_fp16x4<B_E4M3>(fb_raw[wn].x);
        }
        #pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            uint2 a_u2 = fp8x4_to_fp16x4<A_E4M3>(fa_raw[wm].x);
            uint32_t a[2] = {a_u2.x, a_u2.y};
            if ((wm & 1) == 0) {
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    uint32_t b[2] = {fb_u2[wn].x, fb_u2[wn].y};
                    mma_m8n8k4_row_col_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
                }
            } else {
                #pragma unroll
                for (int wn = 3; wn >= 0; --wn) {
                    uint32_t b[2] = {fb_u2[wn].x, fb_u2[wn].y};
                    mma_m8n8k4_row_col_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
                }
            }
        }
    }
    // k_sub = 1 (.y)
    {
        uint2 fb_u2[4];
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            fb_u2[wn] = fp8x4_to_fp16x4<B_E4M3>(fb_raw[wn].y);
        }
        #pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            uint2 a_u2 = fp8x4_to_fp16x4<A_E4M3>(fa_raw[wm].y);
            uint32_t a[2] = {a_u2.x, a_u2.y};
            if ((wm & 1) == 0) {
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    uint32_t b[2] = {fb_u2[wn].x, fb_u2[wn].y};
                    mma_m8n8k4_row_col_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
                }
            } else {
                #pragma unroll
                for (int wn = 3; wn >= 0; --wn) {
                    uint32_t b[2] = {fb_u2[wn].x, fb_u2[wn].y};
                    mma_m8n8k4_row_col_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
                }
            }
        }
    }
}

// Generic serpentine k_pair HMMA for WM_TILES x WN_TILES warp tile
template <bool A_E4M3, bool B_E4M3, int WM_TILES, int WN_TILES>
__device__ __forceinline__ void fp8_hmma_tile_k8(
    float C_acc[WM_TILES][WN_TILES][8],
    const uint2 fa_raw[WM_TILES],
    const uint2 fb_raw[WN_TILES]
) {
    // k_sub = 0 (.x)
    {
        uint2 fb_u2[WN_TILES];
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
            fb_u2[wn] = fp8x4_to_fp16x4<B_E4M3>(fb_raw[wn].x);
        }
        #pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
            uint2 a_u2 = fp8x4_to_fp16x4<A_E4M3>(fa_raw[wm].x);
            uint32_t a[2] = {a_u2.x, a_u2.y};
            if ((wm & 1) == 0) {
                #pragma unroll
                for (int wn = 0; wn < WN_TILES; ++wn) {
                    uint32_t b[2] = {fb_u2[wn].x, fb_u2[wn].y};
                    mma_m8n8k4_row_col_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
                }
            } else {
                #pragma unroll
                for (int wn = WN_TILES - 1; wn >= 0; --wn) {
                    uint32_t b[2] = {fb_u2[wn].x, fb_u2[wn].y};
                    mma_m8n8k4_row_col_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
                }
            }
        }
    }
    // k_sub = 1 (.y)
    {
        uint2 fb_u2[WN_TILES];
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
            fb_u2[wn] = fp8x4_to_fp16x4<B_E4M3>(fb_raw[wn].y);
        }
        #pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
            uint2 a_u2 = fp8x4_to_fp16x4<A_E4M3>(fa_raw[wm].y);
            uint32_t a[2] = {a_u2.x, a_u2.y};
            if ((wm & 1) == 0) {
                #pragma unroll
                for (int wn = 0; wn < WN_TILES; ++wn) {
                    uint32_t b[2] = {fb_u2[wn].x, fb_u2[wn].y};
                    mma_m8n8k4_row_col_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
                }
            } else {
                #pragma unroll
                for (int wn = WN_TILES - 1; wn >= 0; --wn) {
                    uint32_t b[2] = {fb_u2[wn].x, fb_u2[wn].y};
                    mma_m8n8k4_row_col_f32(C_acc[wm][wn], a, b, C_acc[wm][wn]);
                }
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

template <int WM_TILES, int WN_TILES, bool ALREADY_SCALED>
__device__ __forceinline__ void fp8_epilogue_aligned(
    const float C_acc[WM_TILES][WN_TILES][8],
    const float* scale_a, const float* scale_b,
    int scale_mode, int64_t stride_sa_m, int64_t stride_sb_n,
    float unpack_scale,
    const void* bias_ptr, int bias_dtype,
    void* C, int out_dtype, int64_t stride_cm,
    int m_base, int n_base, int warp_m, int warp_n,
    int tile_r, int tile_c, int half_t, int lane
) {
    float tensor_scale = 1.0f;
    if constexpr (!ALREADY_SCALED) {
        if (scale_mode == 0) {
            tensor_scale = (*scale_a) * (*scale_b) * unpack_scale;
        }
    }

    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        int r0 = m_base + warp_m * (WM_TILES * 16) + wm * 16 + tile_r + half_t * 4 + (lane & 1);
        int r2 = r0 + 2;
        float sa0 = 1.0f, sa2 = 1.0f;
        if constexpr (!ALREADY_SCALED) {
            if (scale_mode == 0) {
                sa0 = tensor_scale;
                sa2 = tensor_scale;
            } else {
                sa0 = scale_a[r0 * stride_sa_m] * unpack_scale;
                sa2 = scale_a[r2 * stride_sa_m] * unpack_scale;
            }
        }
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
            int c0 = n_base + warp_n * (WN_TILES * 16) + wn * 16 + tile_c + (lane & 2);
            int c4 = c0 + 4;
            float v0 = C_acc[wm][wn][0], v1 = C_acc[wm][wn][1];
            float v2 = C_acc[wm][wn][2], v3 = C_acc[wm][wn][3];
            float v4 = C_acc[wm][wn][4], v5 = C_acc[wm][wn][5];
            float v6 = C_acc[wm][wn][6], v7 = C_acc[wm][wn][7];

            if constexpr (!ALREADY_SCALED) {
                if (scale_mode == 0) {
                    v0 *= sa0; v1 *= sa0; v4 *= sa0; v5 *= sa0;
                    v2 *= sa2; v3 *= sa2; v6 *= sa2; v7 *= sa2;
                } else {
                    float sb0 = scale_b[c0 * stride_sb_n];
                    float sb1 = scale_b[(c0 + 1) * stride_sb_n];
                    float sb4 = scale_b[c4 * stride_sb_n];
                    float sb5 = scale_b[(c4 + 1) * stride_sb_n];
                    v0 = (v0 * sa0) * sb0; v1 = (v1 * sa0) * sb1;
                    v4 = (v4 * sa0) * sb4; v5 = (v5 * sa0) * sb5;
                    v2 = (v2 * sa2) * sb0; v3 = (v3 * sa2) * sb1;
                    v6 = (v6 * sa2) * sb4; v7 = (v7 * sa2) * sb5;
                }
            }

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
// Fast 256x128x64 NT Kernel (8 warps = 4x2, 64x64 warp tile, 48 KB SMEM, 1 CTA/SM)
// ============================================================================
template <bool A_E4M3, bool B_E4M3>
__global__ void __launch_bounds__(256, 1) fp8_256x128x64_1cta_nt(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    int scale_mode,
    int64_t stride_sa_m,
    int64_t stride_sb_n,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    int out_dtype,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bn, int64_t stride_cm
) {
    constexpr int BM = 256, BN = 128, BK = 64;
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

    __shared__ alignas(16) uint8_t smem_A[2][A_ELEMS];
    __shared__ alignas(16) uint8_t smem_B[2][B_ELEMS];

    int load_r0 = tid >> 2;  // 0..63
    int load_c4 = tid & 3;   // 0..3

    // Rows +64/+128/+192 share identical swizzle_c4
    int st_a0 = load_r0 * 64 + swizzle_c4(load_r0, load_c4) * 16;
    int st_b0 = st_a0;

    int ar0 = warp_m * 64 + a_row_local;
    int bc0 = warp_n * 64 + b_col_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_b_swz = ((bc0 >> 1) & 3) ^ ((bc0 & 8) >> 2);
    int ld_a_base = ar0 * 64;
    int ld_b_base = bc0 * 64;

    const uint8_t* gA0 = A + static_cast<int64_t>(m_base + load_r0) * stride_am + load_c4 * 16;
    const uint8_t* gB0 = B + static_cast<int64_t>(n_base + load_r0) * stride_bn + load_c4 * 16;

    float C_acc[4][4][8];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_acc[wm][wn][r] = 0.0f;

    // Prologue: load stage 0 (direct raw FP8 bytes, zero ALU in GMEM->SMEM!)
    {
        uint4 a0 = *reinterpret_cast<const uint4*>(gA0);
        uint4 a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am);
        uint4 a2 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(128) * stride_am);
        uint4 a3 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(192) * stride_am);
        uint4 b0 = *reinterpret_cast<const uint4*>(gB0);
        uint4 b1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(64) * stride_bn);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0])         = a0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 4096])  = a1;
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 8192])  = a2;
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 12288]) = a3;
        *reinterpret_cast<uint4*>(&smem_B[0][st_b0])         = b0;
        *reinterpret_cast<uint4*>(&smem_B[0][st_b0 + 4096])  = b1;
    }
    __syncthreads();

    auto load_ab_kp = [&](int s, int kp, uint2 out_fa[4], uint2 out_fb[4]) {
        int c4 = kp >> 1;
        int sub = (kp & 1) * 8;
        int oa = ld_a_base + (ld_a_swz ^ c4) * 16 + sub;
        int ob = ld_b_base + (ld_b_swz ^ c4) * 16 + sub;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_fa[i] = *reinterpret_cast<const uint2*>(&smem_A[s][oa + i * 1024]);
            out_fb[i] = *reinterpret_cast<const uint2*>(&smem_B[s][ob + i * 1024]);
        }
    };

    uint2 fa_raw[2][4];
    uint2 fb_raw[2][4];
    load_ab_kp(0, 0, fa_raw[0], fb_raw[0]);

    int num_k = K >> 6;
    int stage = 0;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < num_k);

        uint4 pre_a0, pre_a1, pre_a2, pre_a3, pre_b0, pre_b1;
        if (has_next) {
            int64_t ko = static_cast<int64_t>(kt + 1) * BK;
            pre_a0 = *reinterpret_cast<const uint4*>(gA0 + ko);
            pre_a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am + ko);
            pre_a2 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(128) * stride_am + ko);
            pre_a3 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(192) * stride_am + ko);
            pre_b0 = *reinterpret_cast<const uint4*>(gB0 + ko);
            pre_b1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(64) * stride_bn + ko);
        }

        load_ab_kp(cur, 1, fa_raw[1], fb_raw[1]);
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[0], fb_raw[0]);

        load_ab_kp(cur, 2, fa_raw[0], fb_raw[0]);
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[1], fb_raw[1]);

        load_ab_kp(cur, 3, fa_raw[1], fb_raw[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0])        = pre_a0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 4096]) = pre_a1;
        }
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[0], fb_raw[0]);

        load_ab_kp(cur, 4, fa_raw[0], fb_raw[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 8192])  = pre_a2;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 12288]) = pre_a3;
        }
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[1], fb_raw[1]);

        load_ab_kp(cur, 5, fa_raw[1], fb_raw[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b0]) = pre_b0;
        }
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[0], fb_raw[0]);

        load_ab_kp(cur, 6, fa_raw[0], fb_raw[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b0 + 4096]) = pre_b1;
        }
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[1], fb_raw[1]);

        load_ab_kp(cur, 7, fa_raw[1], fb_raw[1]);
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[0], fb_raw[0]);

        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[1], fb_raw[1]);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kp(nxt, 0, fa_raw[0], fb_raw[0]);
        }
    }

    fp8_epilogue_aligned<4, 4, false>(
        C_acc, scale_a, scale_b, scale_mode, stride_sa_m, stride_sb_n,
        fp8_unpack_scale<A_E4M3, B_E4M3>(),
        bias_ptr, bias_dtype, C, out_dtype, stride_cm,
        m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

// ============================================================================
// Fast 128x128x64 NT Kernel (4 warps = 2x2, 64x64 warp tile, 32 KB SMEM, 2 CTAs/SM)
// ============================================================================
template <bool A_E4M3, bool B_E4M3>
__global__ void __launch_bounds__(128, 2) fp8_128x128x64_2cta_nt(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    int scale_mode,
    int64_t stride_sa_m,
    int64_t stride_sb_n,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    int out_dtype,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bn, int64_t stride_cm
) {
    constexpr int BM = 128, BN = 128, BK = 64;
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

    __shared__ alignas(16) uint8_t smem_A[2][A_ELEMS];
    __shared__ alignas(16) uint8_t smem_B[2][B_ELEMS];

    int load_r0 = tid >> 2;  // 0..31
    int load_c4 = tid & 3;   // 0..3

    // Rows +32/+64/+96 share identical swizzle_c4
    int st_0 = load_r0 * 64 + swizzle_c4(load_r0, load_c4) * 16;

    int ar0 = warp_m * 64 + a_row_local;
    int bc0 = warp_n * 64 + b_col_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_b_swz = ((bc0 >> 1) & 3) ^ ((bc0 & 8) >> 2);
    int ld_a_base = ar0 * 64;
    int ld_b_base = bc0 * 64;

    const uint8_t* gA0 = A + static_cast<int64_t>(m_base + load_r0) * stride_am + load_c4 * 16;
    const uint8_t* gB0 = B + static_cast<int64_t>(n_base + load_r0) * stride_bn + load_c4 * 16;

    float C_acc[4][4][8];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_acc[wm][wn][r] = 0.0f;

    {
        uint4 a0 = *reinterpret_cast<const uint4*>(gA0);
        uint4 a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(32) * stride_am);
        uint4 a2 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am);
        uint4 a3 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(96) * stride_am);
        uint4 b0 = *reinterpret_cast<const uint4*>(gB0);
        uint4 b1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(32) * stride_bn);
        uint4 b2 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(64) * stride_bn);
        uint4 b3 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(96) * stride_bn);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0])        = a0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 2048]) = a1;
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 4096]) = a2;
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 6144]) = a3;
        *reinterpret_cast<uint4*>(&smem_B[0][st_0])        = b0;
        *reinterpret_cast<uint4*>(&smem_B[0][st_0 + 2048]) = b1;
        *reinterpret_cast<uint4*>(&smem_B[0][st_0 + 4096]) = b2;
        *reinterpret_cast<uint4*>(&smem_B[0][st_0 + 6144]) = b3;
    }
    __syncthreads();

    auto load_ab_kp = [&](int s, int kp, uint2 out_fa[4], uint2 out_fb[4]) {
        int c4 = kp >> 1;
        int sub = (kp & 1) * 8;
        int oa = ld_a_base + (ld_a_swz ^ c4) * 16 + sub;
        int ob = ld_b_base + (ld_b_swz ^ c4) * 16 + sub;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_fa[i] = *reinterpret_cast<const uint2*>(&smem_A[s][oa + i * 1024]);
            out_fb[i] = *reinterpret_cast<const uint2*>(&smem_B[s][ob + i * 1024]);
        }
    };

    uint2 fa_raw[2][4];
    uint2 fb_raw[2][4];
    load_ab_kp(0, 0, fa_raw[0], fb_raw[0]);

    int num_k = K >> 6;
    int stage = 0;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < num_k);

        uint4 pre_0, pre_1, pre_2, pre_3;
        int64_t ko = static_cast<int64_t>(kt + 1) * BK;
        if (has_next) {
            pre_0 = *reinterpret_cast<const uint4*>(gA0 + ko);
            pre_1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(32) * stride_am + ko);
            pre_2 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am + ko);
            pre_3 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(96) * stride_am + ko);
        }

        load_ab_kp(cur, 1, fa_raw[1], fb_raw[1]);
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[0], fb_raw[0]);

        load_ab_kp(cur, 2, fa_raw[0], fb_raw[0]);
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[1], fb_raw[1]);

        load_ab_kp(cur, 3, fa_raw[1], fb_raw[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0])        = pre_0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 2048]) = pre_1;
            pre_0 = *reinterpret_cast<const uint4*>(gB0 + ko);
            pre_1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(32) * stride_bn + ko);
        }
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[0], fb_raw[0]);

        load_ab_kp(cur, 4, fa_raw[0], fb_raw[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 4096]) = pre_2;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 6144]) = pre_3;
            pre_2 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(64) * stride_bn + ko);
            pre_3 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(96) * stride_bn + ko);
        }
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[1], fb_raw[1]);

        load_ab_kp(cur, 5, fa_raw[1], fb_raw[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0])        = pre_0;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0 + 2048]) = pre_1;
        }
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[0], fb_raw[0]);

        load_ab_kp(cur, 6, fa_raw[0], fb_raw[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0 + 4096]) = pre_2;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0 + 6144]) = pre_3;
        }
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[1], fb_raw[1]);

        load_ab_kp(cur, 7, fa_raw[1], fb_raw[1]);
        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[0], fb_raw[0]);

        fp8_hmma_64x64_k8<A_E4M3, B_E4M3>(C_acc, fa_raw[1], fb_raw[1]);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kp(nxt, 0, fa_raw[0], fb_raw[0]);
        }
    }

    fp8_epilogue_aligned<4, 4, false>(
        C_acc, scale_a, scale_b, scale_mode, stride_sa_m, stride_sb_n,
        fp8_unpack_scale<A_E4M3, B_E4M3>(),
        bias_ptr, bias_dtype, C, out_dtype, stride_cm,
        m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

// ============================================================================
// Fast Block-Scaled 128x128x64 NT Kernel (8 warps = 4x2, 32x64 warp tile, 32 KB SMEM)
// Rescales C_local -> C_master every K=128 (2 BK=64 stages) on FP32 FMA pipe.
// ============================================================================
template <bool A_E4M3, bool B_E4M3>
__global__ void __launch_bounds__(256, 1) fp8_block128_128x128x64_1cta_nt(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    int scale_mode,  // 2 = 1x128 x 128x128, 3 = 1x128 x 1x128
    int64_t stride_sa_m, int64_t stride_sa_k,
    int64_t stride_sb_k, int64_t stride_sb_n,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    int out_dtype,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bn, int64_t stride_cm
) {
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int WM_TILES = 2, WN_TILES = 4;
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
    int warp_m = warp_id >> 1;  // 0..3
    int warp_n = warp_id & 1;   // 0..1

    int tile_id = (lane >> 2) & 3;
    int tile_r = (tile_id >> 1) * 8;
    int tile_c = (tile_id & 1) * 8;
    int half_t = (lane >> 4) & 1;
    int a_row_local = tile_r + half_t * 4 + (lane & 3);
    int b_col_local = tile_c + half_t * 4 + (lane & 3);

    __shared__ alignas(16) uint8_t smem_A[2][A_ELEMS];
    __shared__ alignas(16) uint8_t smem_B[2][B_ELEMS];

    // 256 threads load 128x64: tid>>2 = 0..63 (row), tid&3 = 0..3 (c4), 2 loads per thread (+0, +64)
    int load_r0 = tid >> 2;
    int load_c4 = tid & 3;
    int st_0 = load_r0 * 64 + swizzle_c4(load_r0, load_c4) * 16;

    int ar0 = warp_m * 32 + a_row_local;
    int bc0 = warp_n * 64 + b_col_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_b_swz = ((bc0 >> 1) & 3) ^ ((bc0 & 8) >> 2);
    int ld_a_base = ar0 * 64;
    int ld_b_base = bc0 * 64;

    const uint8_t* gA0 = A + static_cast<int64_t>(m_base + load_r0) * stride_am + load_c4 * 16;
    const uint8_t* gB0 = B + static_cast<int64_t>(n_base + load_r0) * stride_bn + load_c4 * 16;

    float C_master[WM_TILES][WN_TILES][8];
    float C_local[WM_TILES][WN_TILES][8];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                C_master[wm][wn][r] = 0.0f;
                C_local[wm][wn][r] = 0.0f;
            }

    {
        uint4 a0 = *reinterpret_cast<const uint4*>(gA0);
        uint4 a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am);
        uint4 b0 = *reinterpret_cast<const uint4*>(gB0);
        uint4 b1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(64) * stride_bn);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0])        = a0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 4096]) = a1;
        *reinterpret_cast<uint4*>(&smem_B[0][st_0])        = b0;
        *reinterpret_cast<uint4*>(&smem_B[0][st_0 + 4096]) = b1;
    }
    __syncthreads();

    auto load_ab_kp = [&](int s, int kp, uint2 out_fa[WM_TILES], uint2 out_fb[WN_TILES]) {
        int c4 = kp >> 1;
        int sub = (kp & 1) * 8;
        int oa = ld_a_base + (ld_a_swz ^ c4) * 16 + sub;
        int ob = ld_b_base + (ld_b_swz ^ c4) * 16 + sub;
        #pragma unroll
        for (int i = 0; i < WM_TILES; ++i) {
            out_fa[i] = *reinterpret_cast<const uint2*>(&smem_A[s][oa + i * 1024]);
        }
        #pragma unroll
        for (int i = 0; i < WN_TILES; ++i) {
            out_fb[i] = *reinterpret_cast<const uint2*>(&smem_B[s][ob + i * 1024]);
        }
    };

    uint2 fa_raw[2][WM_TILES];
    uint2 fb_raw[2][WN_TILES];
    load_ab_kp(0, 0, fa_raw[0], fb_raw[0]);

    int num_k = K >> 6;
    int stage = 0;
    constexpr float kUnpackScale = fp8_unpack_scale<A_E4M3, B_E4M3>();

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < num_k);

        uint4 pre_a0, pre_a1, pre_b0, pre_b1;
        if (has_next) {
            int64_t ko = static_cast<int64_t>(kt + 1) * BK;
            pre_a0 = *reinterpret_cast<const uint4*>(gA0 + ko);
            pre_a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am + ko);
            pre_b0 = *reinterpret_cast<const uint4*>(gB0 + ko);
            pre_b1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(64) * stride_bn + ko);
        }

        load_ab_kp(cur, 1, fa_raw[1], fb_raw[1]);
        fp8_hmma_tile_k8<A_E4M3, B_E4M3, WM_TILES, WN_TILES>(C_local, fa_raw[0], fb_raw[0]);

        load_ab_kp(cur, 2, fa_raw[0], fb_raw[0]);
        fp8_hmma_tile_k8<A_E4M3, B_E4M3, WM_TILES, WN_TILES>(C_local, fa_raw[1], fb_raw[1]);

        load_ab_kp(cur, 3, fa_raw[1], fb_raw[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0])        = pre_a0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 4096]) = pre_a1;
        }
        fp8_hmma_tile_k8<A_E4M3, B_E4M3, WM_TILES, WN_TILES>(C_local, fa_raw[0], fb_raw[0]);

        load_ab_kp(cur, 4, fa_raw[0], fb_raw[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0])        = pre_b0;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0 + 4096]) = pre_b1;
        }
        fp8_hmma_tile_k8<A_E4M3, B_E4M3, WM_TILES, WN_TILES>(C_local, fa_raw[1], fb_raw[1]);

        load_ab_kp(cur, 5, fa_raw[1], fb_raw[1]);
        fp8_hmma_tile_k8<A_E4M3, B_E4M3, WM_TILES, WN_TILES>(C_local, fa_raw[0], fb_raw[0]);

        load_ab_kp(cur, 6, fa_raw[0], fb_raw[0]);
        fp8_hmma_tile_k8<A_E4M3, B_E4M3, WM_TILES, WN_TILES>(C_local, fa_raw[1], fb_raw[1]);

        load_ab_kp(cur, 7, fa_raw[1], fb_raw[1]);
        fp8_hmma_tile_k8<A_E4M3, B_E4M3, WM_TILES, WN_TILES>(C_local, fa_raw[0], fb_raw[0]);

        fp8_hmma_tile_k8<A_E4M3, B_E4M3, WM_TILES, WN_TILES>(C_local, fa_raw[1], fb_raw[1]);

        if ((kt & 1) == 1 || !has_next) {
            int kb = kt >> 1;
            if (scale_mode == 2) {
                float sB = scale_b[kb * stride_sb_k + block_n * stride_sb_n] * kUnpackScale;
                #pragma unroll
                for (int wm = 0; wm < WM_TILES; ++wm) {
                    int r0 = m_base + warp_m * 32 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
                    float s0 = scale_a[r0 * stride_sa_m + kb * stride_sa_k] * sB;
                    float s2 = scale_a[(r0 + 2) * stride_sa_m + kb * stride_sa_k] * sB;
                    #pragma unroll
                    for (int wn = 0; wn < WN_TILES; ++wn) {
                        C_master[wm][wn][0] += C_local[wm][wn][0] * s0;
                        C_master[wm][wn][1] += C_local[wm][wn][1] * s0;
                        C_master[wm][wn][4] += C_local[wm][wn][4] * s0;
                        C_master[wm][wn][5] += C_local[wm][wn][5] * s0;
                        C_master[wm][wn][2] += C_local[wm][wn][2] * s2;
                        C_master[wm][wn][3] += C_local[wm][wn][3] * s2;
                        C_master[wm][wn][6] += C_local[wm][wn][6] * s2;
                        C_master[wm][wn][7] += C_local[wm][wn][7] * s2;
                    }
                }
            } else {
                #pragma unroll
                for (int wm = 0; wm < WM_TILES; ++wm) {
                    int r0 = m_base + warp_m * 32 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
                    float sa0 = scale_a[r0 * stride_sa_m + kb * stride_sa_k] * kUnpackScale;
                    float sa2 = scale_a[(r0 + 2) * stride_sa_m + kb * stride_sa_k] * kUnpackScale;
                    #pragma unroll
                    for (int wn = 0; wn < WN_TILES; ++wn) {
                        int c0 = n_base + warp_n * 64 + wn * 16 + tile_c + (lane & 2);
                        int c4 = c0 + 4;
                        float sb0 = scale_b[kb * stride_sb_k + c0 * stride_sb_n];
                        float sb1 = scale_b[kb * stride_sb_k + (c0 + 1) * stride_sb_n];
                        float sb4 = scale_b[kb * stride_sb_k + c4 * stride_sb_n];
                        float sb5 = scale_b[kb * stride_sb_k + (c4 + 1) * stride_sb_n];
                        C_master[wm][wn][0] += (C_local[wm][wn][0] * sa0) * sb0;
                        C_master[wm][wn][1] += (C_local[wm][wn][1] * sa0) * sb1;
                        C_master[wm][wn][4] += (C_local[wm][wn][4] * sa0) * sb4;
                        C_master[wm][wn][5] += (C_local[wm][wn][5] * sa0) * sb5;
                        C_master[wm][wn][2] += (C_local[wm][wn][2] * sa2) * sb0;
                        C_master[wm][wn][3] += (C_local[wm][wn][3] * sa2) * sb1;
                        C_master[wm][wn][6] += (C_local[wm][wn][6] * sa2) * sb4;
                        C_master[wm][wn][7] += (C_local[wm][wn][7] * sa2) * sb5;
                    }
                }
            }
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm)
                #pragma unroll
                for (int wn = 0; wn < WN_TILES; ++wn)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        C_local[wm][wn][r] = 0.0f;
        }

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kp(nxt, 0, fa_raw[0], fb_raw[0]);
        }
    }

        fp8_epilogue_aligned<WM_TILES, WN_TILES, true>(
        C_master, scale_a, scale_b, scale_mode, stride_sa_m, stride_sb_n,
        kUnpackScale, bias_ptr, bias_dtype, C, out_dtype, stride_cm,
        m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

// ============================================================================
// Iteration 2: GMEM->SMEM FP16-unpack BK=32 Kernels for E4M3FN
// Amortizes E4M3FN unpack across warps (0 unpack ops in inner K-loop).
// ============================================================================
template <bool IS_E4M3>
__device__ __forceinline__ void fp8_u4_to_fp16_u4x2(uint4 raw, uint4& out0, uint4& out1) {
    uint2 p0 = fp8x4_to_fp16x4<IS_E4M3>(raw.x);
    uint2 p1 = fp8x4_to_fp16x4<IS_E4M3>(raw.y);
    uint2 p2 = fp8x4_to_fp16x4<IS_E4M3>(raw.z);
    uint2 p3 = fp8x4_to_fp16x4<IS_E4M3>(raw.w);
    out0 = make_uint4(p0.x, p0.y, p1.x, p1.y);
    out1 = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

template <int WM_TILES, int WN_TILES>
__device__ __forceinline__ void hmma_tile_k4(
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

template <bool A_E4M3, bool B_E4M3>
__global__ void __launch_bounds__(256, 1) fp8_gmem_unpack_256x128x32_1cta_nt(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    int scale_mode,
    int64_t stride_sa_m,
    int64_t stride_sb_n,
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

    // 256 threads load 256x32 A (2 uint4s/thread) and 128x32 B (1 uint4/thread)
    int load_r0 = tid >> 1;  // 0..127
    int load_c2 = tid & 1;   // 0..1 (16 FP8 elements per uint4)
    int st_0 = load_r0 * 32 + swizzle_c4(load_r0, load_c2 * 2) * 8;
    int st_1 = load_r0 * 32 + swizzle_c4(load_r0, load_c2 * 2 + 1) * 8;

    int ar0 = warp_m * 64 + a_row_local;
    int bc0 = warp_n * 64 + b_col_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_b_swz = ((bc0 >> 1) & 3) ^ ((bc0 & 8) >> 2);
    int ld_a_base = ar0 * 32;
    int ld_b_base = bc0 * 32;

    const uint8_t* gA0 = A + static_cast<int64_t>(m_base + load_r0) * stride_am + load_c2 * 16;
    const uint8_t* gB0 = B + static_cast<int64_t>(n_base + load_r0) * stride_bn + load_c2 * 16;

    float C_acc[4][4][8];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_acc[wm][wn][r] = 0.0f;

    {
        uint4 a0 = *reinterpret_cast<const uint4*>(gA0);
        uint4 a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(128) * stride_am);
        uint4 b0 = *reinterpret_cast<const uint4*>(gB0);
        uint4 u0, u1;
        fp8_u4_to_fp16_u4x2<A_E4M3>(a0, u0, u1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_1]) = u1;
        fp8_u4_to_fp16_u4x2<A_E4M3>(a1, u0, u1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 4096]) = u0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_1 + 4096]) = u1;
        fp8_u4_to_fp16_u4x2<B_E4M3>(b0, u0, u1);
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

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < num_k);

        uint4 pre_a0, pre_a1, pre_b0;
        if (has_next) {
            int64_t ko = static_cast<int64_t>(kt + 1) * BK;
            pre_a0 = *reinterpret_cast<const uint4*>(gA0 + ko);
            pre_a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(128) * stride_am + ko);
            pre_b0 = *reinterpret_cast<const uint4*>(gB0 + ko);
        }

        load_ab_kk(cur, 1, fa[1], fb[1]);
        hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            fp8_u4_to_fp16_u4x2<A_E4M3>(pre_a0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_1]) = u1;
        }
        hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            uint4 u0, u1;
            fp8_u4_to_fp16_u4x2<A_E4M3>(pre_a1, u0, u1);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 4096]) = u0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_1 + 4096]) = u1;
        }
        hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            fp8_u4_to_fp16_u4x2<B_E4M3>(pre_b0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_1]) = u1;
        }
        hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 7, fa[1], fb[1]);
        hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kk(nxt, 0, fa[0], fb[0]);
        }
    }

    fp8_epilogue_aligned<4, 4, false>(
        C_acc, scale_a, scale_b, scale_mode, stride_sa_m, stride_sb_n,
        fp8_unpack_scale<A_E4M3, B_E4M3>(),
        bias_ptr, bias_dtype, C, out_dtype, stride_cm,
        m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

template <bool A_E4M3, bool B_E4M3>
__global__ void __launch_bounds__(128, 2) fp8_gmem_unpack_128x128x32_2cta_nt(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    int scale_mode,
    int64_t stride_sa_m,
    int64_t stride_sb_n,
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

    // 128 threads load 128x32 A (2 uint4s/thread) and 128x32 B (2 uint4s/thread)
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

    const uint8_t* gA0 = A + static_cast<int64_t>(m_base + load_r0) * stride_am + load_c2 * 16;
    const uint8_t* gB0 = B + static_cast<int64_t>(n_base + load_r0) * stride_bn + load_c2 * 16;

    float C_acc[4][4][8];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_acc[wm][wn][r] = 0.0f;

    {
        uint4 a0 = *reinterpret_cast<const uint4*>(gA0);
        uint4 a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am);
        uint4 b0 = *reinterpret_cast<const uint4*>(gB0);
        uint4 b1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(64) * stride_bn);
        uint4 u0, u1;
        fp8_u4_to_fp16_u4x2<A_E4M3>(a0, u0, u1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_1]) = u1;
        fp8_u4_to_fp16_u4x2<A_E4M3>(a1, u0, u1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 2048]) = u0;
        *reinterpret_cast<uint4*>(&smem_A[0][st_1 + 2048]) = u1;
        fp8_u4_to_fp16_u4x2<B_E4M3>(b0, u0, u1);
        *reinterpret_cast<uint4*>(&smem_B[0][st_0]) = u0;
        *reinterpret_cast<uint4*>(&smem_B[0][st_1]) = u1;
        fp8_u4_to_fp16_u4x2<B_E4M3>(b1, u0, u1);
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

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < num_k);

        uint4 pre_a0, pre_a1, pre_b0, pre_b1;
        if (has_next) {
            int64_t ko = static_cast<int64_t>(kt + 1) * BK;
            pre_a0 = *reinterpret_cast<const uint4*>(gA0 + ko);
            pre_a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am + ko);
            pre_b0 = *reinterpret_cast<const uint4*>(gB0 + ko);
            pre_b1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(64) * stride_bn + ko);
        }

        load_ab_kk(cur, 1, fa[1], fb[1]);
        hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            fp8_u4_to_fp16_u4x2<A_E4M3>(pre_a0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_1]) = u1;
        }
        hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            uint4 u0, u1;
            fp8_u4_to_fp16_u4x2<A_E4M3>(pre_a1, u0, u1);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 2048]) = u0;
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_1 + 2048]) = u1;
        }
        hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            uint4 u0, u1;
            fp8_u4_to_fp16_u4x2<B_E4M3>(pre_b0, u0, u1);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0]) = u0;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_1]) = u1;
        }
        hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        if (has_next) {
            uint4 u0, u1;
            fp8_u4_to_fp16_u4x2<B_E4M3>(pre_b1, u0, u1);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0 + 2048]) = u0;
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_1 + 2048]) = u1;
        }
        hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        load_ab_kk(cur, 7, fa[1], fb[1]);
        hmma_tile_k4<4, 4>(C_acc, fa[0], fb[0]);

        hmma_tile_k4<4, 4>(C_acc, fa[1], fb[1]);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kk(nxt, 0, fa[0], fb[0]);
        }
    }

    fp8_epilogue_aligned<4, 4, false>(
        C_acc, scale_a, scale_b, scale_mode, stride_sa_m, stride_sb_n,
        fp8_unpack_scale<A_E4M3, B_E4M3>(),
        bias_ptr, bias_dtype, C, out_dtype, stride_cm,
        m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

// ============================================================================
// General Spill-Free Kernel (64x128x64, all layouts, unaligned M/N/K, all modes)
// ============================================================================
template <bool A_E4M3, bool B_E4M3>
__global__ void __launch_bounds__(256, 1) fp8_gemm_general_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    int scale_mode,
    int64_t stride_sa_m, int64_t stride_sa_k,
    int64_t stride_sb_k, int64_t stride_sb_n,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    void* __restrict__ C,
    int out_dtype,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_ak,
    int64_t stride_bk, int64_t stride_bn,
    int64_t stride_cm, int64_t stride_cn
) {
    constexpr int BM = 64, BN = 128, BK = 64;
    constexpr int WARPS_M = 2, WARPS_N = 4;
    constexpr int WM_TILES = 2, WN_TILES = 2;  // 32x32 warp tile
    constexpr int SMEM_STRIDE = 72;  // 64 + 8 bytes (uint2 aligned, bank-conflict reduced)

    int block_m = blockIdx.y;
    int block_n = blockIdx.x;
    int m_base = block_m * BM;
    int n_base = block_n * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id / WARPS_N;
    int warp_n = warp_id % WARPS_N;

    int tile_id = (lane >> 2) & 3;
    int tile_r = (tile_id >> 1) * 8;
    int tile_c = (tile_id & 1) * 8;
    int half_t = (lane >> 4) & 1;
    int a_row_local = tile_r + half_t * 4 + (lane & 3);
    int b_col_local = tile_c + half_t * 4 + (lane & 3);

    __shared__ alignas(16) uint8_t smem_A[2][BM * SMEM_STRIDE];
    __shared__ alignas(16) uint8_t smem_B[2][BN * SMEM_STRIDE];

    float C_master[WM_TILES][WN_TILES][8];
    float C_local[WM_TILES][WN_TILES][8];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                C_master[wm][wn][r] = 0.0f;
                C_local[wm][wn][r] = 0.0f;
            }

    auto stage_general = [&](
        const uint8_t* g_ptr, int64_t s_row, int64_t s_k,
        int r_base, int k_base, int max_r, int max_k,
        uint8_t* s_tile, int rows_count
    ) {
        for (int idx = tid; idx < rows_count * BK; idx += 256) {
            int r = idx >> 6;
            int ks = idx & 63;
            int gr = r_base + r;
            int gk = k_base + ks;
            s_tile[r * SMEM_STRIDE + ks] = (gr < max_r && gk < max_k)
                ? g_ptr[static_cast<int64_t>(gr) * s_row + static_cast<int64_t>(gk) * s_k]
                : 0u;
        }
    };

    int num_k_tiles = (K + BK - 1) / BK;
    int stage = 0;
    stage_general(A, stride_am, stride_ak, m_base, 0, M, K, smem_A[0], BM);
    stage_general(B, stride_bn, stride_bk, n_base, 0, N, K, smem_B[0], BN);
    __syncthreads();

    constexpr float kUnpackScale = fp8_unpack_scale<A_E4M3, B_E4M3>();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        bool has_next = (kt + 1 < num_k_tiles);
        if (has_next) {
            int nk = (kt + 1) * BK;
            stage_general(A, stride_am, stride_ak, m_base, nk, M, K, smem_A[nxt], BM);
            stage_general(B, stride_bn, stride_bk, n_base, nk, N, K, smem_B[nxt], BN);
        }

        uint2 fa_raw[WM_TILES], fb_raw[WN_TILES];
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm) {
                fa_raw[wm] = *reinterpret_cast<const uint2*>(
                    &smem_A[cur][(warp_m * 32 + wm * 16 + a_row_local) * SMEM_STRIDE + kk]);
            }
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn) {
                fb_raw[wn] = *reinterpret_cast<const uint2*>(
                    &smem_B[cur][(warp_n * 32 + wn * 16 + b_col_local) * SMEM_STRIDE + kk]);
            }
            fp8_hmma_tile_k8<A_E4M3, B_E4M3, WM_TILES, WN_TILES>(C_local, fa_raw, fb_raw);
        }

        if (scale_mode >= 2) {
            if ((kt & 1) == 1 || !has_next) {
                int kb = kt >> 1;
                if (scale_mode == 2) {
                    float sB = scale_b[kb * stride_sb_k + block_n * stride_sb_n] * kUnpackScale;
                    #pragma unroll
                    for (int wm = 0; wm < WM_TILES; ++wm) {
                        int r0 = m_base + warp_m * 32 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
                        int r2 = r0 + 2;
                        float s0 = (r0 < M) ? (scale_a[r0 * stride_sa_m + kb * stride_sa_k] * sB) : 0.0f;
                        float s2 = (r2 < M) ? (scale_a[r2 * stride_sa_m + kb * stride_sa_k] * sB) : 0.0f;
                        #pragma unroll
                        for (int wn = 0; wn < WN_TILES; ++wn) {
                            C_master[wm][wn][0] += C_local[wm][wn][0] * s0;
                            C_master[wm][wn][1] += C_local[wm][wn][1] * s0;
                            C_master[wm][wn][4] += C_local[wm][wn][4] * s0;
                            C_master[wm][wn][5] += C_local[wm][wn][5] * s0;
                            C_master[wm][wn][2] += C_local[wm][wn][2] * s2;
                            C_master[wm][wn][3] += C_local[wm][wn][3] * s2;
                            C_master[wm][wn][6] += C_local[wm][wn][6] * s2;
                            C_master[wm][wn][7] += C_local[wm][wn][7] * s2;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int wm = 0; wm < WM_TILES; ++wm) {
                        int r0 = m_base + warp_m * 32 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
                        int r2 = r0 + 2;
                        float sa0 = (r0 < M) ? (scale_a[r0 * stride_sa_m + kb * stride_sa_k] * kUnpackScale) : 0.0f;
                        float sa2 = (r2 < M) ? (scale_a[r2 * stride_sa_m + kb * stride_sa_k] * kUnpackScale) : 0.0f;
                        #pragma unroll
                        for (int wn = 0; wn < WN_TILES; ++wn) {
                            int c0 = n_base + warp_n * 32 + wn * 16 + tile_c + (lane & 2);
                            int c4 = c0 + 4;
                            float sb0 = (c0 < N)     ? scale_b[kb * stride_sb_k + c0 * stride_sb_n] : 0.0f;
                            float sb1 = (c0 + 1 < N) ? scale_b[kb * stride_sb_k + (c0 + 1) * stride_sb_n] : 0.0f;
                            float sb4 = (c4 < N)     ? scale_b[kb * stride_sb_k + c4 * stride_sb_n] : 0.0f;
                            float sb5 = (c4 + 1 < N) ? scale_b[kb * stride_sb_k + (c4 + 1) * stride_sb_n] : 0.0f;
                            C_master[wm][wn][0] += (C_local[wm][wn][0] * sa0) * sb0;
                            C_master[wm][wn][1] += (C_local[wm][wn][1] * sa0) * sb1;
                            C_master[wm][wn][4] += (C_local[wm][wn][4] * sa0) * sb4;
                            C_master[wm][wn][5] += (C_local[wm][wn][5] * sa0) * sb5;
                            C_master[wm][wn][2] += (C_local[wm][wn][2] * sa2) * sb0;
                            C_master[wm][wn][3] += (C_local[wm][wn][3] * sa2) * sb1;
                            C_master[wm][wn][6] += (C_local[wm][wn][6] * sa2) * sb4;
                            C_master[wm][wn][7] += (C_local[wm][wn][7] * sa2) * sb5;
                        }
                    }
                }
                #pragma unroll
                for (int wm = 0; wm < WM_TILES; ++wm)
                    #pragma unroll
                    for (int wn = 0; wn < WN_TILES; ++wn)
                        #pragma unroll
                        for (int r = 0; r < 8; ++r)
                            C_local[wm][wn][r] = 0.0f;
            }
        }

        if (has_next) {
            __syncthreads();
            stage = nxt;
        }
    }

    float tensor_scale = (scale_mode == 0) ? ((*scale_a) * (*scale_b) * kUnpackScale) : 1.0f;

    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        int r0 = m_base + warp_m * 32 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
        int r2 = r0 + 2;
        float sa0 = 1.0f, sa2 = 1.0f;
        if (scale_mode == 0) {
            sa0 = tensor_scale; sa2 = tensor_scale;
        } else if (scale_mode == 1) {
            sa0 = (r0 < M) ? (scale_a[r0 * stride_sa_m] * kUnpackScale) : 0.0f;
            sa2 = (r2 < M) ? (scale_a[r2 * stride_sa_m] * kUnpackScale) : 0.0f;
        }
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
            int c0 = n_base + warp_n * 32 + wn * 16 + tile_c + (lane & 2);
            int c4 = c0 + 4;
            float v0, v1, v2, v3, v4, v5, v6, v7;
            if (scale_mode >= 2) {
                v0 = C_master[wm][wn][0]; v1 = C_master[wm][wn][1];
                v2 = C_master[wm][wn][2]; v3 = C_master[wm][wn][3];
                v4 = C_master[wm][wn][4]; v5 = C_master[wm][wn][5];
                v6 = C_master[wm][wn][6]; v7 = C_master[wm][wn][7];
            } else if (scale_mode == 0) {
                v0 = C_local[wm][wn][0] * sa0; v1 = C_local[wm][wn][1] * sa0;
                v4 = C_local[wm][wn][4] * sa0; v5 = C_local[wm][wn][5] * sa0;
                v2 = C_local[wm][wn][2] * sa2; v3 = C_local[wm][wn][3] * sa2;
                v6 = C_local[wm][wn][6] * sa2; v7 = C_local[wm][wn][7] * sa2;
            } else {
                float sb0 = (c0 < N)     ? scale_b[c0 * stride_sb_n] : 0.0f;
                float sb1 = (c0 + 1 < N) ? scale_b[(c0 + 1) * stride_sb_n] : 0.0f;
                float sb4 = (c4 < N)     ? scale_b[c4 * stride_sb_n] : 0.0f;
                float sb5 = (c4 + 1 < N) ? scale_b[(c4 + 1) * stride_sb_n] : 0.0f;
                v0 = (C_local[wm][wn][0] * sa0) * sb0; v1 = (C_local[wm][wn][1] * sa0) * sb1;
                v4 = (C_local[wm][wn][4] * sa0) * sb4; v5 = (C_local[wm][wn][5] * sa0) * sb5;
                v2 = (C_local[wm][wn][2] * sa2) * sb0; v3 = (C_local[wm][wn][3] * sa2) * sb1;
                v6 = (C_local[wm][wn][6] * sa2) * sb4; v7 = (C_local[wm][wn][7] * sa2) * sb5;
            }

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
                if (c0 < N)     store_elem(C, row_off + c0 * stride_cn, out_dtype, v0);
                if (c0 + 1 < N) store_elem(C, row_off + (c0 + 1) * stride_cn, out_dtype, v1);
                if (c4 < N)     store_elem(C, row_off + c4 * stride_cn, out_dtype, v4);
                if (c4 + 1 < N) store_elem(C, row_off + (c4 + 1) * stride_cn, out_dtype, v5);
            }
            if (r2 < M) {
                int64_t row_off = static_cast<int64_t>(r2) * stride_cm;
                if (c0 < N)     store_elem(C, row_off + c0 * stride_cn, out_dtype, v2);
                if (c0 + 1 < N) store_elem(C, row_off + (c0 + 1) * stride_cn, out_dtype, v3);
                if (c4 < N)     store_elem(C, row_off + c4 * stride_cn, out_dtype, v6);
                if (c4 + 1 < N) store_elem(C, row_off + (c4 + 1) * stride_cn, out_dtype, v7);
            }
        }
    }
}

template <bool A_E4M3, bool B_E4M3>
void dispatch_fp8_gemm_typed(
    const uint8_t* A, const uint8_t* B,
    const float* scale_a, const float* scale_b,
    int scale_mode,
    int64_t stride_sa_m, int64_t stride_sa_k,
    int64_t stride_sb_k, int64_t stride_sb_n,
    const void* bias_ptr, int bias_dtype,
    void* C, int out_dtype,
    int M, int N, int K,
    int64_t sam, int64_t sak,
    int64_t sbk, int64_t sbn,
    int64_t scm, int64_t scn,
    cudaStream_t stream
) {
    bool ptr_aligned = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0)
                    && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0)
                    && ((reinterpret_cast<uintptr_t>(C) & 7u) == 0);

    bool fast_nt = ptr_aligned
                && (sak == 1) && (sbk == 1)
                && (sam % 16 == 0) && (sbn % 16 == 0)
                && (scn == 1) && (scm % 4 == 0)
                && (M % 128 == 0) && (N % 128 == 0);

    if (fast_nt && (scale_mode == 0 || scale_mode == 1) && (K % 64 == 0)) {
        if constexpr (A_E4M3 || B_E4M3) {
            if ((M % 256 == 0) && ((M / 256) * (N / 128) >= 80)) {
                dim3 grid(N / 128, M / 256);
                fp8_gmem_unpack_256x128x32_1cta_nt<A_E4M3, B_E4M3><<<grid, 256, 0, stream>>>(
                    A, B, scale_a, scale_b, scale_mode, stride_sa_m, stride_sb_n,
                    bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sbn, scm);
            } else {
                dim3 grid(N / 128, M / 128);
                fp8_gmem_unpack_128x128x32_2cta_nt<A_E4M3, B_E4M3><<<grid, 128, 0, stream>>>(
                    A, B, scale_a, scale_b, scale_mode, stride_sa_m, stride_sb_n,
                    bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sbn, scm);
            }
        } else {
            if ((M % 256 == 0) && ((M / 256) * (N / 128) >= 80)) {
                dim3 grid(N / 128, M / 256);
                fp8_256x128x64_1cta_nt<A_E4M3, B_E4M3><<<grid, 256, 0, stream>>>(
                    A, B, scale_a, scale_b, scale_mode, stride_sa_m, stride_sb_n,
                    bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sbn, scm);
            } else {
                dim3 grid(N / 128, M / 128);
                fp8_128x128x64_2cta_nt<A_E4M3, B_E4M3><<<grid, 128, 0, stream>>>(
                    A, B, scale_a, scale_b, scale_mode, stride_sa_m, stride_sb_n,
                    bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sbn, scm);
            }
        }
        return;
    }

    if (fast_nt && (scale_mode == 2 || scale_mode == 3) && (K % 128 == 0)) {
        dim3 grid(N / 128, M / 128);
        fp8_block128_128x128x64_1cta_nt<A_E4M3, B_E4M3><<<grid, 256, 0, stream>>>(
            A, B, scale_a, scale_b, scale_mode,
            stride_sa_m, stride_sa_k, stride_sb_k, stride_sb_n,
            bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sbn, scm);
        return;
    }

    constexpr int BM = 64, BN = 128;
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    fp8_gemm_general_kernel<A_E4M3, B_E4M3><<<grid, 256, 0, stream>>>(
        A, B, scale_a, scale_b, scale_mode,
        stride_sa_m, stride_sa_k, stride_sb_k, stride_sb_n,
        bias_ptr, bias_dtype, C, out_dtype, M, N, K,
        sam, sak, sbk, sbn, scm, scn);
}

}  // namespace

void launch_fp8_gemm_raw(
    const uint8_t* A, const uint8_t* B,
    bool a_e4m3, bool b_e4m3,
    const float* scale_a, const float* scale_b,
    int scale_mode,
    int64_t stride_sa_m, int64_t stride_sa_k,
    int64_t stride_sb_k, int64_t stride_sb_n,
    const void* bias_ptr, int bias_dtype,
    void* C, int out_dtype,
    int M, int N, int K,
    int64_t sam, int64_t sak,
    int64_t sbk, int64_t sbn,
    int64_t scm, int64_t scn,
    cudaStream_t stream
) {
    if (a_e4m3 && b_e4m3) {
        dispatch_fp8_gemm_typed<true, true>(
            A, B, scale_a, scale_b, scale_mode, stride_sa_m, stride_sa_k, stride_sb_k, stride_sb_n,
            bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sak, sbk, sbn, scm, scn, stream);
    } else if (a_e4m3 && !b_e4m3) {
        dispatch_fp8_gemm_typed<true, false>(
            A, B, scale_a, scale_b, scale_mode, stride_sa_m, stride_sa_k, stride_sb_k, stride_sb_n,
            bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sak, sbk, sbn, scm, scn, stream);
    } else if (!a_e4m3 && b_e4m3) {
        dispatch_fp8_gemm_typed<false, true>(
            A, B, scale_a, scale_b, scale_mode, stride_sa_m, stride_sa_k, stride_sb_k, stride_sb_n,
            bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sak, sbk, sbn, scm, scn, stream);
    } else {
        dispatch_fp8_gemm_typed<false, false>(
            A, B, scale_a, scale_b, scale_mode, stride_sa_m, stride_sa_k, stride_sb_k, stride_sb_n,
            bias_ptr, bias_dtype, C, out_dtype, M, N, K, sam, sak, sbk, sbn, scm, scn, stream);
    }
}

}  // namespace volta_native
