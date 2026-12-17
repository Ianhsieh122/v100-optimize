#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "volta_mma.cuh"
#include "volta_alu_unpack.cuh"

namespace volta_native {

namespace {

__device__ __forceinline__ int fast_max_exp_u32(uint32_t bf16x2) {
    uint32_t e0 = (bf16x2 >> 7) & 0xFFu;
    uint32_t e1 = (bf16x2 >> 23) & 0xFFu;
    e0 = (e0 < 255u) ? e0 : 0u;
    e1 = (e1 < 255u) ? e1 : 0u;
    return static_cast<int>(max(e0, e1));
}

__device__ __forceinline__ int max_exp_u32(uint32_t bf16x2) {
    return fast_max_exp_u32(bf16x2);
}

// 9-op branchless 2-element BF16 -> shifted FP16 (pure INT32 ALU, zero FP16-pipe ops)
__device__ __forceinline__ uint32_t bf16x2_fast_shift(uint32_t x2, uint32_t sh2) {
    uint32_t m = x2 | 0x80008000u;
    uint32_t d = m - sh2;
    uint32_t v = (d - 0x00800080u) & 0x80008000u;
    uint32_t mask = v - (v >> 12);
    uint32_t s = d << 3;
    uint32_t sign = x2 & v;
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(s), "r"(mask), "r"(sign));
    return out;
}

__device__ __forceinline__ uint4 convert_u4_fast(uint4 raw, uint32_t sh2) {
    uint4 out;
    out.x = bf16x2_fast_shift(raw.x, sh2);
    out.y = bf16x2_fast_shift(raw.y, sh2);
    out.z = bf16x2_fast_shift(raw.z, sh2);
    out.w = bf16x2_fast_shift(raw.w, sh2);
    return out;
}

__device__ __forceinline__ uint4 convert_u4_pair(uint4 raw, uint32_t sh0, uint32_t sh1, uint32_t sh2, uint32_t sh3) {
    uint4 out;
    out.x = bf16x2_fast_shift(raw.x, sh0);
    out.y = bf16x2_fast_shift(raw.y, sh1);
    out.z = bf16x2_fast_shift(raw.z, sh2);
    out.w = bf16x2_fast_shift(raw.w, sh3);
    return out;
}

__device__ __forceinline__ int swizzle_c4(int row, int c4) {
    return c4 ^ ((row >> 1) & 3) ^ ((row & 8) >> 2);
}

__device__ __forceinline__ int swizzle_b_c8(int k, int c8) {
    return c8 ^ ((k & 3) << 1);
}

// Pre-pass 1: 1 warp per row of [ROWS, K] (K-contiguous)
__global__ void compute_bf16_row_scales_k_contig(
    const uint16_t* __restrict__ X,
    int ROWS, int K, int64_t stride_row,
    uint32_t* __restrict__ out_shift2,
    float* __restrict__ out_scales
) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= ROWS) return;

    const uint4* row_ptr = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * stride_row);
    int n_vec = K >> 3;
    int emax = 0;
    for (int i = lane; i < n_vec; i += 32) {
        uint4 v = row_ptr[i];
        emax = max(emax, fast_max_exp_u32(v.x));
        emax = max(emax, fast_max_exp_u32(v.y));
        emax = max(emax, fast_max_exp_u32(v.z));
        emax = max(emax, fast_max_exp_u32(v.w));
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, off));
    }
    if (lane == 0) {
        int eff_emax = (emax <= 0) ? 285 : (emax < 30 ? 30 : emax);
        uint32_t sh = static_cast<uint32_t>((eff_emax - 30) << 7);
        out_shift2[row] = sh | (sh << 16);
        out_scales[row] = (emax <= 0) ? 0.0f : make_pow2_scale(eff_emax);
    }
}

// Pre-pass 2a: 2D split-K coalesced uint4 column-max exponent for [K, N] (N-contiguous)
__global__ void compute_bf16_col_emax_2d(
    const uint16_t* __restrict__ B,
    int K, int N, int64_t stride_k,
    uint32_t* __restrict__ col_emax
) {
    int tid = threadIdx.x;
    int tn = tid & 15;
    int tk = tid >> 4;
    int bn = blockIdx.x * 128 + tn * 8;
    if (bn >= N) return;

    int k_per_blk = (K + gridDim.y - 1) / gridDim.y;
    int k_start = blockIdx.y * k_per_blk;
    int k_end = min(K, k_start + k_per_blk);

    uint32_t e[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = k_start + tk; k < k_end; k += 16) {
        uint4 v = *reinterpret_cast<const uint4*>(B + static_cast<int64_t>(k) * stride_k + bn);
        uint32_t t0 = (v.x >> 7) & 0xFFu;  e[0] = max(e[0], t0 < 255u ? t0 : 0u);
        uint32_t t1 = (v.x >> 23) & 0xFFu; e[1] = max(e[1], t1 < 255u ? t1 : 0u);
        uint32_t t2 = (v.y >> 7) & 0xFFu;  e[2] = max(e[2], t2 < 255u ? t2 : 0u);
        uint32_t t3 = (v.y >> 23) & 0xFFu; e[3] = max(e[3], t3 < 255u ? t3 : 0u);
        uint32_t t4 = (v.z >> 7) & 0xFFu;  e[4] = max(e[4], t4 < 255u ? t4 : 0u);
        uint32_t t5 = (v.z >> 23) & 0xFFu; e[5] = max(e[5], t5 < 255u ? t5 : 0u);
        uint32_t t6 = (v.w >> 7) & 0xFFu;  e[6] = max(e[6], t6 < 255u ? t6 : 0u);
        uint32_t t7 = (v.w >> 23) & 0xFFu; e[7] = max(e[7], t7 < 255u ? t7 : 0u);
    }

    __shared__ uint32_t s_emax[16][128];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        s_emax[tk][tn * 8 + c] = e[c];
    }
    __syncthreads();

    if (tid < 128) {
        uint32_t m = 0;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            m = max(m, s_emax[r][tid]);
        }
        int col = blockIdx.x * 128 + tid;
        if (col < N && m > 0) {
            atomicMax(&col_emax[col], m);
        }
    }
}

// Pre-pass 2b: finalize column scales & packed pair shifts [N/2]
__global__ void finalize_bf16_col_scales(
    const uint32_t* __restrict__ col_emax,
    int N,
    uint32_t* __restrict__ out_shift2_pair,
    float* __restrict__ out_scales
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int col0 = i * 2;
    if (col0 >= N) return;

    int e0 = static_cast<int>(col_emax[col0]);
    int e1 = static_cast<int>(col_emax[col0 + 1]);
    int eff0 = (e0 <= 0) ? 285 : (e0 < 30 ? 30 : e0);
    int eff1 = (e1 <= 0) ? 285 : (e1 < 30 ? 30 : e1);
    uint32_t sh0 = static_cast<uint32_t>((eff0 - 30) << 7);
    uint32_t sh1 = static_cast<uint32_t>((eff1 - 30) << 7);
    out_shift2_pair[i] = sh0 | (sh1 << 16);
    out_scales[col0]     = (e0 <= 0) ? 0.0f : make_pow2_scale(eff0);
    out_scales[col0 + 1] = (e1 <= 0) ? 0.0f : make_pow2_scale(eff1);
}

// Helper: execute 64 HMMA.884 steps (1 k=4 step x 4x4 16x16 tiles) in serpentine order for .reuse
template <typename MmaFn>
__device__ __forceinline__ void hmma_64x64_k4(
    float C_acc[4][4][8],
    const uint2 fa[4],
    const uint2 fb[4],
    MmaFn mma_fn
) {
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        uint32_t a[2] = {fa[wm].x, fa[wm].y};
        if ((wm & 1) == 0) {
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                uint32_t b[2] = {fb[wn].x, fb[wn].y};
                mma_fn(C_acc[wm][wn], a, b, C_acc[wm][wn]);
            }
        } else {
            #pragma unroll
            for (int wn = 3; wn >= 0; --wn) {
                uint32_t b[2] = {fb[wn].x, fb[wn].y};
                mma_fn(C_acc[wm][wn], a, b, C_acc[wm][wn]);
            }
        }
    }
}

template <bool HAS_EPILOGUE_OP>
__device__ __forceinline__ void vbf16_fast_epilogue(
    const float C_acc[4][4][8],
    const float* __restrict__ scale_A,
    const float* __restrict__ scale_B,
    const uint16_t* __restrict__ bias,
    int64_t bsm, int64_t bsn,
    float alpha, float beta,
    uint16_t* __restrict__ C,
    int64_t stride_cm,
    int m_base, int n_base,
    int warp_m, int warp_n,
    int tile_r, int tile_c, int half_t, int lane
) {
    bool fast_1d_bias = HAS_EPILOGUE_OP && (bias != nullptr)
                     && (bsm == 0) && (bsn == 1)
                     && ((reinterpret_cast<uintptr_t>(bias) & 3u) == 0);
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        int r0 = m_base + warp_m * 64 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
        float sa0 = scale_A[r0];
        float sa2 = scale_A[r0 + 2];
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            int c0 = n_base + warp_n * 64 + wn * 16 + tile_c + (lane & 2);
            float sb0 = scale_B[c0], sb1 = scale_B[c0 + 1];
            float sb4 = scale_B[c0 + 4], sb5 = scale_B[c0 + 5];
            float v0 = (C_acc[wm][wn][0] * sa0) * sb0;
            float v1 = (C_acc[wm][wn][1] * sa0) * sb1;
            float v2 = (C_acc[wm][wn][2] * sa2) * sb0;
            float v3 = (C_acc[wm][wn][3] * sa2) * sb1;
            float v4 = (C_acc[wm][wn][4] * sa0) * sb4;
            float v5 = (C_acc[wm][wn][5] * sa0) * sb5;
            float v6 = (C_acc[wm][wn][6] * sa2) * sb4;
            float v7 = (C_acc[wm][wn][7] * sa2) * sb5;
            if constexpr (HAS_EPILOGUE_OP) {
                if (alpha != 1.0f) {
                    v0 *= alpha; v1 *= alpha; v2 *= alpha; v3 *= alpha;
                    v4 *= alpha; v5 *= alpha; v6 *= alpha; v7 *= alpha;
                }
                if (fast_1d_bias) {
                    uint32_t b01 = *reinterpret_cast<const uint32_t*>(bias + c0);
                    uint32_t b45 = *reinterpret_cast<const uint32_t*>(bias + c0 + 4);
                    float fb0 = __uint_as_float((b01 & 0xFFFFu) << 16) * beta;
                    float fb1 = __uint_as_float(b01 & 0xFFFF0000u) * beta;
                    float fb4 = __uint_as_float((b45 & 0xFFFFu) << 16) * beta;
                    float fb5 = __uint_as_float(b45 & 0xFFFF0000u) * beta;
                    v0 += fb0; v1 += fb1; v2 += fb0; v3 += fb1;
                    v4 += fb4; v5 += fb5; v6 += fb4; v7 += fb5;
                } else if (bias != nullptr) {
                    auto ld_bf = [](uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); };
                    int64_t bm0 = static_cast<int64_t>(r0) * bsm;
                    int64_t bm2 = static_cast<int64_t>(r0 + 2) * bsm;
                    v0 += beta * ld_bf(bias[bm0 + static_cast<int64_t>(c0) * bsn]);
                    v1 += beta * ld_bf(bias[bm0 + static_cast<int64_t>(c0 + 1) * bsn]);
                    v4 += beta * ld_bf(bias[bm0 + static_cast<int64_t>(c0 + 4) * bsn]);
                    v5 += beta * ld_bf(bias[bm0 + static_cast<int64_t>(c0 + 5) * bsn]);
                    v2 += beta * ld_bf(bias[bm2 + static_cast<int64_t>(c0) * bsn]);
                    v3 += beta * ld_bf(bias[bm2 + static_cast<int64_t>(c0 + 1) * bsn]);
                    v6 += beta * ld_bf(bias[bm2 + static_cast<int64_t>(c0 + 4) * bsn]);
                    v7 += beta * ld_bf(bias[bm2 + static_cast<int64_t>(c0 + 5) * bsn]);
                }
            }
            *reinterpret_cast<uint32_t*>(C + static_cast<int64_t>(r0) * stride_cm + c0)         = f32x2_to_bf16x2_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(C + static_cast<int64_t>(r0) * stride_cm + c0 + 4)     = f32x2_to_bf16x2_rn(v4, v5);
            *reinterpret_cast<uint32_t*>(C + static_cast<int64_t>(r0 + 2) * stride_cm + c0)     = f32x2_to_bf16x2_rn(v2, v3);
            *reinterpret_cast<uint32_t*>(C + static_cast<int64_t>(r0 + 2) * stride_cm + c0 + 4) = f32x2_to_bf16x2_rn(v6, v7);
        }
    }
}

// Fast 256x128x32 NT kernel (8 warps = 4x2, 64x64 warp tile, 48 KB SMEM, 1 CTA/SM)
template <bool HAS_EPILOGUE_OP>
__global__ void __launch_bounds__(256, 1) vbf16_256x128x32_1cta_nt(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    const uint32_t* __restrict__ shift2_A,
    const uint32_t* __restrict__ shift2_B,
    const float* __restrict__ scale_A,
    const float* __restrict__ scale_B,
    const uint16_t* __restrict__ bias,
    int64_t bsm, int64_t bsn,
    float alpha, float beta,
    uint16_t* __restrict__ C,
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

    int load_r0 = tid >> 2;  // 0..63
    int load_c4 = tid & 3;   // 0..3

    // Cache fixed per-thread shift2 values in registers (0 SMEM loads in loop)
    uint32_t shA0 = shift2_A[m_base + load_r0];
    uint32_t shA1 = shift2_A[m_base + load_r0 + 64];
    uint32_t shA2 = shift2_A[m_base + load_r0 + 128];
    uint32_t shA3 = shift2_A[m_base + load_r0 + 192];
    uint32_t shB0 = shift2_B[n_base + load_r0];
    uint32_t shB1 = shift2_B[n_base + load_r0 + 64];

    // Precompute SMEM store base offsets (rows +64/+128/+192 share identical swizzle_c4!)
    int st_a0 = load_r0 * 32 + swizzle_c4(load_r0, load_c4) * 8;
    int st_b0 = st_a0;

    // Precompute SMEM load base offsets (rows +16/+32/+48 share identical swizzle_c4!)
    int ar0 = warp_m * 64 + a_row_local;
    int bc0 = warp_n * 64 + b_col_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_b_swz = ((bc0 >> 1) & 3) ^ ((bc0 & 8) >> 2);
    int ld_a_base = ar0 * 32;
    int ld_b_base = bc0 * 32;

    const uint16_t* gA0 = A + static_cast<int64_t>(m_base + load_r0) * stride_am + load_c4 * 8;
    const uint16_t* gB0 = B + static_cast<int64_t>(n_base + load_r0) * stride_bn + load_c4 * 8;

    float C_acc[4][4][8];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_acc[wm][wn][r] = 0.0f;

    // Prologue: load stage 0
    {
        uint4 a0 = *reinterpret_cast<const uint4*>(gA0);
        uint4 a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am);
        uint4 a2 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(128) * stride_am);
        uint4 a3 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(192) * stride_am);
        uint4 b0 = *reinterpret_cast<const uint4*>(gB0);
        uint4 b1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(64) * stride_bn);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0])        = convert_u4_fast(a0, shA0);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 2048]) = convert_u4_fast(a1, shA1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 4096]) = convert_u4_fast(a2, shA2);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 6144]) = convert_u4_fast(a3, shA3);
        *reinterpret_cast<uint4*>(&smem_B[0][st_b0])        = convert_u4_fast(b0, shB0);
        *reinterpret_cast<uint4*>(&smem_B[0][st_b0 + 2048]) = convert_u4_fast(b1, shB1);
    }
    __syncthreads();

    auto mma_fn = [](float* d, const uint32_t* a, const uint32_t* b, const float* c) {
        mma_m8n8k4_row_col_f32(d, a, b, c);
    };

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

        load_ab_kk(cur, 1, fa[1], fb[1]);
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0])        = convert_u4_fast(pre_a0, shA0);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 2048]) = convert_u4_fast(pre_a1, shA1);
        }
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 4096]) = convert_u4_fast(pre_a2, shA2);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 6144]) = convert_u4_fast(pre_a3, shA3);
        }
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b0])        = convert_u4_fast(pre_b0, shB0);
        }
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b0 + 2048]) = convert_u4_fast(pre_b1, shB1);
        }
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 7, fa[1], fb[1]);
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kk(nxt, 0, fa[0], fb[0]);
        }
    }

    // Epilogue: rescale & store 64x64 warp tile to C
    vbf16_fast_epilogue<HAS_EPILOGUE_OP>(
        C_acc, scale_A, scale_B, bias, bsm, bsn, alpha, beta,
        C, stride_cm, m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

// Fast 256x128x32 NN kernel (8 warps = 4x2, 64x64 warp tile, 48 KB SMEM, 1 CTA/SM, native row.row)
template <bool HAS_EPILOGUE_OP>
__global__ void __launch_bounds__(256, 1) vbf16_256x128x32_1cta_nn(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    const uint32_t* __restrict__ shift2_A,
    const uint32_t* __restrict__ shift2_B_pair,
    const float* __restrict__ scale_A,
    const float* __restrict__ scale_B,
    const uint16_t* __restrict__ bias,
    int64_t bsm, int64_t bsn,
    float alpha, float beta,
    uint16_t* __restrict__ C,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bk, int64_t stride_cm
) {
    constexpr int BM = 256, BN = 128, BK = 32;
    constexpr int A_ELEMS = BM * BK;
    constexpr int B_ELEMS = BK * BN;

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
    int b_col_local_base = tile_c + half_t * 4;

    __shared__ uint16_t smem_A[2][A_ELEMS];
    __shared__ uint16_t smem_B[2][B_ELEMS];

    int load_ar0 = tid >> 2;  // 0..63
    int load_ac4 = tid & 3;   // 0..3
    int load_bk0 = tid >> 4;  // 0..15
    int load_bc8 = tid & 15;  // 0..15 (8 cols per thread)
    int load_bn  = load_bc8 * 8;

    uint32_t shA0 = shift2_A[m_base + load_ar0];
    uint32_t shA1 = shift2_A[m_base + load_ar0 + 64];
    uint32_t shA2 = shift2_A[m_base + load_ar0 + 128];
    uint32_t shA3 = shift2_A[m_base + load_ar0 + 192];

    int bp_idx = (n_base + load_bn) >> 1;
    uint32_t shBp0 = shift2_B_pair[bp_idx + 0];
    uint32_t shBp1 = shift2_B_pair[bp_idx + 1];
    uint32_t shBp2 = shift2_B_pair[bp_idx + 2];
    uint32_t shBp3 = shift2_B_pair[bp_idx + 3];

    int st_a0 = load_ar0 * 32 + swizzle_c4(load_ar0, load_ac4) * 8;
    int st_b0 = load_bk0 * BN + swizzle_b_c8(load_bk0, load_bc8) * 8;
    int st_b1 = (load_bk0 + 16) * BN + swizzle_b_c8(load_bk0 + 16, load_bc8) * 8;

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

    const uint16_t* gA0 = A + static_cast<int64_t>(m_base + load_ar0) * stride_am + load_ac4 * 8;
    const uint16_t* gB0 = B + static_cast<int64_t>(load_bk0) * stride_bk + n_base + load_bn;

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
        uint4 a2 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(128) * stride_am);
        uint4 a3 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(192) * stride_am);
        uint4 b0 = *reinterpret_cast<const uint4*>(gB0);
        uint4 b1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(16) * stride_bk);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0])        = convert_u4_fast(a0, shA0);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 2048]) = convert_u4_fast(a1, shA1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 4096]) = convert_u4_fast(a2, shA2);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 6144]) = convert_u4_fast(a3, shA3);
        *reinterpret_cast<uint4*>(&smem_B[0][st_b0]) = convert_u4_pair(b0, shBp0, shBp1, shBp2, shBp3);
        *reinterpret_cast<uint4*>(&smem_B[0][st_b1]) = convert_u4_pair(b1, shBp0, shBp1, shBp2, shBp3);
    }
    __syncthreads();

    auto mma_fn = [](float* d, const uint32_t* a, const uint32_t* b, const float* c) {
        mma_m8n8k4_row_row_f32(d, a, b, c);
    };

    auto load_ab_kk = [&](int s, int kk, uint2 out_fa[4], uint2 out_fb[4]) {
        int c4 = kk >> 1;
        int sub = (kk & 1) * 4;
        int oa = ld_a_base + (ld_a_swz ^ c4) * 8 + sub;
        int bk = kk * 4 + k_lane;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_fa[i] = *reinterpret_cast<const uint2*>(&smem_A[s][oa + i * 512]);
            out_fb[i] = *reinterpret_cast<const uint2*>(&smem_B[s][bk * BN + ld_b_col[i]]);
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

        uint4 pre_a0, pre_a1, pre_a2, pre_a3, pre_b0, pre_b1;
        if (has_next) {
            int64_t ko = static_cast<int64_t>(kt + 1) * BK;
            pre_a0 = *reinterpret_cast<const uint4*>(gA0 + ko);
            pre_a1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am + ko);
            pre_a2 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(128) * stride_am + ko);
            pre_a3 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(192) * stride_am + ko);
            pre_b0 = *reinterpret_cast<const uint4*>(gB0 + ko * stride_bk);
            pre_b1 = *reinterpret_cast<const uint4*>(gB0 + (ko + 16) * stride_bk);
        }

        load_ab_kk(cur, 1, fa[1], fb[1]);
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0])        = convert_u4_fast(pre_a0, shA0);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 2048]) = convert_u4_fast(pre_a1, shA1);
        }
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 4096]) = convert_u4_fast(pre_a2, shA2);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 6144]) = convert_u4_fast(pre_a3, shA3);
        }
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b0]) = convert_u4_pair(pre_b0, shBp0, shBp1, shBp2, shBp3);
        }
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b1]) = convert_u4_pair(pre_b1, shBp0, shBp1, shBp2, shBp3);
        }
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 7, fa[1], fb[1]);
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kk(nxt, 0, fa[0], fb[0]);
        }
    }

    vbf16_fast_epilogue<HAS_EPILOGUE_OP>(
        C_acc, scale_A, scale_B, bias, bsm, bsn, alpha, beta,
        C, stride_cm, m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

// Fast 128x128x32 NT kernel (4 warps = 2x2, 64x64 warp tile, 32 KB SMEM, 2 CTAs/SM)
template <bool HAS_EPILOGUE_OP>
__global__ void __launch_bounds__(128, 2) vbf16_128x128x32_2cta_nt(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    const uint32_t* __restrict__ shift2_A,
    const uint32_t* __restrict__ shift2_B,
    const float* __restrict__ scale_A,
    const float* __restrict__ scale_B,
    const uint16_t* __restrict__ bias,
    int64_t bsm, int64_t bsn,
    float alpha, float beta,
    uint16_t* __restrict__ C,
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

    int load_r0 = tid >> 2;  // 0..31
    int load_c4 = tid & 3;   // 0..3

    uint32_t shA0 = shift2_A[m_base + load_r0];
    uint32_t shA1 = shift2_A[m_base + load_r0 + 32];
    uint32_t shA2 = shift2_A[m_base + load_r0 + 64];
    uint32_t shA3 = shift2_A[m_base + load_r0 + 96];
    uint32_t shB0 = shift2_B[n_base + load_r0];
    uint32_t shB1 = shift2_B[n_base + load_r0 + 32];
    uint32_t shB2 = shift2_B[n_base + load_r0 + 64];
    uint32_t shB3 = shift2_B[n_base + load_r0 + 96];

    int st_0 = load_r0 * 32 + swizzle_c4(load_r0, load_c4) * 8;

    int ar0 = warp_m * 64 + a_row_local;
    int bc0 = warp_n * 64 + b_col_local;
    int ld_a_swz = ((ar0 >> 1) & 3) ^ ((ar0 & 8) >> 2);
    int ld_b_swz = ((bc0 >> 1) & 3) ^ ((bc0 & 8) >> 2);
    int ld_a_base = ar0 * 32;
    int ld_b_base = bc0 * 32;

    const uint16_t* gA0 = A + static_cast<int64_t>(m_base + load_r0) * stride_am + load_c4 * 8;
    const uint16_t* gB0 = B + static_cast<int64_t>(n_base + load_r0) * stride_bn + load_c4 * 8;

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
        *reinterpret_cast<uint4*>(&smem_A[0][st_0])        = convert_u4_fast(a0, shA0);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 1024]) = convert_u4_fast(a1, shA1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 2048]) = convert_u4_fast(a2, shA2);
        *reinterpret_cast<uint4*>(&smem_A[0][st_0 + 3072]) = convert_u4_fast(a3, shA3);
        *reinterpret_cast<uint4*>(&smem_B[0][st_0])        = convert_u4_fast(b0, shB0);
        *reinterpret_cast<uint4*>(&smem_B[0][st_0 + 1024]) = convert_u4_fast(b1, shB1);
        *reinterpret_cast<uint4*>(&smem_B[0][st_0 + 2048]) = convert_u4_fast(b2, shB2);
        *reinterpret_cast<uint4*>(&smem_B[0][st_0 + 3072]) = convert_u4_fast(b3, shB3);
    }
    __syncthreads();

    auto mma_fn = [](float* d, const uint32_t* a, const uint32_t* b, const float* c) {
        mma_m8n8k4_row_col_f32(d, a, b, c);
    };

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

        uint4 pre_0, pre_1, pre_2, pre_3;
        int64_t ko = static_cast<int64_t>(kt + 1) * BK;
        if (has_next) {
            pre_0 = *reinterpret_cast<const uint4*>(gA0 + ko);
            pre_1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(32) * stride_am + ko);
            pre_2 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am + ko);
            pre_3 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(96) * stride_am + ko);
        }

        load_ab_kk(cur, 1, fa[1], fb[1]);
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0])        = convert_u4_fast(pre_0, shA0);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 1024]) = convert_u4_fast(pre_1, shA1);
            pre_0 = *reinterpret_cast<const uint4*>(gB0 + ko);
            pre_1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(32) * stride_bn + ko);
        }
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 2048]) = convert_u4_fast(pre_2, shA2);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_0 + 3072]) = convert_u4_fast(pre_3, shA3);
            pre_2 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(64) * stride_bn + ko);
            pre_3 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(96) * stride_bn + ko);
        }
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0])        = convert_u4_fast(pre_0, shB0);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0 + 1024]) = convert_u4_fast(pre_1, shB1);
        }
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0 + 2048]) = convert_u4_fast(pre_2, shB2);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_0 + 3072]) = convert_u4_fast(pre_3, shB3);
        }
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 7, fa[1], fb[1]);
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kk(nxt, 0, fa[0], fb[0]);
        }
    }

    vbf16_fast_epilogue<HAS_EPILOGUE_OP>(
        C_acc, scale_A, scale_B, bias, bsm, bsn, alpha, beta,
        C, stride_cm, m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

// Fast 128x128x32 NN kernel (4 warps = 2x2, 64x64 warp tile, 32 KB SMEM, 2 CTAs/SM, native row.row)
template <bool HAS_EPILOGUE_OP>
__global__ void __launch_bounds__(128, 2) vbf16_128x128x32_2cta_nn(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    const uint32_t* __restrict__ shift2_A,
    const uint32_t* __restrict__ shift2_B_pair,
    const float* __restrict__ scale_A,
    const float* __restrict__ scale_B,
    const uint16_t* __restrict__ bias,
    int64_t bsm, int64_t bsn,
    float alpha, float beta,
    uint16_t* __restrict__ C,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bk, int64_t stride_cm
) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int A_ELEMS = BM * BK;
    constexpr int B_ELEMS = BK * BN;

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
    int b_col_local_base = tile_c + half_t * 4;

    __shared__ uint16_t smem_A[2][A_ELEMS];
    __shared__ uint16_t smem_B[2][B_ELEMS];

    int load_ar0 = tid >> 2;  // 0..31
    int load_ac4 = tid & 3;   // 0..3
    int load_bk0 = tid >> 4;  // 0..7
    int load_bc8 = tid & 15;  // 0..15 (8 cols per thread)
    int load_bn  = load_bc8 * 8;

    uint32_t shA0 = shift2_A[m_base + load_ar0];
    uint32_t shA1 = shift2_A[m_base + load_ar0 + 32];
    uint32_t shA2 = shift2_A[m_base + load_ar0 + 64];
    uint32_t shA3 = shift2_A[m_base + load_ar0 + 96];

    int bp_idx = (n_base + load_bn) >> 1;
    uint32_t shBp0 = shift2_B_pair[bp_idx + 0];
    uint32_t shBp1 = shift2_B_pair[bp_idx + 1];
    uint32_t shBp2 = shift2_B_pair[bp_idx + 2];
    uint32_t shBp3 = shift2_B_pair[bp_idx + 3];

    int st_a0 = load_ar0 * 32 + swizzle_c4(load_ar0, load_ac4) * 8;
    int st_b0 = load_bk0 * BN + swizzle_b_c8(load_bk0, load_bc8) * 8;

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

    const uint16_t* gA0 = A + static_cast<int64_t>(m_base + load_ar0) * stride_am + load_ac4 * 8;
    const uint16_t* gB0 = B + static_cast<int64_t>(load_bk0) * stride_bk + n_base + load_bn;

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
        uint4 b1 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(8) * stride_bk);
        uint4 b2 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(16) * stride_bk);
        uint4 b3 = *reinterpret_cast<const uint4*>(gB0 + static_cast<int64_t>(24) * stride_bk);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0])        = convert_u4_fast(a0, shA0);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 1024]) = convert_u4_fast(a1, shA1);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 2048]) = convert_u4_fast(a2, shA2);
        *reinterpret_cast<uint4*>(&smem_A[0][st_a0 + 3072]) = convert_u4_fast(a3, shA3);
        *reinterpret_cast<uint4*>(&smem_B[0][st_b0])        = convert_u4_pair(b0, shBp0, shBp1, shBp2, shBp3);
        *reinterpret_cast<uint4*>(&smem_B[0][st_b0 + 1024]) = convert_u4_pair(b1, shBp0, shBp1, shBp2, shBp3);
        *reinterpret_cast<uint4*>(&smem_B[0][st_b0 + 2048]) = convert_u4_pair(b2, shBp0, shBp1, shBp2, shBp3);
        *reinterpret_cast<uint4*>(&smem_B[0][st_b0 + 3072]) = convert_u4_pair(b3, shBp0, shBp1, shBp2, shBp3);
    }
    __syncthreads();

    auto mma_fn = [](float* d, const uint32_t* a, const uint32_t* b, const float* c) {
        mma_m8n8k4_row_row_f32(d, a, b, c);
    };

    auto load_ab_kk = [&](int s, int kk, uint2 out_fa[4], uint2 out_fb[4]) {
        int c4 = kk >> 1;
        int sub = (kk & 1) * 4;
        int oa = ld_a_base + (ld_a_swz ^ c4) * 8 + sub;
        int bk = kk * 4 + k_lane;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_fa[i] = *reinterpret_cast<const uint2*>(&smem_A[s][oa + i * 512]);
            out_fb[i] = *reinterpret_cast<const uint2*>(&smem_B[s][bk * BN + ld_b_col[i]]);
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

        uint4 pre_0, pre_1, pre_2, pre_3;
        int64_t ko = static_cast<int64_t>(kt + 1) * BK;
        if (has_next) {
            pre_0 = *reinterpret_cast<const uint4*>(gA0 + ko);
            pre_1 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(32) * stride_am + ko);
            pre_2 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(64) * stride_am + ko);
            pre_3 = *reinterpret_cast<const uint4*>(gA0 + static_cast<int64_t>(96) * stride_am + ko);
        }

        load_ab_kk(cur, 1, fa[1], fb[1]);
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 2, fa[0], fb[0]);
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 3, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0])        = convert_u4_fast(pre_0, shA0);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 1024]) = convert_u4_fast(pre_1, shA1);
            pre_0 = *reinterpret_cast<const uint4*>(gB0 + ko * stride_bk);
            pre_1 = *reinterpret_cast<const uint4*>(gB0 + (ko + 8) * stride_bk);
        }
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 4, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 2048]) = convert_u4_fast(pre_2, shA2);
            *reinterpret_cast<uint4*>(&smem_A[nxt][st_a0 + 3072]) = convert_u4_fast(pre_3, shA3);
            pre_2 = *reinterpret_cast<const uint4*>(gB0 + (ko + 16) * stride_bk);
            pre_3 = *reinterpret_cast<const uint4*>(gB0 + (ko + 24) * stride_bk);
        }
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 5, fa[1], fb[1]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b0])        = convert_u4_pair(pre_0, shBp0, shBp1, shBp2, shBp3);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b0 + 1024]) = convert_u4_pair(pre_1, shBp0, shBp1, shBp2, shBp3);
        }
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        load_ab_kk(cur, 6, fa[0], fb[0]);
        if (has_next) {
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b0 + 2048]) = convert_u4_pair(pre_2, shBp0, shBp1, shBp2, shBp3);
            *reinterpret_cast<uint4*>(&smem_B[nxt][st_b0 + 3072]) = convert_u4_pair(pre_3, shBp0, shBp1, shBp2, shBp3);
        }
        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        load_ab_kk(cur, 7, fa[1], fb[1]);
        hmma_64x64_k4(C_acc, fa[0], fb[0], mma_fn);

        hmma_64x64_k4(C_acc, fa[1], fb[1], mma_fn);

        if (has_next) {
            __syncthreads();
            stage = nxt;
            load_ab_kk(nxt, 0, fa[0], fb[0]);
        }
    }

    vbf16_fast_epilogue<HAS_EPILOGUE_OP>(
        C_acc, scale_A, scale_B, bias, bsm, bsn, alpha, beta,
        C, stride_cm, m_base, n_base, warp_m, warp_n, tile_r, tile_c, half_t, lane);
}

// ============================================================================
// Bandwidth-Bound Decode Kernel for M <= 32 (NT, K-contiguous, zero workspace)
// 8 warps/CTA (256 threads), BN=8 (1 warp = 1 output col n), 100% coalesced LDG.128 on B.
// ============================================================================
template <int MAX_M, bool HAS_EPILOGUE_OP>
__global__ void __launch_bounds__(256, 4) vbf16_decode_warp_nt(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    const uint16_t* __restrict__ bias,
    int64_t bsm, int64_t bsn,
    float alpha, float beta,
    uint16_t* __restrict__ C,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_bn, int64_t stride_cm
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 8 + warp_id;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }

    bool n_valid = (n < N);
    const uint16_t* gB_row = n_valid ? (B + static_cast<int64_t>(n) * stride_bn) : nullptr;

    if constexpr (MAX_M == 1) {
        // Pure GEMV (M=1): zero SMEM, zero __syncthreads(), 4x unrolled LDG.128 on B
        if (!n_valid) return;
        int k = lane * 8;
        int k_step = 256;
        // Main 4x-unrolled loop (1024 elems per iter per warp)
        for (; k + 3 * k_step < K; k += 4 * k_step) {
            uint4 b0 = *reinterpret_cast<const uint4*>(gB_row + k);
            uint4 b1 = *reinterpret_cast<const uint4*>(gB_row + k + k_step);
            uint4 b2 = *reinterpret_cast<const uint4*>(gB_row + k + 2 * k_step);
            uint4 b3 = *reinterpret_cast<const uint4*>(gB_row + k + 3 * k_step);
            uint4 a0 = __ldg(reinterpret_cast<const uint4*>(A + k));
            uint4 a1 = __ldg(reinterpret_cast<const uint4*>(A + k + k_step));
            uint4 a2 = __ldg(reinterpret_cast<const uint4*>(A + k + 2 * k_step));
            uint4 a3 = __ldg(reinterpret_cast<const uint4*>(A + k + 3 * k_step));

            auto fma_u4 = [](float s, uint4 a, uint4 b) {
                s = fmaf(__uint_as_float((a.x & 0xFFFFu) << 16), __uint_as_float((b.x & 0xFFFFu) << 16), s);
                s = fmaf(__uint_as_float(a.x & 0xFFFF0000u),      __uint_as_float(b.x & 0xFFFF0000u),      s);
                s = fmaf(__uint_as_float((a.y & 0xFFFFu) << 16), __uint_as_float((b.y & 0xFFFFu) << 16), s);
                s = fmaf(__uint_as_float(a.y & 0xFFFF0000u),      __uint_as_float(b.y & 0xFFFF0000u),      s);
                s = fmaf(__uint_as_float((a.z & 0xFFFFu) << 16), __uint_as_float((b.z & 0xFFFFu) << 16), s);
                s = fmaf(__uint_as_float(a.z & 0xFFFF0000u),      __uint_as_float(b.z & 0xFFFF0000u),      s);
                s = fmaf(__uint_as_float((a.w & 0xFFFFu) << 16), __uint_as_float((b.w & 0xFFFFu) << 16), s);
                s = fmaf(__uint_as_float(a.w & 0xFFFF0000u),      __uint_as_float(b.w & 0xFFFF0000u),      s);
                return s;
            };
            acc[0] = fma_u4(acc[0], a0, b0);
            acc[0] = fma_u4(acc[0], a1, b1);
            acc[0] = fma_u4(acc[0], a2, b2);
            acc[0] = fma_u4(acc[0], a3, b3);
        }
        for (; k < K; k += k_step) {
            uint4 b0 = *reinterpret_cast<const uint4*>(gB_row + k);
            uint4 a0 = __ldg(reinterpret_cast<const uint4*>(A + k));
            acc[0] = fmaf(__uint_as_float((a0.x & 0xFFFFu) << 16), __uint_as_float((b0.x & 0xFFFFu) << 16), acc[0]);
            acc[0] = fmaf(__uint_as_float(a0.x & 0xFFFF0000u),      __uint_as_float(b0.x & 0xFFFF0000u),      acc[0]);
            acc[0] = fmaf(__uint_as_float((a0.y & 0xFFFFu) << 16), __uint_as_float((b0.y & 0xFFFFu) << 16), acc[0]);
            acc[0] = fmaf(__uint_as_float(a0.y & 0xFFFF0000u),      __uint_as_float(b0.y & 0xFFFF0000u),      acc[0]);
            acc[0] = fmaf(__uint_as_float((a0.z & 0xFFFFu) << 16), __uint_as_float((b0.z & 0xFFFFu) << 16), acc[0]);
            acc[0] = fmaf(__uint_as_float(a0.z & 0xFFFF0000u),      __uint_as_float(b0.z & 0xFFFF0000u),      acc[0]);
            acc[0] = fmaf(__uint_as_float((a0.w & 0xFFFFu) << 16), __uint_as_float((b0.w & 0xFFFFu) << 16), acc[0]);
            acc[0] = fmaf(__uint_as_float(a0.w & 0xFFFF0000u),      __uint_as_float(b0.w & 0xFFFF0000u),      acc[0]);
        }
    } else {
        // M in [2..32]: stage A[M, BK] into SMEM once per BK tile, stream B 100% coalesced
        constexpr int BK = (MAX_M <= 8) ? 1024 : 512;
        constexpr int CHUNKS = BK / 256;  // 4 or 2
        __shared__ uint16_t smem_A[MAX_M][BK];

        for (int k_base = 0; k_base < K; k_base += BK) {
            int tile_k = min(BK, K - k_base);
            int tile_vec = tile_k >> 3;  // uint4 vectors per row
            int total_vec = M * tile_vec;
            for (int idx = tid; idx < total_vec; idx += 256) {
                int m = idx / tile_vec;
                int v = idx - m * tile_vec;
                uint4 a_val = *reinterpret_cast<const uint4*>(
                    A + static_cast<int64_t>(m) * stride_am + k_base + v * 8);
                *reinterpret_cast<uint4*>(&smem_A[m][v * 8]) = a_val;
            }
            __syncthreads();

            if (n_valid) {
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    int k_off = c * 256 + lane * 8;
                    if (k_off < tile_k) {
                        uint4 b_raw = *reinterpret_cast<const uint4*>(gB_row + k_base + k_off);
                        float fb0 = __uint_as_float((b_raw.x & 0xFFFFu) << 16);
                        float fb1 = __uint_as_float(b_raw.x & 0xFFFF0000u);
                        float fb2 = __uint_as_float((b_raw.y & 0xFFFFu) << 16);
                        float fb3 = __uint_as_float(b_raw.y & 0xFFFF0000u);
                        float fb4 = __uint_as_float((b_raw.z & 0xFFFFu) << 16);
                        float fb5 = __uint_as_float(b_raw.z & 0xFFFF0000u);
                        float fb6 = __uint_as_float((b_raw.w & 0xFFFFu) << 16);
                        float fb7 = __uint_as_float(b_raw.w & 0xFFFF0000u);

                        #pragma unroll
                        for (int m = 0; m < MAX_M; ++m) {
                            if (m < M) {
                                uint4 a_raw = *reinterpret_cast<const uint4*>(&smem_A[m][k_off]);
                                float s = acc[m];
                                s = fmaf(__uint_as_float((a_raw.x & 0xFFFFu) << 16), fb0, s);
                                s = fmaf(__uint_as_float(a_raw.x & 0xFFFF0000u),      fb1, s);
                                s = fmaf(__uint_as_float((a_raw.y & 0xFFFFu) << 16), fb2, s);
                                s = fmaf(__uint_as_float(a_raw.y & 0xFFFF0000u),      fb3, s);
                                s = fmaf(__uint_as_float((a_raw.z & 0xFFFFu) << 16), fb4, s);
                                s = fmaf(__uint_as_float(a_raw.z & 0xFFFF0000u),      fb5, s);
                                s = fmaf(__uint_as_float((a_raw.w & 0xFFFFu) << 16), fb6, s);
                                s = fmaf(__uint_as_float(a_raw.w & 0xFFFF0000u),      fb7, s);
                                acc[m] = s;
                            }
                        }
                    }
                }
            }
            if (k_base + BK < K) {
                __syncthreads();
            }
        }
    }

    if (!n_valid) return;

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) {
                if constexpr (HAS_EPILOGUE_OP) {
                    v *= alpha;
                    if (bias != nullptr) {
                        uint16_t b_u16 = bias[static_cast<int64_t>(m) * bsm + static_cast<int64_t>(n) * bsn];
                        v += beta * __uint_as_float(static_cast<uint32_t>(b_u16) << 16);
                    }
                }
                C[static_cast<int64_t>(m) * stride_cm + n] = f32_to_bf16_rn(v);
            }
        }
    }
}

// General fallback kernel for unaligned shapes, TN/TT, addmm bias/alpha/beta, and 3D bmm (0 spills!)
template <int BM, int BN, int BK, int WARPS_M, int WARPS_N, bool HAS_BIAS, bool HAS_BATCH>
__global__ void __launch_bounds__(256, 1) virtual_bf16_gemm_general_kernel(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ C,
    int M, int N, int K,
    int64_t stride_am, int64_t stride_ak, int64_t stride_ab,
    int64_t stride_bk, int64_t stride_bn, int64_t stride_bb,
    int64_t stride_cm, int64_t stride_cn, int64_t stride_cb,
    int64_t bias_stride_m, int64_t bias_stride_n,
    float alpha, float beta
) {
    constexpr int WM_TILES = (BM / WARPS_M) / 16;
    constexpr int WN_TILES = (BN / WARPS_N) / 16;
    constexpr int SMEM_STRIDE = BK + 8;
    constexpr int A_STAGE_ELEMS = BM * SMEM_STRIDE;
    constexpr int B_STAGE_ELEMS = BN * SMEM_STRIDE;

    int block_m = blockIdx.y;
    int block_n = blockIdx.x;
    int m_base = block_m * BM;
    int n_base = block_n * BN;

    if constexpr (HAS_BATCH) {
        int b = blockIdx.z;
        A += static_cast<int64_t>(b) * stride_ab;
        B += static_cast<int64_t>(b) * stride_bb;
        C += static_cast<int64_t>(b) * stride_cb;
    }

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

    extern __shared__ char smem_raw[];
    uint16_t* const smem_A_base = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* const smem_B_base = smem_A_base + 2 * A_STAGE_ELEMS;
    float* const smem_As_base   = reinterpret_cast<float*>(smem_B_base + 2 * B_STAGE_ELEMS);
    float* const smem_Bs_base   = smem_As_base + 2 * BM;

    float C_master[WM_TILES][WN_TILES][8];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_master[wm][wn][r] = 0.0f;

    auto stage_general = [&](
        const uint16_t* g_ptr, int64_t s_row, int64_t s_k,
        int r_base, int k_base, int max_r, int max_k,
        uint16_t* s_tile, float* s_scale, int rows_count
    ) {
        for (int idx = tid; idx < rows_count * BK; idx += 256) {
            int r = idx / BK;
            int ks = idx % BK;
            int gr = r_base + r;
            int gk = k_base + ks;
            s_tile[r * SMEM_STRIDE + ks] = (gr < max_r && gk < max_k)
                ? g_ptr[static_cast<int64_t>(gr) * s_row + static_cast<int64_t>(gk) * s_k]
                : 0u;
        }
        __syncthreads();
        for (int r_off = 0; r_off < rows_count; r_off += 64) {
            int r = r_off + (tid >> 2);
            int k_sub = (tid & 3) * 8;
            uint4 raw = *reinterpret_cast<const uint4*>(s_tile + r * SMEM_STRIDE + k_sub);
            int emax = max(max(max_exp_u32(raw.x), max_exp_u32(raw.y)),
                           max(max_exp_u32(raw.z), max_exp_u32(raw.w)));
            emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 1));
            emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 2));
            int eff_emax = (emax <= 0) ? 285 : (emax < 30 ? 30 : emax);
            uint32_t sh = static_cast<uint32_t>((eff_emax - 30) << 7);
            uint32_t sh2 = sh | (sh << 16);
            *reinterpret_cast<uint4*>(s_tile + r * SMEM_STRIDE + k_sub) = convert_u4_fast(raw, sh2);
            if ((tid & 3) == 0) {
                s_scale[r] = (emax <= 0) ? 0.0f : make_pow2_scale(eff_emax);
            }
        }
    };

    int num_k_tiles = (K + BK - 1) / BK;
    int stage = 0;
    stage_general(A, stride_am, stride_ak, m_base, 0, M, K, smem_A_base, smem_As_base, BM);
    stage_general(B, stride_bn, stride_bk, n_base, 0, N, K, smem_B_base, smem_Bs_base, BN);
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;
        if (kt + 1 < num_k_tiles) {
            int nk = (kt + 1) * BK;
            stage_general(A, stride_am, stride_ak, m_base, nk, M, K,
                          smem_A_base + nxt * A_STAGE_ELEMS, smem_As_base + nxt * BM, BM);
            stage_general(B, stride_bn, stride_bk, n_base, nk, N, K,
                          smem_B_base + nxt * B_STAGE_ELEMS, smem_Bs_base + nxt * BN, BN);
        }

        const uint16_t* cur_A = smem_A_base + cur * A_STAGE_ELEMS;
        const uint16_t* cur_B = smem_B_base + cur * B_STAGE_ELEMS;
        const float* cur_As = smem_As_base + cur * BM;
        const float* cur_Bs = smem_Bs_base + cur * BN;

        float C_local[WM_TILES][WN_TILES][8];
        #pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm)
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn)
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    C_local[wm][wn][r] = 0.0f;

        uint32_t fa[WM_TILES][2], fb[WN_TILES][2];
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 4) {
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm) {
                uint2 ld = *reinterpret_cast<const uint2*>(cur_A + (warp_m * (WM_TILES * 16) + wm * 16 + a_row_local) * SMEM_STRIDE + kk);
                fa[wm][0] = ld.x; fa[wm][1] = ld.y;
            }
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn) {
                uint2 ld = *reinterpret_cast<const uint2*>(cur_B + (warp_n * (WN_TILES * 16) + wn * 16 + b_col_local) * SMEM_STRIDE + kk);
                fb[wn][0] = ld.x; fb[wn][1] = ld.y;
            }
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm)
                #pragma unroll
                for (int wn = 0; wn < WN_TILES; ++wn)
                    mma_m8n8k4_row_col_f32(C_local[wm][wn], fa[wm], fb[wn], C_local[wm][wn]);
        }

        #pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
            int r0 = warp_m * (WM_TILES * 16) + wm * 16 + tile_r + half_t * 4 + (lane & 1);
            float as0 = cur_As[r0], as2 = cur_As[r0 + 2];
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn) {
                int c0 = warp_n * (WN_TILES * 16) + wn * 16 + tile_c + (lane & 2);
                float bs0 = cur_Bs[c0], bs1 = cur_Bs[c0 + 1], bs4 = cur_Bs[c0 + 4], bs5 = cur_Bs[c0 + 5];
                C_master[wm][wn][0] += (C_local[wm][wn][0] * as0) * bs0;
                C_master[wm][wn][1] += (C_local[wm][wn][1] * as0) * bs1;
                C_master[wm][wn][2] += (C_local[wm][wn][2] * as2) * bs0;
                C_master[wm][wn][3] += (C_local[wm][wn][3] * as2) * bs1;
                C_master[wm][wn][4] += (C_local[wm][wn][4] * as0) * bs4;
                C_master[wm][wn][5] += (C_local[wm][wn][5] * as0) * bs5;
                C_master[wm][wn][6] += (C_local[wm][wn][6] * as2) * bs4;
                C_master[wm][wn][7] += (C_local[wm][wn][7] * as2) * bs5;
            }
        }

        if (kt + 1 < num_k_tiles) {
            __syncthreads();
            stage = nxt;
        }
    }

    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        int r0 = m_base + warp_m * (WM_TILES * 16) + wm * 16 + tile_r + half_t * 4 + (lane & 1);
        int r2 = r0 + 2;
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
            int c0 = n_base + warp_n * (WN_TILES * 16) + wn * 16 + tile_c + (lane & 2);
            int c4 = c0 + 4;
            float v0 = C_master[wm][wn][0] * alpha, v1 = C_master[wm][wn][1] * alpha;
            float v2 = C_master[wm][wn][2] * alpha, v3 = C_master[wm][wn][3] * alpha;
            float v4 = C_master[wm][wn][4] * alpha, v5 = C_master[wm][wn][5] * alpha;
            float v6 = C_master[wm][wn][6] * alpha, v7 = C_master[wm][wn][7] * alpha;

            auto ld_bf = [](uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); };
            if constexpr (HAS_BIAS) {
                if (r0 < M) {
                    if (c0 < N)     v0 += beta * ld_bf(bias[r0 * bias_stride_m + c0 * bias_stride_n]);
                    if (c0 + 1 < N) v1 += beta * ld_bf(bias[r0 * bias_stride_m + (c0 + 1) * bias_stride_n]);
                    if (c4 < N)     v4 += beta * ld_bf(bias[r0 * bias_stride_m + c4 * bias_stride_n]);
                    if (c4 + 1 < N) v5 += beta * ld_bf(bias[r0 * bias_stride_m + (c4 + 1) * bias_stride_n]);
                }
                if (r2 < M) {
                    if (c0 < N)     v2 += beta * ld_bf(bias[r2 * bias_stride_m + c0 * bias_stride_n]);
                    if (c0 + 1 < N) v3 += beta * ld_bf(bias[r2 * bias_stride_m + (c0 + 1) * bias_stride_n]);
                    if (c4 < N)     v6 += beta * ld_bf(bias[r2 * bias_stride_m + c4 * bias_stride_n]);
                    if (c4 + 1 < N) v7 += beta * ld_bf(bias[r2 * bias_stride_m + (c4 + 1) * bias_stride_n]);
                }
            }
            if (r0 < M) {
                if (c0 < N)     C[r0 * stride_cm + c0 * stride_cn] = f32_to_bf16_rn(v0);
                if (c0 + 1 < N) C[r0 * stride_cm + (c0 + 1) * stride_cn] = f32_to_bf16_rn(v1);
                if (c4 < N)     C[r0 * stride_cm + c4 * stride_cn] = f32_to_bf16_rn(v4);
                if (c4 + 1 < N) C[r0 * stride_cm + (c4 + 1) * stride_cn] = f32_to_bf16_rn(v5);
            }
            if (r2 < M) {
                if (c0 < N)     C[r2 * stride_cm + c0 * stride_cn] = f32_to_bf16_rn(v2);
                if (c0 + 1 < N) C[r2 * stride_cm + (c0 + 1) * stride_cn] = f32_to_bf16_rn(v3);
                if (c4 < N)     C[r2 * stride_cm + c4 * stride_cn] = f32_to_bf16_rn(v6);
                if (c4 + 1 < N) C[r2 * stride_cm + (c4 + 1) * stride_cn] = f32_to_bf16_rn(v7);
            }
        }
    }
}

}  // namespace

void compute_bf16_b_scales_raw(
    const uint16_t* B,
    int N, int K,
    int64_t sbk, int64_t sbn,
    bool is_nn,
    uint32_t* out_shB,
    float* out_scB,
    uint32_t* tmp_col_emax,
    cudaStream_t stream
) {
    if (!is_nn) {
        compute_bf16_row_scales_k_contig<<<(N + 7) / 8, 256, 0, stream>>>(B, N, K, sbn, out_shB, out_scB);
    } else {
        cudaMemsetAsync(tmp_col_emax, 0, static_cast<size_t>(N) * sizeof(uint32_t), stream);
        int split_k = min(16, (K + 15) / 16);
        dim3 grid_col(N / 128, split_k);
        compute_bf16_col_emax_2d<<<grid_col, 256, 0, stream>>>(B, K, N, sbk, tmp_col_emax);
        finalize_bf16_col_scales<<<(N / 2 + 255) / 256, 256, 0, stream>>>(tmp_col_emax, N, out_shB, out_scB);
    }
}

void launch_virtual_bf16_gemm_raw(
    const uint16_t* A, const uint16_t* B, const uint16_t* bias_ptr, uint16_t* C,
    void* workspace_ptr,
    const uint32_t* cached_shB, const float* cached_scB,
    int M, int N, int K, int batch,
    int64_t sam, int64_t sak, int64_t sab,
    int64_t sbk, int64_t sbn, int64_t sbb,
    int64_t scm, int64_t scn, int64_t scb,
    int64_t bsm, int64_t bsn,
    float alpha, float beta,
    bool has_bias, bool is_batched,
    cudaStream_t stream
) {
    bool ptr_aligned = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0)
                    && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0)
                    && ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);

    bool use_epilogue_op = has_bias || (alpha != 1.0f);
    const uint16_t* ep_bias = has_bias ? bias_ptr : nullptr;

    // Bandwidth-bound decode path for M <= 32 (NT, K-contiguous, zero workspace, 0 pre-pass)
    bool decode_nt = !is_batched && (M > 0) && (M <= 32)
                  && (sak == 1) && (sbk == 1) && (scn == 1)
                  && (K % 8 == 0)
                  && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0)
                  && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0)
                  && (sam % 8 == 0) && (sbn % 8 == 0);
    if (decode_nt) {
        dim3 grid((N + 7) / 8);
        auto launch_decode = [&](auto tag) {
            constexpr int MAX_M = decltype(tag)::value;
            if (use_epilogue_op) {
                vbf16_decode_warp_nt<MAX_M, true><<<grid, 256, 0, stream>>>(
                    A, B, ep_bias, bsm, bsn, alpha, beta, C, M, N, K, sam, sbn, scm);
            } else {
                vbf16_decode_warp_nt<MAX_M, false><<<grid, 256, 0, stream>>>(
                    A, B, nullptr, 0, 0, 1.0f, 0.0f, C, M, N, K, sam, sbn, scm);
            }
        };
        if (M == 1) {
            launch_decode(std::integral_constant<int, 1>{});
        } else if (M <= 8) {
            launch_decode(std::integral_constant<int, 8>{});
        } else if (M <= 16) {
            launch_decode(std::integral_constant<int, 16>{});
        } else {
            launch_decode(std::integral_constant<int, 32>{});
        }
        return;
    }

    bool fast_dims = ptr_aligned && !is_batched && (workspace_ptr != nullptr)
                  && (M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0)
                  && (scn == 1) && (scm % 8 == 0);

    if (fast_dims && sak == 1 && sbk == 1 && (sam % 8 == 0) && (sbn % 8 == 0)) {
        uint32_t* shA = reinterpret_cast<uint32_t*>(workspace_ptr);
        uint32_t* shB_ws = shA + M;
        float* scA    = reinterpret_cast<float*>(shB_ws + N);
        float* scB_ws = scA + M;
        compute_bf16_row_scales_k_contig<<<(M + 7) / 8, 256, 0, stream>>>(A, M, K, sam, shA, scA);
        const uint32_t* shB = cached_shB;
        const float* scB    = cached_scB;
        if (shB == nullptr || scB == nullptr) {
            compute_bf16_row_scales_k_contig<<<(N + 7) / 8, 256, 0, stream>>>(B, N, K, sbn, shB_ws, scB_ws);
            shB = shB_ws;
            scB = scB_ws;
        }
        if ((M % 256 == 0) && ((M / 256) * (N / 128) >= 80)) {
            dim3 grid(N / 128, M / 256);
            if (use_epilogue_op) {
                vbf16_256x128x32_1cta_nt<true><<<grid, 256, 0, stream>>>(
                    A, B, shA, shB, scA, scB, ep_bias, bsm, bsn, alpha, beta, C, M, N, K, sam, sbn, scm);
            } else {
                vbf16_256x128x32_1cta_nt<false><<<grid, 256, 0, stream>>>(
                    A, B, shA, shB, scA, scB, nullptr, 0, 0, 1.0f, 0.0f, C, M, N, K, sam, sbn, scm);
            }
        } else {
            dim3 grid(N / 128, M / 128);
            if (use_epilogue_op) {
                vbf16_128x128x32_2cta_nt<true><<<grid, 128, 0, stream>>>(
                    A, B, shA, shB, scA, scB, ep_bias, bsm, bsn, alpha, beta, C, M, N, K, sam, sbn, scm);
            } else {
                vbf16_128x128x32_2cta_nt<false><<<grid, 128, 0, stream>>>(
                    A, B, shA, shB, scA, scB, nullptr, 0, 0, 1.0f, 0.0f, C, M, N, K, sam, sbn, scm);
            }
        }
        return;
    }

    if (fast_dims && sak == 1 && sbn == 1 && (sam % 8 == 0) && (sbk % 8 == 0)) {
        uint32_t* shA         = reinterpret_cast<uint32_t*>(workspace_ptr);
        uint32_t* shB_pair_ws = shA + M;
        float* scA            = reinterpret_cast<float*>(shB_pair_ws + N);
        float* scB_ws         = scA + M;
        uint32_t* col_emax    = reinterpret_cast<uint32_t*>(scB_ws + N);

        compute_bf16_row_scales_k_contig<<<(M + 7) / 8, 256, 0, stream>>>(A, M, K, sam, shA, scA);
        const uint32_t* shB_pair = cached_shB;
        const float* scB         = cached_scB;
        if (shB_pair == nullptr || scB == nullptr) {
            cudaMemsetAsync(col_emax, 0, static_cast<size_t>(N) * sizeof(uint32_t), stream);
            int split_k = min(16, (K + 15) / 16);
            dim3 grid_col(N / 128, split_k);
            compute_bf16_col_emax_2d<<<grid_col, 256, 0, stream>>>(B, K, N, sbk, col_emax);
            finalize_bf16_col_scales<<<(N / 2 + 255) / 256, 256, 0, stream>>>(col_emax, N, shB_pair_ws, scB_ws);
            shB_pair = shB_pair_ws;
            scB      = scB_ws;
        }

        if ((M % 256 == 0) && ((M / 256) * (N / 128) >= 80)) {
            dim3 grid(N / 128, M / 256);
            if (use_epilogue_op) {
                vbf16_256x128x32_1cta_nn<true><<<grid, 256, 0, stream>>>(
                    A, B, shA, shB_pair, scA, scB, ep_bias, bsm, bsn, alpha, beta, C, M, N, K, sam, sbk, scm);
            } else {
                vbf16_256x128x32_1cta_nn<false><<<grid, 256, 0, stream>>>(
                    A, B, shA, shB_pair, scA, scB, nullptr, 0, 0, 1.0f, 0.0f, C, M, N, K, sam, sbk, scm);
            }
        } else {
            dim3 grid(N / 128, M / 128);
            if (use_epilogue_op) {
                vbf16_128x128x32_2cta_nn<true><<<grid, 128, 0, stream>>>(
                    A, B, shA, shB_pair, scA, scB, ep_bias, bsm, bsn, alpha, beta, C, M, N, K, sam, sbk, scm);
            } else {
                vbf16_128x128x32_2cta_nn<false><<<grid, 128, 0, stream>>>(
                    A, B, shA, shB_pair, scA, scB, nullptr, 0, 0, 1.0f, 0.0f, C, M, N, K, sam, sbk, scm);
            }
        }
        return;
    }

    // General path (64x128x32, 0 spills)
    constexpr int BM = 64, BN = 128, BK = 32;
    size_t smem_bytes = (2 * (BM + BN) * (BK + 8)) * sizeof(uint16_t) + (2 * (BM + BN)) * sizeof(float);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, is_batched ? batch : 1);
    dim3 block(256);
    if (has_bias) {
        if (is_batched) virtual_bf16_gemm_general_kernel<64, 128, 32, 2, 4, true, true><<<grid, block, smem_bytes, stream>>>(A, B, bias_ptr, C, M, N, K, sam, sak, sab, sbk, sbn, sbb, scm, scn, scb, bsm, bsn, alpha, beta);
        else            virtual_bf16_gemm_general_kernel<64, 128, 32, 2, 4, true, false><<<grid, block, smem_bytes, stream>>>(A, B, bias_ptr, C, M, N, K, sam, sak, sab, sbk, sbn, sbb, scm, scn, scb, bsm, bsn, alpha, beta);
    } else {
        if (is_batched) virtual_bf16_gemm_general_kernel<64, 128, 32, 2, 4, false, true><<<grid, block, smem_bytes, stream>>>(A, B, bias_ptr, C, M, N, K, sam, sak, sab, sbk, sbn, sbb, scm, scn, scb, bsm, bsn, alpha, beta);
        else            virtual_bf16_gemm_general_kernel<64, 128, 32, 2, 4, false, false><<<grid, block, smem_bytes, stream>>>(A, B, bias_ptr, C, M, N, K, sam, sak, sab, sbk, sbn, sbb, scm, scn, scb, bsm, bsn, alpha, beta);
    }
}

}  // namespace volta_native