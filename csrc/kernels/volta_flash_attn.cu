#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "volta_alu_unpack.cuh"
#include "volta_mma.cuh"

namespace volta_native {

namespace {

constexpr float LOG2_E = 1.44269504088896340736f;

// ============================================================================
// Pure-ALU / Warp Helpers for Volta HMMA.884 FlashAttention
// ============================================================================

template <int ROWS, int D, bool IS_BF16>
__device__ __forceinline__ float load_tile_gmem_to_smem(
    const uint16_t* __restrict__ gmem,
    int64_t stride_s,
    int seq_len,
    int row_start,
    uint16_t* __restrict__ smem,
    int* __restrict__ smem_emax,
    int tid,
    int warp_id,
    int lane
) {
    constexpr int STRIDE_D = D + 8;
    constexpr int VECS_PER_ROW = D / 8;  // 8x uint16_t per uint4 (16 bytes)
    constexpr int TOTAL_VECS = ROWS * VECS_PER_ROW;
    constexpr int ITERS = (TOTAL_VECS + 127) / 128;

    uint4 buf[ITERS];
    int local_emax = 0;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int v_idx = tid + it * 128;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (v_idx < TOTAL_VECS) {
            int r = v_idx / VECS_PER_ROW;
            int c_vec = v_idx % VECS_PER_ROW;
            int g_row = row_start + r;
            if (g_row < seq_len) {
                v = *reinterpret_cast<const uint4*>(
                    gmem + static_cast<int64_t>(g_row) * stride_s + c_vec * 8);
                if constexpr (IS_BF16) {
                    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        int e0 = static_cast<int>((words[w] >> 7) & 0xFFu);
                        int e1 = static_cast<int>((words[w] >> 23) & 0xFFu);
                        local_emax = max(local_emax, (e0 == 255) ? 0 : e0);
                        local_emax = max(local_emax, (e1 == 255) ? 0 : e1);
                    }
                }
            }
        }
        buf[it] = v;
    }

    float scale = 1.0f;
    int e_shift = 0;
    if constexpr (IS_BF16) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            local_emax = max(local_emax, __shfl_xor_sync(0xFFFFFFFFu, local_emax, off));
        }
        if (lane == 0) {
            smem_emax[warp_id] = local_emax;
        }
        __syncthreads();
        int e_max = smem_emax[0];
        e_max = max(e_max, smem_emax[1]);
        e_max = max(e_max, smem_emax[2]);
        e_max = max(e_max, smem_emax[3]);
        e_shift = e_max - 30;
        scale = make_pow2_scale(e_max);
        __syncthreads();  // Ensure all warps finish reading smem_emax before any next-tile write
    }

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int v_idx = tid + it * 128;
        if (v_idx < TOTAL_VECS) {
            int r = v_idx / VECS_PER_ROW;
            int c_vec = v_idx % VECS_PER_ROW;
            uint4 out_v = buf[it];
            if constexpr (IS_BF16) {
                out_v.x = bf16x2_to_shifted_fp16x2(out_v.x, e_shift);
                out_v.y = bf16x2_to_shifted_fp16x2(out_v.y, e_shift);
                out_v.z = bf16x2_to_shifted_fp16x2(out_v.z, e_shift);
                out_v.w = bf16x2_to_shifted_fp16x2(out_v.w, e_shift);
            }
            *reinterpret_cast<uint4*>(&smem[r * STRIDE_D + c_vec * 8]) = out_v;
        }
    }
    return scale;
}

// Compute warp-local power-of-two scale for dS so FP16 packing never overflows or underflows.
__device__ __forceinline__ void compute_pow2_scale_warp(
    float local_max_abs, float& out_scale, float& out_inv_scale
) {
    float max_abs = local_max_abs;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, off));
    }
    if (max_abs == 0.0f) {
        out_scale = 0.0f;
        out_inv_scale = 0.0f;
        return;
    }
    int exp_f = static_cast<int>((__float_as_uint(max_abs) >> 23) & 0xFFu) - 127;
    int shift = max(-120, min(120, exp_f - 10));
    out_scale = __uint_as_float(static_cast<uint32_t>(shift + 127) << 23);
    out_inv_scale = __uint_as_float(static_cast<uint32_t>(-shift + 127) << 23);
}

// Zero-SMEM register shuffle: 16x16 accumulator packed as 4 half2 words per thread
// -> 4 slices of mma_m8n8k4 row-major Operand A (k = 0..3, 4..7, 8..11, 12..15).
__device__ __forceinline__ void pack_acc_to_a_slices(
    const uint32_t h01,
    const uint32_t h23,
    const uint32_t h45,
    const uint32_t h67,
    int lane,
    int b1,
    uint32_t a_slices[4][2]
) {
    uint32_t h01_x2 = __shfl_xor_sync(0xFFFFFFFFu, h01, 2);
    uint32_t h23_x2 = __shfl_xor_sync(0xFFFFFFFFu, h23, 2);
    uint32_t h45_x2 = __shfl_xor_sync(0xFFFFFFFFu, h45, 2);
    uint32_t h67_x2 = __shfl_xor_sync(0xFFFFFFFFu, h67, 2);

    uint32_t p0_lo = (b1 == 0) ? h01 : h23_x2;
    uint32_t p0_hi = (b1 == 0) ? h01_x2 : h23;
    uint32_t p4_lo = (b1 == 0) ? h45 : h67_x2;
    uint32_t p4_hi = (b1 == 0) ? h45_x2 : h67;

    int src_lo = lane & ~4;
    int src_hi = lane | 4;

    a_slices[0][0] = __shfl_sync(0xFFFFFFFFu, p0_lo, src_lo);
    a_slices[0][1] = __shfl_sync(0xFFFFFFFFu, p0_hi, src_lo);
    a_slices[1][0] = __shfl_sync(0xFFFFFFFFu, p4_lo, src_lo);
    a_slices[1][1] = __shfl_sync(0xFFFFFFFFu, p4_hi, src_lo);
    a_slices[2][0] = __shfl_sync(0xFFFFFFFFu, p0_lo, src_hi);
    a_slices[2][1] = __shfl_sync(0xFFFFFFFFu, p0_hi, src_hi);
    a_slices[3][0] = __shfl_sync(0xFFFFFFFFu, p4_lo, src_hi);
    a_slices[3][1] = __shfl_sync(0xFFFFFFFFu, p4_hi, src_hi);
}

// ============================================================================
// Forward Kernel: Br=64, Bc=64, 4 warps (128 threads), SMEM <= 34.5 KB
// ============================================================================

template <int D, bool IS_BF16, bool IS_CAUSAL>
__global__ void __launch_bounds__(128, 2) volta_flash_attn_fwd_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    uint16_t* __restrict__ O,
    float* __restrict__ LSE,
    int B,
    int H_q,
    int H_kv,
    int Sq,
    int Skv,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int64_t lse_sb, int64_t lse_sh,
    float softmax_scale_log2
) {
    constexpr int Br = 64;
    constexpr int Bc = (IS_BF16 && D == 128) ? 32 : 64;
    constexpr bool SEPARATE_KV = (IS_BF16 && D == 128);
    constexpr int STRIDE_D = D + 8;
    constexpr int D_TILES = D / 16;
    constexpr int K_STEPS = D / 4;
    constexpr int N_TILES = Bc / 16;

    __shared__ uint16_t Q_smem[Br * STRIDE_D];
    __shared__ uint16_t K_smem[Bc * STRIDE_D];
    __shared__ uint16_t V_smem[(SEPARATE_KV ? Bc : 1) * STRIDE_D];
    __shared__ int smem_emax[4];

    uint16_t* const V_buf = SEPARATE_KV ? V_smem : K_smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tile_id = (lane >> 2) & 3;
    const int tile_r = (tile_id >> 1) * 8;
    const int tile_c = (tile_id & 1) * 8;
    const int half_t = (lane >> 4) & 1;
    const int b1 = (lane >> 1) & 1;
    const int b0 = lane & 1;
    const int lane_k = lane & 3;

    const int q_blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int h_q = bh % H_q;
    const int group_size = H_q / H_kv;
    const int h_kv = h_q / group_size;

    const int q_start = q_blk * Br;
    const int warp_m = warp_id * 16;
    const int r0 = q_start + warp_m + tile_r + half_t * 4 + b0;
    const int r1 = r0 + 2;

    const uint16_t* Q_ptr = Q + static_cast<int64_t>(b) * q_sb + static_cast<int64_t>(h_q) * q_sh;
    const uint16_t* K_ptr = K + static_cast<int64_t>(b) * k_sb + static_cast<int64_t>(h_kv) * k_sh;
    const uint16_t* V_ptr = V + static_cast<int64_t>(b) * v_sb + static_cast<int64_t>(h_kv) * v_sh;

    float scale_Q = load_tile_gmem_to_smem<Br, D, IS_BF16>(
        Q_ptr, q_ss, Sq, q_start, Q_smem, smem_emax, tid, warp_id, lane);
    __syncthreads();

    float O_acc[D_TILES][8];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) O_acc[dt][r] = 0.0f;
    }
    float m_r0 = -INFINITY;
    float m_r1 = -INFINITY;
    float l_r0 = 0.0f;
    float l_r1 = 0.0f;

    int num_kv_blocks = (Skv + Bc - 1) / Bc;
    if constexpr (IS_CAUSAL) {
        int max_q_row = min(q_start + Br - 1, Sq - 1);
        int causal_blocks = (max_q_row + Bc) / Bc;
        if (causal_blocks < num_kv_blocks) num_kv_blocks = causal_blocks;
    }

    for (int kv_blk = 0; kv_blk < num_kv_blocks; ++kv_blk) {
        const int kv_start = kv_blk * Bc;

        float scale_K = load_tile_gmem_to_smem<Bc, D, IS_BF16>(
            K_ptr, k_ss, Skv, kv_start, K_smem, smem_emax, tid, warp_id, lane);
        __syncthreads();

        float S[N_TILES][8];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) S[nt][r] = 0.0f;
        }

        const int q_a_row = warp_m + tile_r + half_t * 4 + lane_k;
        const int k_b_row_base = tile_c + half_t * 4 + lane_k;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int k_off = ks * 4;
            uint2 a_frag = *reinterpret_cast<const uint2*>(&Q_smem[q_a_row * STRIDE_D + k_off]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint2 b_frag = *reinterpret_cast<const uint2*>(
                    &K_smem[(nt * 16 + k_b_row_base) * STRIDE_D + k_off]);
                mma_m8n8k4_row_col_f32(
                    S[nt], reinterpret_cast<const uint32_t*>(&a_frag),
                    reinterpret_cast<const uint32_t*>(&b_frag), S[nt]);
            }
        }
        if constexpr (!SEPARATE_KV) {
            __syncthreads();
        }

        float scale_V = load_tile_gmem_to_smem<Bc, D, IS_BF16>(
            V_ptr, v_ss, Skv, kv_start, V_buf, smem_emax, tid, warp_id, lane);

        const float qk_scale = scale_Q * scale_K * softmax_scale_log2;
        const bool need_mask = (kv_start + Bc > Skv) || (IS_CAUSAL && (kv_start + Bc - 1 > q_start));

        float row_max_r0 = -INFINITY;
        float row_max_r1 = -INFINITY;

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int c0 = kv_start + nt * 16 + tile_c + b1 * 2;
            const int c4 = c0 + 4;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                S[nt][r] *= qk_scale;
            }
            if (need_mask) {
                const int col[8] = {c0, c0 + 1, c0, c0 + 1, c4, c4 + 1, c4, c4 + 1};
                if (col[0] >= Skv || (IS_CAUSAL && col[0] > r0)) S[nt][0] = -INFINITY;
                if (col[1] >= Skv || (IS_CAUSAL && col[1] > r0)) S[nt][1] = -INFINITY;
                if (col[2] >= Skv || (IS_CAUSAL && col[2] > r1)) S[nt][2] = -INFINITY;
                if (col[3] >= Skv || (IS_CAUSAL && col[3] > r1)) S[nt][3] = -INFINITY;
                if (col[4] >= Skv || (IS_CAUSAL && col[4] > r0)) S[nt][4] = -INFINITY;
                if (col[5] >= Skv || (IS_CAUSAL && col[5] > r0)) S[nt][5] = -INFINITY;
                if (col[6] >= Skv || (IS_CAUSAL && col[6] > r1)) S[nt][6] = -INFINITY;
                if (col[7] >= Skv || (IS_CAUSAL && col[7] > r1)) S[nt][7] = -INFINITY;
            }
            row_max_r0 = fmaxf(row_max_r0, fmaxf(fmaxf(S[nt][0], S[nt][1]), fmaxf(S[nt][4], S[nt][5])));
            row_max_r1 = fmaxf(row_max_r1, fmaxf(fmaxf(S[nt][2], S[nt][3]), fmaxf(S[nt][6], S[nt][7])));
        }

        row_max_r0 = fmaxf(row_max_r0, __shfl_xor_sync(0xFFFFFFFFu, row_max_r0, 2));
        row_max_r0 = fmaxf(row_max_r0, __shfl_xor_sync(0xFFFFFFFFu, row_max_r0, 4));
        row_max_r1 = fmaxf(row_max_r1, __shfl_xor_sync(0xFFFFFFFFu, row_max_r1, 2));
        row_max_r1 = fmaxf(row_max_r1, __shfl_xor_sync(0xFFFFFFFFu, row_max_r1, 4));

        float m_new_r0 = fmaxf(m_r0, row_max_r0);
        float m_new_r1 = fmaxf(m_r1, row_max_r1);
        float m_safe_r0 = (m_new_r0 == -INFINITY) ? 0.0f : m_new_r0;
        float m_safe_r1 = (m_new_r1 == -INFINITY) ? 0.0f : m_new_r1;

        float rescale_r0 = (m_r0 == -INFINITY) ? 0.0f : exp2f(m_r0 - m_safe_r0);
        float rescale_r1 = (m_r1 == -INFINITY) ? 0.0f : exp2f(m_r1 - m_safe_r1);

        l_r0 *= rescale_r0;
        l_r1 *= rescale_r1;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            O_acc[dt][0] *= rescale_r0; O_acc[dt][1] *= rescale_r0;
            O_acc[dt][4] *= rescale_r0; O_acc[dt][5] *= rescale_r0;
            O_acc[dt][2] *= rescale_r1; O_acc[dt][3] *= rescale_r1;
            O_acc[dt][6] *= rescale_r1; O_acc[dt][7] *= rescale_r1;
        }

        uint32_t P_h[N_TILES][4];
        float p_sum_r0 = 0.0f;
        float p_sum_r1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            float p0 = exp2f(S[nt][0] - m_safe_r0);
            float p1 = exp2f(S[nt][1] - m_safe_r0);
            float p2 = exp2f(S[nt][2] - m_safe_r1);
            float p3 = exp2f(S[nt][3] - m_safe_r1);
            float p4 = exp2f(S[nt][4] - m_safe_r0);
            float p5 = exp2f(S[nt][5] - m_safe_r0);
            float p6 = exp2f(S[nt][6] - m_safe_r1);
            float p7 = exp2f(S[nt][7] - m_safe_r1);
            p_sum_r0 += (p0 + p1) + (p4 + p5);
            p_sum_r1 += (p2 + p3) + (p6 + p7);
            P_h[nt][0] = f32x2_to_fp16x2_rn(p0, p1);
            P_h[nt][1] = f32x2_to_fp16x2_rn(p2, p3);
            P_h[nt][2] = f32x2_to_fp16x2_rn(p4, p5);
            P_h[nt][3] = f32x2_to_fp16x2_rn(p6, p7);
        }

        p_sum_r0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum_r0, 2);
        p_sum_r0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum_r0, 4);
        p_sum_r1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum_r1, 2);
        p_sum_r1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum_r1, 4);
        l_r0 += p_sum_r0;
        l_r1 += p_sum_r1;
        m_r0 = m_new_r0;
        m_r1 = m_new_r1;

        __syncthreads();  // Ensure V in V_buf is ready

        if constexpr (IS_BF16) {
            uint32_t a_slices[N_TILES][4][2];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                pack_acc_to_a_slices(P_h[nt][0], P_h[nt][1], P_h[nt][2], P_h[nt][3], lane, b1, a_slices[nt]);
            }
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                const int d_col = dt * 16 + tile_c + half_t * 4;
                float tmp[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        int k_row = nt * 16 + ks * 4 + lane_k;
                        uint2 b_frag = *reinterpret_cast<const uint2*>(&V_buf[k_row * STRIDE_D + d_col]);
                        mma_m8n8k4_row_row_f32(
                            tmp, a_slices[nt][ks], reinterpret_cast<const uint32_t*>(&b_frag), tmp);
                    }
                }
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    O_acc[dt][r] += tmp[r] * scale_V;
                }
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t a_slices[4][2];
                pack_acc_to_a_slices(P_h[nt][0], P_h[nt][1], P_h[nt][2], P_h[nt][3], lane, b1, a_slices);
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    const int d_col = dt * 16 + tile_c + half_t * 4;
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        int k_row = nt * 16 + ks * 4 + lane_k;
                        uint2 b_frag = *reinterpret_cast<const uint2*>(&V_buf[k_row * STRIDE_D + d_col]);
                        mma_m8n8k4_row_row_f32(
                            O_acc[dt], a_slices[ks], reinterpret_cast<const uint32_t*>(&b_frag), O_acc[dt]);
                    }
                }
            }
        }
        __syncthreads();
    }

    float inv_l_r0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
    float inv_l_r1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;

    uint16_t* O_ptr = O + static_cast<int64_t>(b) * o_sb + static_cast<int64_t>(h_q) * o_sh;
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        int col0 = dt * 16 + tile_c + b1 * 2;
        int col4 = col0 + 4;
        if (r0 < Sq) {
            uint32_t w0 = IS_BF16
                ? f32x2_to_bf16x2_rn(O_acc[dt][0] * inv_l_r0, O_acc[dt][1] * inv_l_r0)
                : f32x2_to_fp16x2_rn(O_acc[dt][0] * inv_l_r0, O_acc[dt][1] * inv_l_r0);
            uint32_t w4 = IS_BF16
                ? f32x2_to_bf16x2_rn(O_acc[dt][4] * inv_l_r0, O_acc[dt][5] * inv_l_r0)
                : f32x2_to_fp16x2_rn(O_acc[dt][4] * inv_l_r0, O_acc[dt][5] * inv_l_r0);
            *reinterpret_cast<uint32_t*>(O_ptr + static_cast<int64_t>(r0) * o_ss + col0) = w0;
            *reinterpret_cast<uint32_t*>(O_ptr + static_cast<int64_t>(r0) * o_ss + col4) = w4;
        }
        if (r1 < Sq) {
            uint32_t w2 = IS_BF16
                ? f32x2_to_bf16x2_rn(O_acc[dt][2] * inv_l_r1, O_acc[dt][3] * inv_l_r1)
                : f32x2_to_fp16x2_rn(O_acc[dt][2] * inv_l_r1, O_acc[dt][3] * inv_l_r1);
            uint32_t w6 = IS_BF16
                ? f32x2_to_bf16x2_rn(O_acc[dt][6] * inv_l_r1, O_acc[dt][7] * inv_l_r1)
                : f32x2_to_fp16x2_rn(O_acc[dt][6] * inv_l_r1, O_acc[dt][7] * inv_l_r1);
            *reinterpret_cast<uint32_t*>(O_ptr + static_cast<int64_t>(r1) * o_ss + col0) = w2;
            *reinterpret_cast<uint32_t*>(O_ptr + static_cast<int64_t>(r1) * o_ss + col4) = w6;
        }
    }

    if (LSE != nullptr && tile_c == 0 && b1 == 0) {
        float* LSE_ptr = LSE + static_cast<int64_t>(b) * lse_sb + static_cast<int64_t>(h_q) * lse_sh;
        if (r0 < Sq) {
            LSE_ptr[r0] = (l_r0 > 0.0f) ? (m_r0 + log2f(l_r0)) : -INFINITY;
        }
        if (r1 < Sq) {
            LSE_ptr[r1] = (l_r1 > 0.0f) ? (m_r1 + log2f(l_r1)) : -INFINITY;
        }
    }
}

// ============================================================================
// Backward Preprocess: Delta[b, h_q, i] = sum_d O[i, d] * dO[i, d]
// ============================================================================

template <int D, bool IS_BF16>
__global__ void volta_flash_attn_bwd_preprocess_kernel(
    const uint16_t* __restrict__ O,
    const uint16_t* __restrict__ dO,
    float* __restrict__ Delta,
    int H_q,
    int Sq,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int64_t do_sb, int64_t do_sh, int64_t do_ss,
    int64_t delta_sb, int64_t delta_sh
) {
    // 4 warps per CTA, each warp processes 1 row
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= Sq) return;

    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int h_q = bh % H_q;

    const uint16_t* o_row = O + static_cast<int64_t>(b) * o_sb + static_cast<int64_t>(h_q) * o_sh
                              + static_cast<int64_t>(row) * o_ss;
    const uint16_t* do_row = dO + static_cast<int64_t>(b) * do_sb + static_cast<int64_t>(h_q) * do_sh
                                + static_cast<int64_t>(row) * do_ss;

    float sum = 0.0f;
    #pragma unroll
    for (int d = lane * 2; d < D; d += 64) {
        uint32_t ov = *reinterpret_cast<const uint32_t*>(o_row + d);
        uint32_t dov = *reinterpret_cast<const uint32_t*>(do_row + d);
        if constexpr (IS_BF16) {
            float o0 = bf16_to_f32(static_cast<uint16_t>(ov & 0xFFFFu));
            float o1 = bf16_to_f32(static_cast<uint16_t>(ov >> 16));
            float do0 = bf16_to_f32(static_cast<uint16_t>(dov & 0xFFFFu));
            float do1 = bf16_to_f32(static_cast<uint16_t>(dov >> 16));
            sum += o0 * do0 + o1 * do1;
        } else {
            __half2 oh = *reinterpret_cast<const __half2*>(&ov);
            __half2 doh = *reinterpret_cast<const __half2*>(&dov);
            float2 of = __half22float2(oh);
            float2 dof = __half22float2(doh);
            sum += of.x * dof.x + of.y * dof.y;
        }
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }

    if (lane == 0) {
        Delta[static_cast<int64_t>(b) * delta_sb + static_cast<int64_t>(h_q) * delta_sh + row] = sum;
    }
}

// ============================================================================
// Backward dQ Kernel: Br=64, Bc=32, 4 warps (128 threads), SMEM <= 42.5 KB
// ============================================================================

template <int D, bool IS_BF16, bool IS_CAUSAL>
__global__ void __launch_bounds__(128, 2) volta_flash_attn_bwd_dq_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    uint16_t* __restrict__ dQ,
    int B,
    int H_q,
    int H_kv,
    int Sq,
    int Skv,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t do_sb, int64_t do_sh, int64_t do_ss,
    int64_t dq_sb, int64_t dq_sh, int64_t dq_ss,
    int64_t lse_sb, int64_t lse_sh,
    int64_t delta_sb, int64_t delta_sh,
    float softmax_scale
) {
    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr int STRIDE_D = D + 8;
    constexpr int D_TILES = D / 16;
    constexpr int K_STEPS = D / 4;
    constexpr int N_TILES = Bc / 16;  // 2
    constexpr bool SHARED_KV = (D == 128);

    __shared__ uint16_t Q_smem[Br * STRIDE_D];
    __shared__ uint16_t dO_smem[Br * STRIDE_D];
    __shared__ uint16_t K_smem[Bc * STRIDE_D];
    __shared__ uint16_t V_smem[(SHARED_KV ? 1 : Bc) * STRIDE_D];
    __shared__ int smem_emax[4];

    uint16_t* const V_buf = SHARED_KV ? K_smem : V_smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tile_id = (lane >> 2) & 3;
    const int tile_r = (tile_id >> 1) * 8;
    const int tile_c = (tile_id & 1) * 8;
    const int half_t = (lane >> 4) & 1;
    const int b1 = (lane >> 1) & 1;
    const int b0 = lane & 1;
    const int lane_k = lane & 3;

    const int q_blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int h_q = bh % H_q;
    const int group_size = H_q / H_kv;
    const int h_kv = h_q / group_size;

    const int q_start = q_blk * Br;
    const int warp_m = warp_id * 16;
    const int r0 = q_start + warp_m + tile_r + half_t * 4 + b0;
    const int r1 = r0 + 2;

    const uint16_t* Q_ptr = Q + static_cast<int64_t>(b) * q_sb + static_cast<int64_t>(h_q) * q_sh;
    const uint16_t* dO_ptr = dO + static_cast<int64_t>(b) * do_sb + static_cast<int64_t>(h_q) * do_sh;
    const uint16_t* K_ptr = K + static_cast<int64_t>(b) * k_sb + static_cast<int64_t>(h_kv) * k_sh;
    const uint16_t* V_ptr = V + static_cast<int64_t>(b) * v_sb + static_cast<int64_t>(h_kv) * v_sh;

    const float scale_Q = load_tile_gmem_to_smem<Br, D, IS_BF16>(
        Q_ptr, q_ss, Sq, q_start, Q_smem, smem_emax, tid, warp_id, lane);
    const float scale_dO = load_tile_gmem_to_smem<Br, D, IS_BF16>(
        dO_ptr, do_ss, Sq, q_start, dO_smem, smem_emax, tid, warp_id, lane);
    __syncthreads();

    const float* lse_ptr = LSE + static_cast<int64_t>(b) * lse_sb + static_cast<int64_t>(h_q) * lse_sh;
    const float* delta_ptr = Delta + static_cast<int64_t>(b) * delta_sb + static_cast<int64_t>(h_q) * delta_sh;
    const float lse_r0 = (r0 < Sq) ? lse_ptr[r0] : -INFINITY;
    const float lse_r1 = (r1 < Sq) ? lse_ptr[r1] : -INFINITY;
    const float delta_r0 = (r0 < Sq) ? delta_ptr[r0] : 0.0f;
    const float delta_r1 = (r1 < Sq) ? delta_ptr[r1] : 0.0f;

    float dQ_acc[D_TILES][8];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) dQ_acc[dt][r] = 0.0f;
    }

    int num_kv_blocks = (Skv + Bc - 1) / Bc;
    if constexpr (IS_CAUSAL) {
        int max_q_row = min(q_start + Br - 1, Sq - 1);
        int causal_blocks = (max_q_row + Bc) / Bc;
        if (causal_blocks < num_kv_blocks) num_kv_blocks = causal_blocks;
    }

    const float softmax_scale_log2 = softmax_scale * LOG2_E;
    const int q_a_row = warp_m + tile_r + half_t * 4 + lane_k;
    const int kv_b_row_base = tile_c + half_t * 4 + lane_k;

    for (int kv_blk = 0; kv_blk < num_kv_blocks; ++kv_blk) {
        const int kv_start = kv_blk * Bc;

        float scale_K = load_tile_gmem_to_smem<Bc, D, IS_BF16>(
            K_ptr, k_ss, Skv, kv_start, K_smem, smem_emax, tid, warp_id, lane);
        __syncthreads();

        float S[N_TILES][8];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) S[nt][r] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int k_off = ks * 4;
            uint2 a_frag = *reinterpret_cast<const uint2*>(&Q_smem[q_a_row * STRIDE_D + k_off]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint2 b_frag = *reinterpret_cast<const uint2*>(
                    &K_smem[(nt * 16 + kv_b_row_base) * STRIDE_D + k_off]);
                mma_m8n8k4_row_col_f32(
                    S[nt], reinterpret_cast<const uint32_t*>(&a_frag),
                    reinterpret_cast<const uint32_t*>(&b_frag), S[nt]);
            }
        }
        if constexpr (SHARED_KV) {
            __syncthreads();
        }

        float scale_V = load_tile_gmem_to_smem<Bc, D, IS_BF16>(
            V_ptr, v_ss, Skv, kv_start, V_buf, smem_emax, tid, warp_id, lane);
        __syncthreads();

        float dP[N_TILES][8];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) dP[nt][r] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int k_off = ks * 4;
            uint2 a_frag = *reinterpret_cast<const uint2*>(&dO_smem[q_a_row * STRIDE_D + k_off]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint2 b_frag = *reinterpret_cast<const uint2*>(
                    &V_buf[(nt * 16 + kv_b_row_base) * STRIDE_D + k_off]);
                mma_m8n8k4_row_col_f32(
                    dP[nt], reinterpret_cast<const uint32_t*>(&a_frag),
                    reinterpret_cast<const uint32_t*>(&b_frag), dP[nt]);
            }
        }
        if constexpr (SHARED_KV) {
            __syncthreads();
            scale_K = load_tile_gmem_to_smem<Bc, D, IS_BF16>(
                K_ptr, k_ss, Skv, kv_start, K_smem, smem_emax, tid, warp_id, lane);
            __syncthreads();
        }

        const float qk_scale = scale_Q * scale_K * softmax_scale_log2;
        const float dp_scale = scale_dO * scale_V;
        const bool need_mask = (kv_start + Bc > Skv) || (IS_CAUSAL && (kv_start + Bc - 1 > q_start));

        float dS[N_TILES][8];
        float local_max_ds = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int c0 = kv_start + nt * 16 + tile_c + b1 * 2;
            const int c4 = c0 + 4;
            const int col[8] = {c0, c0 + 1, c0, c0 + 1, c4, c4 + 1, c4, c4 + 1};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                bool is_r1 = (r == 2 || r == 3 || r == 6 || r == 7);
                int q_row = is_r1 ? r1 : r0;
                float lse_v = is_r1 ? lse_r1 : lse_r0;
                float delta_v = is_r1 ? delta_r1 : delta_r0;
                bool masked = (q_row >= Sq) || (lse_v == -INFINITY)
                           || (need_mask && (col[r] >= Skv || (IS_CAUSAL && col[r] > q_row)));
                float p = masked ? 0.0f : exp2f(S[nt][r] * qk_scale - lse_v);
                float ds = p * (dP[nt][r] * dp_scale - delta_v);
                dS[nt][r] = ds;
                local_max_ds = fmaxf(local_max_ds, fabsf(ds));
            }
        }

        float ds_scale, ds_inv_scale;
        compute_pow2_scale_warp(local_max_ds, ds_scale, ds_inv_scale);

        uint32_t dS_h[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            dS_h[nt][0] = f32x2_to_fp16x2_rn(dS[nt][0] * ds_inv_scale, dS[nt][1] * ds_inv_scale);
            dS_h[nt][1] = f32x2_to_fp16x2_rn(dS[nt][2] * ds_inv_scale, dS[nt][3] * ds_inv_scale);
            dS_h[nt][2] = f32x2_to_fp16x2_rn(dS[nt][4] * ds_inv_scale, dS[nt][5] * ds_inv_scale);
            dS_h[nt][3] = f32x2_to_fp16x2_rn(dS[nt][6] * ds_inv_scale, dS[nt][7] * ds_inv_scale);
        }

        const float dq_k_scale = ds_scale * scale_K * softmax_scale;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            uint32_t a_slices[4][2];
            pack_acc_to_a_slices(dS_h[nt][0], dS_h[nt][1], dS_h[nt][2], dS_h[nt][3], lane, b1, a_slices);
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                const int d_col = dt * 16 + tile_c + half_t * 4;
                float tmp[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int k_row = nt * 16 + ks * 4 + lane_k;
                    uint2 b_frag = *reinterpret_cast<const uint2*>(&K_smem[k_row * STRIDE_D + d_col]);
                    mma_m8n8k4_row_row_f32(
                        tmp, a_slices[ks], reinterpret_cast<const uint32_t*>(&b_frag), tmp);
                }
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    dQ_acc[dt][r] += tmp[r] * dq_k_scale;
                }
            }
        }
        __syncthreads();
    }

    uint16_t* dQ_ptr = dQ + static_cast<int64_t>(b) * dq_sb + static_cast<int64_t>(h_q) * dq_sh;
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        int col0 = dt * 16 + tile_c + b1 * 2;
        int col4 = col0 + 4;
        if (r0 < Sq) {
            uint32_t w0 = IS_BF16
                ? f32x2_to_bf16x2_rn(dQ_acc[dt][0], dQ_acc[dt][1])
                : f32x2_to_fp16x2_rn(dQ_acc[dt][0], dQ_acc[dt][1]);
            uint32_t w4 = IS_BF16
                ? f32x2_to_bf16x2_rn(dQ_acc[dt][4], dQ_acc[dt][5])
                : f32x2_to_fp16x2_rn(dQ_acc[dt][4], dQ_acc[dt][5]);
            *reinterpret_cast<uint32_t*>(dQ_ptr + static_cast<int64_t>(r0) * dq_ss + col0) = w0;
            *reinterpret_cast<uint32_t*>(dQ_ptr + static_cast<int64_t>(r0) * dq_ss + col4) = w4;
        }
        if (r1 < Sq) {
            uint32_t w2 = IS_BF16
                ? f32x2_to_bf16x2_rn(dQ_acc[dt][2], dQ_acc[dt][3])
                : f32x2_to_fp16x2_rn(dQ_acc[dt][2], dQ_acc[dt][3]);
            uint32_t w6 = IS_BF16
                ? f32x2_to_bf16x2_rn(dQ_acc[dt][6], dQ_acc[dt][7])
                : f32x2_to_fp16x2_rn(dQ_acc[dt][6], dQ_acc[dt][7]);
            *reinterpret_cast<uint32_t*>(dQ_ptr + static_cast<int64_t>(r1) * dq_ss + col0) = w2;
            *reinterpret_cast<uint32_t*>(dQ_ptr + static_cast<int64_t>(r1) * dq_ss + col4) = w6;
        }
    }
}

// ============================================================================
// Backward dK, dV Kernel:
//   - D=64, 96: 4x1 warps (Bc=64, Br=32), SMEM <= 40 KB
//   - D=128:    2x2 warps (Bc=32, Br=32), SMEM <= 35 KB, 0 register spills
//   Loops over GQA group_size = H_q / H_kv inside the CTA (zero atomics).
// ============================================================================

template <int D, bool IS_BF16, bool IS_CAUSAL>
__global__ void __launch_bounds__(128, 2) volta_flash_attn_bwd_dkv_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    uint16_t* __restrict__ dK,
    uint16_t* __restrict__ dV,
    int B,
    int H_q,
    int H_kv,
    int Sq,
    int Skv,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t do_sb, int64_t do_sh, int64_t do_ss,
    int64_t dk_sb, int64_t dk_sh, int64_t dk_ss,
    int64_t dv_sb, int64_t dv_sh, int64_t dv_ss,
    int64_t lse_sb, int64_t lse_sh,
    int64_t delta_sb, int64_t delta_sh,
    float softmax_scale
) {
    constexpr int WARPS_N = (D == 128) ? 2 : 1;
    constexpr int WARPS_M = 4 / WARPS_N;
    constexpr int Bc = WARPS_M * 16;  // 64 for D=64/96, 32 for D=128
    constexpr int Br = 32;
    constexpr int STRIDE_D = D + 8;
    constexpr int D_TILES_PER_WARP = (D / 16) / WARPS_N;
    constexpr int K_STEPS = D / 4;
    constexpr int N_TILES = Br / 16;  // 2

    __shared__ uint16_t K_smem[Bc * STRIDE_D];
    __shared__ uint16_t V_smem[Bc * STRIDE_D];
    __shared__ uint16_t Q_smem[Br * STRIDE_D];
    __shared__ uint16_t dO_smem[Br * STRIDE_D];
    __shared__ float LSE_smem[Br];
    __shared__ float Delta_smem[Br];
    __shared__ int smem_emax[4];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int warp_m_idx = warp_id / WARPS_N;
    const int warp_n_idx = warp_id % WARPS_N;
    const int lane = tid & 31;
    const int tile_id = (lane >> 2) & 3;
    const int tile_r = (tile_id >> 1) * 8;
    const int tile_c = (tile_id & 1) * 8;
    const int half_t = (lane >> 4) & 1;
    const int b1 = (lane >> 1) & 1;
    const int b0 = lane & 1;
    const int lane_k = lane & 3;

    const int kv_blk = blockIdx.x;
    const int bh_kv = blockIdx.y;
    const int b = bh_kv / H_kv;
    const int h_kv = bh_kv % H_kv;
    const int group_size = H_q / H_kv;

    const int kv_start = kv_blk * Bc;
    const int warp_m = warp_m_idx * 16;
    const int k_r0 = kv_start + warp_m + tile_r + half_t * 4 + b0;
    const int k_r1 = k_r0 + 2;

    const uint16_t* K_ptr = K + static_cast<int64_t>(b) * k_sb + static_cast<int64_t>(h_kv) * k_sh;
    const uint16_t* V_ptr = V + static_cast<int64_t>(b) * v_sb + static_cast<int64_t>(h_kv) * v_sh;

    const float scale_K = load_tile_gmem_to_smem<Bc, D, IS_BF16>(
        K_ptr, k_ss, Skv, kv_start, K_smem, smem_emax, tid, warp_id, lane);
    const float scale_V = load_tile_gmem_to_smem<Bc, D, IS_BF16>(
        V_ptr, v_ss, Skv, kv_start, V_smem, smem_emax, tid, warp_id, lane);
    __syncthreads();

    float dK_acc[D_TILES_PER_WARP][8];
    float dV_acc[D_TILES_PER_WARP][8];
    #pragma unroll
    for (int dt = 0; dt < D_TILES_PER_WARP; ++dt) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            dK_acc[dt][r] = 0.0f;
            dV_acc[dt][r] = 0.0f;
        }
    }

    const int num_q_blocks = (Sq + Br - 1) / Br;
    int q_blk_start = 0;
    if constexpr (IS_CAUSAL) {
        q_blk_start = kv_start / Br;
        if (q_blk_start >= num_q_blocks) q_blk_start = num_q_blocks;
    }

    const float softmax_scale_log2 = softmax_scale * LOG2_E;
    const int kv_a_row = warp_m + tile_r + half_t * 4 + lane_k;
    const int q_b_row_base = tile_c + half_t * 4 + lane_k;
    const int d_tile_offset = warp_n_idx * D_TILES_PER_WARP;

    for (int g = 0; g < group_size; ++g) {
        const int h_q = h_kv * group_size + g;
        const uint16_t* Q_ptr = Q + static_cast<int64_t>(b) * q_sb + static_cast<int64_t>(h_q) * q_sh;
        const uint16_t* dO_ptr = dO + static_cast<int64_t>(b) * do_sb + static_cast<int64_t>(h_q) * do_sh;
        const float* lse_ptr = LSE + static_cast<int64_t>(b) * lse_sb + static_cast<int64_t>(h_q) * lse_sh;
        const float* delta_ptr = Delta + static_cast<int64_t>(b) * delta_sb + static_cast<int64_t>(h_q) * delta_sh;

        for (int q_blk = q_blk_start; q_blk < num_q_blocks; ++q_blk) {
            const int q_start = q_blk * Br;

            const float scale_Q = load_tile_gmem_to_smem<Br, D, IS_BF16>(
                Q_ptr, q_ss, Sq, q_start, Q_smem, smem_emax, tid, warp_id, lane);
            const float scale_dO = load_tile_gmem_to_smem<Br, D, IS_BF16>(
                dO_ptr, do_ss, Sq, q_start, dO_smem, smem_emax, tid, warp_id, lane);
            if (tid < Br) {
                int gr = q_start + tid;
                LSE_smem[tid] = (gr < Sq) ? lse_ptr[gr] : -INFINITY;
                Delta_smem[tid] = (gr < Sq) ? delta_ptr[gr] : 0.0f;
            }
            __syncthreads();

            float S_T[N_TILES][8];
            float dP_T[N_TILES][8];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    S_T[nt][r] = 0.0f;
                    dP_T[nt][r] = 0.0f;
                }
            }

            #pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                int k_off = ks * 4;
                uint2 ka_frag = *reinterpret_cast<const uint2*>(&K_smem[kv_a_row * STRIDE_D + k_off]);
                uint2 va_frag = *reinterpret_cast<const uint2*>(&V_smem[kv_a_row * STRIDE_D + k_off]);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int qb_row = nt * 16 + q_b_row_base;
                    uint2 qb_frag = *reinterpret_cast<const uint2*>(&Q_smem[qb_row * STRIDE_D + k_off]);
                    uint2 dob_frag = *reinterpret_cast<const uint2*>(&dO_smem[qb_row * STRIDE_D + k_off]);
                    mma_m8n8k4_row_col_f32(
                        S_T[nt], reinterpret_cast<const uint32_t*>(&ka_frag),
                        reinterpret_cast<const uint32_t*>(&qb_frag), S_T[nt]);
                    mma_m8n8k4_row_col_f32(
                        dP_T[nt], reinterpret_cast<const uint32_t*>(&va_frag),
                        reinterpret_cast<const uint32_t*>(&dob_frag), dP_T[nt]);
                }
            }

            const float qk_scale = scale_K * scale_Q * softmax_scale_log2;
            const float dp_scale = scale_V * scale_dO;
            const bool need_mask = (kv_start + Bc > Skv) || (q_start + Br > Sq) || (IS_CAUSAL && (kv_start + Bc - 1 > q_start));

            uint32_t P_h[N_TILES][4];
            float dS_T[N_TILES][8];
            float local_max_ds = 0.0f;

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int q0 = nt * 16 + tile_c + b1 * 2;
                const int q4 = q0 + 4;
                const int q_local[8] = {q0, q0 + 1, q0, q0 + 1, q4, q4 + 1, q4, q4 + 1};
                float p_vals[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    bool is_r1 = (r == 2 || r == 3 || r == 6 || r == 7);
                    int k_row = is_r1 ? k_r1 : k_r0;
                    int ql = q_local[r];
                    int q_row = q_start + ql;
                    float lse_v = LSE_smem[ql];
                    float delta_v = Delta_smem[ql];
                    bool masked = (k_row >= Skv) || (lse_v == -INFINITY)
                               || (need_mask && (q_row >= Sq || (IS_CAUSAL && k_row > q_row)));
                    float p = masked ? 0.0f : exp2f(S_T[nt][r] * qk_scale - lse_v);
                    p_vals[r] = p;
                    float ds = p * (dP_T[nt][r] * dp_scale - delta_v);
                    dS_T[nt][r] = ds;
                    local_max_ds = fmaxf(local_max_ds, fabsf(ds));
                }
                P_h[nt][0] = f32x2_to_fp16x2_rn(p_vals[0], p_vals[1]);
                P_h[nt][1] = f32x2_to_fp16x2_rn(p_vals[2], p_vals[3]);
                P_h[nt][2] = f32x2_to_fp16x2_rn(p_vals[4], p_vals[5]);
                P_h[nt][3] = f32x2_to_fp16x2_rn(p_vals[6], p_vals[7]);
            }

            float ds_scale, ds_inv_scale;
            compute_pow2_scale_warp(local_max_ds, ds_scale, ds_inv_scale);

            uint32_t dS_h[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                dS_h[nt][0] = f32x2_to_fp16x2_rn(dS_T[nt][0] * ds_inv_scale, dS_T[nt][1] * ds_inv_scale);
                dS_h[nt][1] = f32x2_to_fp16x2_rn(dS_T[nt][2] * ds_inv_scale, dS_T[nt][3] * ds_inv_scale);
                dS_h[nt][2] = f32x2_to_fp16x2_rn(dS_T[nt][4] * ds_inv_scale, dS_T[nt][5] * ds_inv_scale);
                dS_h[nt][3] = f32x2_to_fp16x2_rn(dS_T[nt][6] * ds_inv_scale, dS_T[nt][7] * ds_inv_scale);
            }

            const float dk_q_scale = ds_scale * scale_Q * softmax_scale;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t p_slices[4][2];
                uint32_t ds_slices[4][2];
                pack_acc_to_a_slices(P_h[nt][0], P_h[nt][1], P_h[nt][2], P_h[nt][3], lane, b1, p_slices);
                pack_acc_to_a_slices(dS_h[nt][0], dS_h[nt][1], dS_h[nt][2], dS_h[nt][3], lane, b1, ds_slices);

                #pragma unroll
                for (int dt = 0; dt < D_TILES_PER_WARP; ++dt) {
                    const int d_col = (d_tile_offset + dt) * 16 + tile_c + half_t * 4;
                    float tmp_v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    float tmp_k[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        int q_row = nt * 16 + ks * 4 + lane_k;
                        uint2 dob_frag = *reinterpret_cast<const uint2*>(&dO_smem[q_row * STRIDE_D + d_col]);
                        uint2 qb_frag = *reinterpret_cast<const uint2*>(&Q_smem[q_row * STRIDE_D + d_col]);
                        mma_m8n8k4_row_row_f32(
                            tmp_v, p_slices[ks], reinterpret_cast<const uint32_t*>(&dob_frag), tmp_v);
                        mma_m8n8k4_row_row_f32(
                            tmp_k, ds_slices[ks], reinterpret_cast<const uint32_t*>(&qb_frag), tmp_k);
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        dV_acc[dt][r] += tmp_v[r] * scale_dO;
                        dK_acc[dt][r] += tmp_k[r] * dk_q_scale;
                    }
                }
            }
            __syncthreads();
        }
    }

    uint16_t* dK_ptr = dK + static_cast<int64_t>(b) * dk_sb + static_cast<int64_t>(h_kv) * dk_sh;
    uint16_t* dV_ptr = dV + static_cast<int64_t>(b) * dv_sb + static_cast<int64_t>(h_kv) * dv_sh;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_PER_WARP; ++dt) {
        int col0 = (d_tile_offset + dt) * 16 + tile_c + b1 * 2;
        int col4 = col0 + 4;
        if (k_r0 < Skv) {
            uint32_t wk0 = IS_BF16
                ? f32x2_to_bf16x2_rn(dK_acc[dt][0], dK_acc[dt][1])
                : f32x2_to_fp16x2_rn(dK_acc[dt][0], dK_acc[dt][1]);
            uint32_t wk4 = IS_BF16
                ? f32x2_to_bf16x2_rn(dK_acc[dt][4], dK_acc[dt][5])
                : f32x2_to_fp16x2_rn(dK_acc[dt][4], dK_acc[dt][5]);
            uint32_t wv0 = IS_BF16
                ? f32x2_to_bf16x2_rn(dV_acc[dt][0], dV_acc[dt][1])
                : f32x2_to_fp16x2_rn(dV_acc[dt][0], dV_acc[dt][1]);
            uint32_t wv4 = IS_BF16
                ? f32x2_to_bf16x2_rn(dV_acc[dt][4], dV_acc[dt][5])
                : f32x2_to_fp16x2_rn(dV_acc[dt][4], dV_acc[dt][5]);
            *reinterpret_cast<uint32_t*>(dK_ptr + static_cast<int64_t>(k_r0) * dk_ss + col0) = wk0;
            *reinterpret_cast<uint32_t*>(dK_ptr + static_cast<int64_t>(k_r0) * dk_ss + col4) = wk4;
            *reinterpret_cast<uint32_t*>(dV_ptr + static_cast<int64_t>(k_r0) * dv_ss + col0) = wv0;
            *reinterpret_cast<uint32_t*>(dV_ptr + static_cast<int64_t>(k_r0) * dv_ss + col4) = wv4;
        }
        if (k_r1 < Skv) {
            uint32_t wk2 = IS_BF16
                ? f32x2_to_bf16x2_rn(dK_acc[dt][2], dK_acc[dt][3])
                : f32x2_to_fp16x2_rn(dK_acc[dt][2], dK_acc[dt][3]);
            uint32_t wk6 = IS_BF16
                ? f32x2_to_bf16x2_rn(dK_acc[dt][6], dK_acc[dt][7])
                : f32x2_to_fp16x2_rn(dK_acc[dt][6], dK_acc[dt][7]);
            uint32_t wv2 = IS_BF16
                ? f32x2_to_bf16x2_rn(dV_acc[dt][2], dV_acc[dt][3])
                : f32x2_to_fp16x2_rn(dV_acc[dt][2], dV_acc[dt][3]);
            uint32_t wv6 = IS_BF16
                ? f32x2_to_bf16x2_rn(dV_acc[dt][6], dV_acc[dt][7])
                : f32x2_to_fp16x2_rn(dV_acc[dt][6], dV_acc[dt][7]);
            *reinterpret_cast<uint32_t*>(dK_ptr + static_cast<int64_t>(k_r1) * dk_ss + col0) = wk2;
            *reinterpret_cast<uint32_t*>(dK_ptr + static_cast<int64_t>(k_r1) * dk_ss + col4) = wk6;
            *reinterpret_cast<uint32_t*>(dV_ptr + static_cast<int64_t>(k_r1) * dv_ss + col0) = wv2;
            *reinterpret_cast<uint32_t*>(dV_ptr + static_cast<int64_t>(k_r1) * dv_ss + col4) = wv6;
        }
    }
}

template <int D, bool IS_BF16, bool IS_CAUSAL>
void dispatch_fwd_typed(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    uint16_t* O, float* LSE,
    int B, int H_q, int H_kv, int Sq, int Skv,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int64_t lse_sb, int64_t lse_sh,
    float softmax_scale, cudaStream_t stream
) {
    dim3 grid((Sq + 63) / 64, B * H_q);
    dim3 block(128);
    volta_flash_attn_fwd_kernel<D, IS_BF16, IS_CAUSAL><<<grid, block, 0, stream>>>(
        Q, K, V, O, LSE, B, H_q, H_kv, Sq, Skv,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
        o_sb, o_sh, o_ss, lse_sb, lse_sh, softmax_scale * LOG2_E);
}

template <int D, bool IS_BF16, bool IS_CAUSAL>
void dispatch_bwd_typed(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    const uint16_t* O, const uint16_t* dO,
    const float* LSE, float* Delta,
    uint16_t* dQ, uint16_t* dK, uint16_t* dV,
    int B, int H_q, int H_kv, int Sq, int Skv,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int64_t do_sb, int64_t do_sh, int64_t do_ss,
    int64_t dq_sb, int64_t dq_sh, int64_t dq_ss,
    int64_t dk_sb, int64_t dk_sh, int64_t dk_ss,
    int64_t dv_sb, int64_t dv_sh, int64_t dv_ss,
    int64_t lse_sb, int64_t lse_sh,
    int64_t delta_sb, int64_t delta_sh,
    float softmax_scale, cudaStream_t stream
) {
    dim3 pre_grid((Sq + 3) / 4, B * H_q);
    volta_flash_attn_bwd_preprocess_kernel<D, IS_BF16><<<pre_grid, 128, 0, stream>>>(
        O, dO, Delta, H_q, Sq,
        o_sb, o_sh, o_ss, do_sb, do_sh, do_ss, delta_sb, delta_sh);

    dim3 dq_grid((Sq + 63) / 64, B * H_q);
    volta_flash_attn_bwd_dq_kernel<D, IS_BF16, IS_CAUSAL><<<dq_grid, 128, 0, stream>>>(
        Q, K, V, dO, LSE, Delta, dQ, B, H_q, H_kv, Sq, Skv,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
        do_sb, do_sh, do_ss, dq_sb, dq_sh, dq_ss,
        lse_sb, lse_sh, delta_sb, delta_sh, softmax_scale);

    constexpr int Bc_dkv = (D == 128) ? 32 : 64;
    dim3 dkv_grid((Skv + Bc_dkv - 1) / Bc_dkv, B * H_kv);
    volta_flash_attn_bwd_dkv_kernel<D, IS_BF16, IS_CAUSAL><<<dkv_grid, 128, 0, stream>>>(
        Q, K, V, dO, LSE, Delta, dK, dV, B, H_q, H_kv, Sq, Skv,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
        do_sb, do_sh, do_ss, dk_sb, dk_sh, dk_ss, dv_sb, dv_sh, dv_ss,
        lse_sb, lse_sh, delta_sb, delta_sh, softmax_scale);
}

}  // namespace

void launch_volta_flash_attn_fwd_raw(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    uint16_t* O, float* LSE,
    int B, int H_q, int H_kv, int Sq, int Skv, int D,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int64_t lse_sb, int64_t lse_sh,
    float softmax_scale, bool is_bf16, bool is_causal, cudaStream_t stream
) {
    #define DISPATCH_FWD(DIM, BF16, CAUSAL) \
        dispatch_fwd_typed<DIM, BF16, CAUSAL>( \
            Q, K, V, O, LSE, B, H_q, H_kv, Sq, Skv, \
            q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, \
            o_sb, o_sh, o_ss, lse_sb, lse_sh, softmax_scale, stream)

    if (D == 64) {
        if (is_bf16) {
            if (is_causal) DISPATCH_FWD(64, true, true);
            else           DISPATCH_FWD(64, true, false);
        } else {
            if (is_causal) DISPATCH_FWD(64, false, true);
            else           DISPATCH_FWD(64, false, false);
        }
    } else if (D == 96) {
        if (is_bf16) {
            if (is_causal) DISPATCH_FWD(96, true, true);
            else           DISPATCH_FWD(96, true, false);
        } else {
            if (is_causal) DISPATCH_FWD(96, false, true);
            else           DISPATCH_FWD(96, false, false);
        }
    } else if (D == 128) {
        if (is_bf16) {
            if (is_causal) DISPATCH_FWD(128, true, true);
            else           DISPATCH_FWD(128, true, false);
        } else {
            if (is_causal) DISPATCH_FWD(128, false, true);
            else           DISPATCH_FWD(128, false, false);
        }
    }
    #undef DISPATCH_FWD
}

void launch_volta_flash_attn_bwd_raw(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    const uint16_t* O, const uint16_t* dO,
    const float* LSE, float* Delta,
    uint16_t* dQ, uint16_t* dK, uint16_t* dV,
    int B, int H_q, int H_kv, int Sq, int Skv, int D,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int64_t do_sb, int64_t do_sh, int64_t do_ss,
    int64_t dq_sb, int64_t dq_sh, int64_t dq_ss,
    int64_t dk_sb, int64_t dk_sh, int64_t dk_ss,
    int64_t dv_sb, int64_t dv_sh, int64_t dv_ss,
    int64_t lse_sb, int64_t lse_sh,
    int64_t delta_sb, int64_t delta_sh,
    float softmax_scale, bool is_bf16, bool is_causal, cudaStream_t stream
) {
    #define DISPATCH_BWD(DIM, BF16, CAUSAL) \
        dispatch_bwd_typed<DIM, BF16, CAUSAL>( \
            Q, K, V, O, dO, LSE, Delta, dQ, dK, dV, \
            B, H_q, H_kv, Sq, Skv, \
            q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, \
            o_sb, o_sh, o_ss, do_sb, do_sh, do_ss, \
            dq_sb, dq_sh, dq_ss, dk_sb, dk_sh, dk_ss, dv_sb, dv_sh, dv_ss, \
            lse_sb, lse_sh, delta_sb, delta_sh, softmax_scale, stream)

    if (D == 64) {
        if (is_bf16) {
            if (is_causal) DISPATCH_BWD(64, true, true);
            else           DISPATCH_BWD(64, true, false);
        } else {
            if (is_causal) DISPATCH_BWD(64, false, true);
            else           DISPATCH_BWD(64, false, false);
        }
    } else if (D == 96) {
        if (is_bf16) {
            if (is_causal) DISPATCH_BWD(96, true, true);
            else           DISPATCH_BWD(96, true, false);
        } else {
            if (is_causal) DISPATCH_BWD(96, false, true);
            else           DISPATCH_BWD(96, false, false);
        }
    } else if (D == 128) {
        if (is_bf16) {
            if (is_causal) DISPATCH_BWD(128, true, true);
            else           DISPATCH_BWD(128, true, false);
        } else {
            if (is_causal) DISPATCH_BWD(128, false, true);
            else           DISPATCH_BWD(128, false, false);
        }
    }
    #undef DISPATCH_BWD
}

}  // namespace volta_native
