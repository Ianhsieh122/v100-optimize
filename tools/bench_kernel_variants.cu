#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>

#include "../csrc/common/volta_mma.cuh"
#include "../csrc/common/volta_alu_unpack.cuh"

using namespace volta_native;

__device__ __forceinline__ int fast_max_exp_u32(uint32_t bf16x2) {
    uint32_t e0 = (bf16x2 >> 7) & 0xFFu;
    uint32_t e1 = (bf16x2 >> 23) & 0xFFu;
    e0 = (e0 < 255u) ? e0 : 0u;
    e1 = (e1 < 255u) ? e1 : 0u;
    return static_cast<int>(max(e0, e1));
}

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

// 8-op 2-element BF16 -> shifted FP16 (zero branches, zero ISETP, zero BSSY)
__device__ __forceinline__ uint32_t bf16x2_fast_shift(uint32_t x2, uint32_t sh2) {
    uint32_t m = (x2 & 0x7FFF7FFFu) | 0x80008000u;
    uint32_t d = m - sh2;
    uint32_t v = (d - 0x00800080u) & 0x80008000u;
    uint32_t mask_lo = v - (v >> 15);
    return (x2 & v) | (((d << 3) & 0x7FF87FF8u) & mask_lo);
}

__device__ __forceinline__ uint4 convert_u4_fast(uint4 raw, uint32_t sh2) {
    uint4 out;
    out.x = bf16x2_fast_shift(raw.x, sh2);
    out.y = bf16x2_fast_shift(raw.y, sh2);
    out.z = bf16x2_fast_shift(raw.z, sh2);
    out.w = bf16x2_fast_shift(raw.w, sh2);
    return out;
}

__device__ __forceinline__ int swizzle_c4(int row, int c4) {
    return c4 ^ ((row >> 1) & 3) ^ ((row & 8) >> 2);
}

// 128x128x32, 2 CTAs/SM, 0 spills!
__global__ void __launch_bounds__(256, 2) vbf16_128x128x32_2cta_opt(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    const uint32_t* __restrict__ shift2_A,
    const uint32_t* __restrict__ shift2_B,
    const float* __restrict__ scale_A,
    const float* __restrict__ scale_B,
    uint16_t* __restrict__ C,
    int M, int N, int K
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
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;

    int tile_id = (lane >> 2) & 3;
    int tile_r = (tile_id >> 1) * 8;
    int tile_c = (tile_id & 1) * 8;
    int half_t = (lane >> 4) & 1;
    int a_row_local = tile_r + half_t * 4 + (lane & 3);
    int b_col_local = tile_c + half_t * 4 + (lane & 3);

    __shared__ uint16_t smem_A[2][A_ELEMS];
    __shared__ uint16_t smem_B[2][B_ELEMS];
    __shared__ uint32_t smem_shA[BM];
    __shared__ uint32_t smem_shB[BN];

    if (tid < BM) smem_shA[tid] = shift2_A[m_base + tid];
    if (tid < BN) smem_shB[tid] = shift2_B[n_base + tid];
    __syncthreads();

    int load_r0 = (tid >> 2);
    int load_c4 = (tid & 3);

    const uint16_t* gA_base = A + static_cast<int64_t>(m_base + load_r0) * K + load_c4 * 8;
    const uint16_t* gB_base = B + static_cast<int64_t>(n_base + load_r0) * K + load_c4 * 8;

    float C_acc[2][4][8];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                C_acc[wm][wn][r] = 0.0f;

    {
        int64_t r64 = static_cast<int64_t>(64) * K;
        uint4 a0 = *reinterpret_cast<const uint4*>(gA_base);
        uint4 a1 = *reinterpret_cast<const uint4*>(gA_base + r64);
        uint4 b0 = *reinterpret_cast<const uint4*>(gB_base);
        uint4 b1 = *reinterpret_cast<const uint4*>(gB_base + r64);
        int o0 = load_r0 * 32 + swizzle_c4(load_r0, load_c4) * 8;
        int o1 = (load_r0 + 64) * 32 + swizzle_c4(load_r0 + 64, load_c4) * 8;
        *reinterpret_cast<uint4*>(&smem_A[0][o0]) = convert_u4_fast(a0, smem_shA[load_r0]);
        *reinterpret_cast<uint4*>(&smem_A[0][o1]) = convert_u4_fast(a1, smem_shA[load_r0 + 64]);
        *reinterpret_cast<uint4*>(&smem_B[0][o0]) = convert_u4_fast(b0, smem_shB[load_r0]);
        *reinterpret_cast<uint4*>(&smem_B[0][o1]) = convert_u4_fast(b1, smem_shB[load_r0 + 64]);
    }
    __syncthreads();

    int num_k = K >> 5;
    int stage = 0;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = stage;
        int nxt = stage ^ 1;

        uint4 pre_a0, pre_a1, pre_b0, pre_b1;
        if (kt + 1 < num_k) {
            int64_t ko = static_cast<int64_t>(kt + 1) * BK;
            int64_t r64 = static_cast<int64_t>(64) * K;
            pre_a0 = *reinterpret_cast<const uint4*>(gA_base + ko);
            pre_a1 = *reinterpret_cast<const uint4*>(gA_base + r64 + ko);
            pre_b0 = *reinterpret_cast<const uint4*>(gB_base + ko);
            pre_b1 = *reinterpret_cast<const uint4*>(gB_base + r64 + ko);
        }

        // Loop without forced unroll to keep registers <= 128 (0 spills!)
        #pragma unroll 1
        for (int c4 = 0; c4 < 4; ++c4) {
            int ar0 = warp_m * 32 + a_row_local;
            int ar1 = ar0 + 16;
            int bc0 = warp_n * 64 + b_col_local;
            uint4 fa = *reinterpret_cast<const uint4*>(&smem_A[cur][ar0 * 32 + swizzle_c4(ar0, c4) * 8]);
            uint4 fb0 = *reinterpret_cast<const uint4*>(&smem_B[cur][bc0 * 32 + swizzle_c4(bc0, c4) * 8]);
            uint4 fb1 = *reinterpret_cast<const uint4*>(&smem_B[cur][(bc0 + 16) * 32 + swizzle_c4(bc0 + 16, c4) * 8]);

            uint32_t ap0[2] = {fa.x, fa.y}, ap1[2] = {fa.z, fa.w};
            uint32_t b0p0[2] = {fb0.x, fb0.y}, b1p0[2] = {fb1.x, fb1.y};
            uint32_t b0p1[2] = {fb0.z, fb0.w}, b1p1[2] = {fb1.z, fb1.w};
            mma_m8n8k4_row_col_f32(C_acc[0][0], ap0, b0p0, C_acc[0][0]);
            mma_m8n8k4_row_col_f32(C_acc[0][1], ap0, b1p0, C_acc[0][1]);
            mma_m8n8k4_row_col_f32(C_acc[0][0], ap1, b0p1, C_acc[0][0]);
            mma_m8n8k4_row_col_f32(C_acc[0][1], ap1, b1p1, C_acc[0][1]);

            fa = *reinterpret_cast<const uint4*>(&smem_A[cur][ar1 * 32 + swizzle_c4(ar1, c4) * 8]);
            ap0[0] = fa.x; ap0[1] = fa.y; ap1[0] = fa.z; ap1[1] = fa.w;
            mma_m8n8k4_row_col_f32(C_acc[1][0], ap0, b0p0, C_acc[1][0]);
            mma_m8n8k4_row_col_f32(C_acc[1][1], ap0, b1p0, C_acc[1][1]);
            mma_m8n8k4_row_col_f32(C_acc[1][0], ap1, b0p1, C_acc[1][0]);
            mma_m8n8k4_row_col_f32(C_acc[1][1], ap1, b1p1, C_acc[1][1]);

            fb0 = *reinterpret_cast<const uint4*>(&smem_B[cur][(bc0 + 32) * 32 + swizzle_c4(bc0 + 32, c4) * 8]);
            fb1 = *reinterpret_cast<const uint4*>(&smem_B[cur][(bc0 + 48) * 32 + swizzle_c4(bc0 + 48, c4) * 8]);
            b0p0[0] = fb0.x; b0p0[1] = fb0.y; b1p0[0] = fb1.x; b1p0[1] = fb1.y;
            b0p1[0] = fb0.z; b0p1[1] = fb0.w; b1p1[0] = fb1.z; b1p1[1] = fb1.w;
            mma_m8n8k4_row_col_f32(C_acc[1][2], ap0, b0p0, C_acc[1][2]);
            mma_m8n8k4_row_col_f32(C_acc[1][3], ap0, b1p0, C_acc[1][3]);
            mma_m8n8k4_row_col_f32(C_acc[1][2], ap1, b0p1, C_acc[1][2]);
            mma_m8n8k4_row_col_f32(C_acc[1][3], ap1, b1p1, C_acc[1][3]);

            fa = *reinterpret_cast<const uint4*>(&smem_A[cur][ar0 * 32 + swizzle_c4(ar0, c4) * 8]);
            ap0[0] = fa.x; ap0[1] = fa.y; ap1[0] = fa.z; ap1[1] = fa.w;
            mma_m8n8k4_row_col_f32(C_acc[0][2], ap0, b0p0, C_acc[0][2]);
            mma_m8n8k4_row_col_f32(C_acc[0][3], ap0, b1p0, C_acc[0][3]);
            mma_m8n8k4_row_col_f32(C_acc[0][2], ap1, b0p1, C_acc[0][2]);
            mma_m8n8k4_row_col_f32(C_acc[0][3], ap1, b1p1, C_acc[0][3]);
        }

        if (kt + 1 < num_k) {
            int o0 = load_r0 * 32 + swizzle_c4(load_r0, load_c4) * 8;
            int o1 = (load_r0 + 64) * 32 + swizzle_c4(load_r0 + 64, load_c4) * 8;
            *reinterpret_cast<uint4*>(&smem_A[nxt][o0]) = convert_u4_fast(pre_a0, smem_shA[load_r0]);
            *reinterpret_cast<uint4*>(&smem_A[nxt][o1]) = convert_u4_fast(pre_a1, smem_shA[load_r0 + 64]);
            *reinterpret_cast<uint4*>(&smem_B[nxt][o0]) = convert_u4_fast(pre_b0, smem_shB[load_r0]);
            *reinterpret_cast<uint4*>(&smem_B[nxt][o1]) = convert_u4_fast(pre_b1, smem_shB[load_r0 + 64]);
            __syncthreads();
            stage = nxt;
        }
    }

    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        int r0 = m_base + warp_m * 32 + wm * 16 + tile_r + half_t * 4 + (lane & 1);
        float sa0 = scale_A[r0];
        float sa2 = scale_A[r0 + 2];
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            int c0 = n_base + warp_n * 64 + wn * 16 + tile_c + (lane & 2);
            float sb0 = scale_B[c0], sb1 = scale_B[c0 + 1];
            float sb4 = scale_B[c0 + 4], sb5 = scale_B[c0 + 5];
            *reinterpret_cast<uint32_t*>(C + r0 * N + c0)         = f32x2_to_bf16x2_rn((C_acc[wm][wn][0] * sa0) * sb0, (C_acc[wm][wn][1] * sa0) * sb1);
            *reinterpret_cast<uint32_t*>(C + r0 * N + c0 + 4)     = f32x2_to_bf16x2_rn((C_acc[wm][wn][4] * sa0) * sb4, (C_acc[wm][wn][5] * sa0) * sb5);
            *reinterpret_cast<uint32_t*>(C + (r0 + 2) * N + c0)   = f32x2_to_bf16x2_rn((C_acc[wm][wn][2] * sa2) * sb0, (C_acc[wm][wn][3] * sa2) * sb1);
            *reinterpret_cast<uint32_t*>(C + (r0 + 2) * N + c0+4) = f32x2_to_bf16x2_rn((C_acc[wm][wn][6] * sa2) * sb4, (C_acc[wm][wn][7] * sa2) * sb5);
        }
    }
}

int main() {
    for (int M : {4096, 8192}) {
        int N = M, K = M;
        uint16_t *A, *B, *C;
        uint32_t *shA, *shB;
        float *scA, *scB;
        cudaMalloc(&A, size_t(M)*K*2);
        cudaMalloc(&B, size_t(N)*K*2);
        cudaMalloc(&C, size_t(M)*N*2);
        cudaMalloc(&shA, M * 4); cudaMalloc(&shB, N * 4);
        cudaMalloc(&scA, M * 4); cudaMalloc(&scB, N * 4);
        cudaMemset(A, 0x3F, size_t(M)*K*2);
        cudaMemset(B, 0x3F, size_t(N)*K*2);

        dim3 grid(N / 128, M / 128);
        auto run_once = [&]() {
            compute_bf16_row_scales_k_contig<<<(M + 7) / 8, 256>>>(A, M, K, K, shA, scA);
            compute_bf16_row_scales_k_contig<<<(N + 7) / 8, 256>>>(B, N, K, K, shB, scB);
            vbf16_128x128x32_2cta_opt<<<grid, 256>>>(A, B, shA, shB, scA, scB, C, M, N, K);
        };

        cudaEvent_t s, e;
        cudaEventCreate(&s); cudaEventCreate(&e);
        float ms = 0;

        for (int i = 0; i < 5; ++i) run_once();
        cudaDeviceSynchronize();
        cudaEventRecord(s);
        for (int i = 0; i < 30; ++i) run_once();
        cudaEventRecord(e); cudaEventSynchronize(e);
        cudaEventElapsedTime(&ms, s, e); ms /= 30.0f;
        printf("VBF16 128x128x32 2CTA OPT %d^3 NT: %.3f ms -> %.2f TFLOPS\n",
               M, ms, (2.0 * M * N * K) / (ms * 1e-3) / 1e12);

        cudaFree(A); cudaFree(B); cudaFree(C);
        cudaFree(shA); cudaFree(shB); cudaFree(scA); cudaFree(scB);
    }
    return 0;
}
