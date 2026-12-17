#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <array>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

#include "device_guard.cuh"

namespace volta_native {

namespace {

// Per-(device, stream) persistent scratch workspace pool:
// - Eliminates per-call at::empty overhead on steady streams
// - 100% multi-stream race-free (separate buffer per cudaStream_t)
// - Falls back to stream-captured temporary allocation during CUDA graph capture
struct StreamScratchEntry {
    int dev_idx = -1;
    uintptr_t stream_id = 0;
    at::Tensor buf;
};

std::mutex g_scratch_mutex;
std::vector<StreamScratchEntry> g_scratch_entries;

void* get_scratch_workspace(
    int dev_idx, cudaStream_t stream, int64_t bytes,
    const at::TensorOptions& opts, at::Tensor& capture_guard
) {
    if (bytes <= 0) return nullptr;
    int64_t aligned_bytes = (bytes + 255) & ~int64_t(255);
    if (dev_idx < 0 || dev_idx >= 32 || at::cuda::currentStreamCaptureStatus() != at::cuda::CaptureStatus::None) {
        capture_guard = at::empty({aligned_bytes}, opts.dtype(at::kByte));
        return capture_guard.data_ptr();
    }
    uintptr_t sid = reinterpret_cast<uintptr_t>(stream);
    std::lock_guard<std::mutex> lock(g_scratch_mutex);
    for (auto& e : g_scratch_entries) {
        if (e.dev_idx == dev_idx && e.stream_id == sid) {
            if (!e.buf.defined() || e.buf.numel() < aligned_bytes) {
                int64_t alloc_bytes = std::max(aligned_bytes, int64_t(1 << 20));
                e.buf = at::empty({alloc_bytes}, opts.dtype(at::kByte));
            }
            return e.buf.data_ptr();
        }
    }
    int64_t alloc_bytes = std::max(aligned_bytes, int64_t(1 << 20));
    at::Tensor buf = at::empty({alloc_bytes}, opts.dtype(at::kByte));
    void* ptr = buf.data_ptr();
    g_scratch_entries.push_back(StreamScratchEntry{dev_idx, sid, std::move(buf)});
    return ptr;
}

// Version-safe, alias-proof BF16 weight-scale LRU cache (keyed by storage weak_ptr + version + layout + stream).
struct Bf16ScaleCacheEntry {
    int dev_idx;
    uintptr_t stream_id;
    const void* data_ptr;
    int N;
    int K;
    int64_t sbk;
    int64_t sbn;
    bool is_nn;
    c10::weak_intrusive_ptr<c10::StorageImpl> storage_ref;
    uint32_t version;
    uint64_t last_use;
    at::Tensor shB;
    at::Tensor scB;
};

constexpr size_t kMaxBf16ScaleCacheEntries = 256;
std::mutex g_bf16_scale_mutex;
std::vector<Bf16ScaleCacheEntry> g_bf16_scale_cache;
uint64_t g_bf16_scale_tick = 0;

void clear_scratch_workspaces_op() {
    {
        std::lock_guard<std::mutex> lock(g_scratch_mutex);
        g_scratch_entries.clear();
    }
    {
        std::lock_guard<std::mutex> lock(g_bf16_scale_mutex);
        g_bf16_scale_cache.clear();
    }
}

}  // namespace

// Forward declarations from virtual_bf16_gemm.cu
void compute_bf16_b_scales_raw(
    const uint16_t* B,
    int N, int K,
    int64_t sbk, int64_t sbn,
    bool is_nn,
    uint32_t* out_shB,
    float* out_scB,
    uint32_t* tmp_col_emax,
    cudaStream_t stream
);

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
);

// Forward declarations from fp8_gemm.cu and fp8_quant.cu
void launch_fp8_gemm_raw(
    const uint8_t* A, const uint8_t* B,
    bool a_e4m3, bool b_e4m3,
    const float* scale_a, const float* scale_b,
    int scale_mode,
    int64_t stride_sa_m, int64_t stride_sa_k,
    int64_t stride_sb_k, int64_t stride_sb_n,
    const void* bias_ptr, int bias_dtype,
    const float* scale_result,
    void* C, int out_dtype,
    int M, int N, int K,
    int64_t sam, int64_t sak,
    int64_t sbk, int64_t sbn,
    int64_t scm, int64_t scn,
    cudaStream_t stream
);

void launch_quantize_per_tensor_fp8_raw(
    const void* src, void* dst, const float* scale, int64_t numel,
    int in_dtype, bool out_e4m3, cudaStream_t stream
);

void launch_dequantize_per_tensor_fp8_raw(
    const uint8_t* src, void* dst, const float* scale, int64_t numel,
    bool in_e4m3, int out_dtype, cudaStream_t stream
);

// Forward declarations from nvfp4_gemm.cu and nvfp4_quant.cu
int compute_nvfp4_split_k(
    int M, int N, int K, const uint8_t* A, const uint8_t* B, int64_t sam, int64_t sbn
);

void launch_nvfp4_gemm_raw(
    const uint8_t* A, const uint8_t* B,
    const uint8_t* block_scale_a, const uint8_t* block_scale_b,
    const float* scale_a, const float* scale_b, const float* alpha_ptr,
    const void* bias_ptr, int bias_dtype,
    void* C, float* workspace, int out_dtype,
    int M, int N, int K,
    int64_t sam, int64_t sbn, int64_t scm,
    int split_k, bool hi_first, cudaStream_t stream
);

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
);

void launch_quantize_nvfp4_raw(
    const void* src, const float* per_tensor_scale,
    uint8_t* qx, uint8_t* block_scales,
    float epsilon, int orig_rows, int orig_cols, int padded_rows, int padded_cols,
    int in_dtype, bool hi_first, bool use_sr, uint32_t seed, cudaStream_t stream
);

void launch_dequantize_nvfp4_raw(
    const uint8_t* qx, const float* per_tensor_scale, const uint8_t* block_scales,
    void* dst, int num_rows, int num_cols,
    int out_dtype, bool hi_first, cudaStream_t stream
);

void launch_hadamard_transform_16_raw(
    const void* src, const float* signs, void* dst,
    int64_t numel, int dtype_code, cudaStream_t stream
);

// Forward declarations from volta_flash_attn.cu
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
);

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
);

inline void launch_virtual_bf16_gemm(
    const at::Tensor& self,
    const at::Tensor& mat2,
    const c10::optional<at::Tensor>& bias_opt,
    at::Tensor& out,
    float alpha,
    float beta,
    bool is_batched
) {
    int M = static_cast<int>(out.size(is_batched ? 1 : 0));
    int N = static_cast<int>(out.size(is_batched ? 2 : 1));
    int K = static_cast<int>(self.size(is_batched ? 2 : 1));
    int batch = is_batched ? static_cast<int>(out.size(0)) : 1;

    if (M == 0 || N == 0 || (is_batched && batch == 0)) {
        return;
    }
    if (K == 0) {
        if (bias_opt.has_value() && bias_opt->defined()) {
            out.copy_(*bias_opt);
            if (beta != 1.0f) out.mul_(beta);
        } else {
            out.zero_();
        }
        return;
    }

    const uint16_t* A = reinterpret_cast<const uint16_t*>(self.data_ptr<at::BFloat16>());
    const uint16_t* B = reinterpret_cast<const uint16_t*>(mat2.data_ptr<at::BFloat16>());
    uint16_t* C = reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>());

    int64_t sam = self.stride(is_batched ? 1 : 0);
    int64_t sak = self.stride(is_batched ? 2 : 1);
    int64_t sab = is_batched ? self.stride(0) : 0;

    int64_t sbk = mat2.stride(is_batched ? 1 : 0);
    int64_t sbn = mat2.stride(is_batched ? 2 : 1);
    int64_t sbb = is_batched ? mat2.stride(0) : 0;

    int64_t scm = out.stride(is_batched ? 1 : 0);
    int64_t scn = out.stride(is_batched ? 2 : 1);
    int64_t scb = is_batched ? out.stride(0) : 0;

    const uint16_t* bias_ptr = nullptr;
    int64_t bsm = 0, bsn = 0;
    bool has_bias = bias_opt.has_value() && bias_opt->defined();
    if (has_bias) {
        const at::Tensor& bias = *bias_opt;
        TORCH_CHECK(bias.dtype() == at::kBFloat16 && bias.device() == out.device(),
                    "volta_native: bias must be bfloat16 on same device");
        bias_ptr = reinterpret_cast<const uint16_t*>(bias.data_ptr<at::BFloat16>());
        if (bias.dim() == 0) {
            bsm = 0; bsn = 0;
        } else if (bias.dim() == 1) {
            bsm = 0;
            bsn = (bias.size(0) == 1) ? 0 : bias.stride(0);
        } else {
            bsm = (bias.size(0) == 1) ? 0 : bias.stride(0);
            bsn = (bias.size(1) == 1) ? 0 : bias.stride(1);
        }
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(out.device().index()).stream();
    at::Tensor workspace_guard;
    void* workspace_ptr = nullptr;
    const uint32_t* cached_shB = nullptr;
    const float* cached_scB = nullptr;
    at::Tensor cached_shB_keepalive;
    at::Tensor cached_scB_keepalive;

    if (!is_batched && (M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0)) {
        int dev_idx = out.device().index();
        int64_t ws_bytes = static_cast<int64_t>(M + N) * 3 * sizeof(float);
        workspace_ptr = get_scratch_workspace(dev_idx, stream, ws_bytes, out.options(), workspace_guard);

        bool ptr_ok = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0)
                   && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0)
                   && ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);
        bool is_fast_nt = ptr_ok && sak == 1 && sbk == 1 && (sam % 8 == 0) && (sbn % 8 == 0) && (scn == 1) && (scm % 8 == 0);
        bool is_fast_nn = ptr_ok && sak == 1 && sbn == 1 && (sam % 8 == 0) && (sbk % 8 == 0) && (scn == 1) && (scm % 8 == 0);

        if ((is_fast_nt || is_fast_nn)
            && at::cuda::currentStreamCaptureStatus() == at::cuda::CaptureStatus::None
            && mat2.has_storage()) {
            bool is_nn = is_fast_nn;
            uintptr_t sid = reinterpret_cast<uintptr_t>(stream);
            c10::StorageImpl* cur_storage = mat2.storage().unsafeGetStorageImpl();
            uint32_t cur_ver = mat2.unsafeGetTensorImpl()->version_counter().current_version();

            std::lock_guard<std::mutex> lock(g_bf16_scale_mutex);
            int hit_idx = -1;
            int evict_idx = -1;
            uint64_t oldest_tick = UINT64_MAX;
            for (size_t i = 0; i < g_bf16_scale_cache.size(); ++i) {
                auto& e = g_bf16_scale_cache[i];
                auto sp = e.storage_ref.lock();
                if (!sp) {
                    evict_idx = static_cast<int>(i);
                    continue;
                }
                if (e.dev_idx == dev_idx && e.stream_id == sid && e.data_ptr == B
                    && e.N == N && e.K == K && e.sbk == sbk && e.sbn == sbn
                    && e.is_nn == is_nn && sp.get() == cur_storage) {
                    hit_idx = static_cast<int>(i);
                    break;
                }
                if (e.last_use < oldest_tick) {
                    oldest_tick = e.last_use;
                    if (evict_idx < 0) evict_idx = static_cast<int>(i);
                }
            }
            if (hit_idx >= 0) {
                auto& e = g_bf16_scale_cache[hit_idx];
                e.last_use = ++g_bf16_scale_tick;
                if (e.version != cur_ver) {
                    // In-place weight mutation detected -> recompute scales into existing cache slot
                    uint32_t* tmp_col_emax = reinterpret_cast<uint32_t*>(workspace_ptr) + (M + N) * 2;
                    compute_bf16_b_scales_raw(
                        B, N, K, sbk, sbn, is_nn,
                        reinterpret_cast<uint32_t*>(e.shB.data_ptr()),
                        e.scB.data_ptr<float>(),
                        tmp_col_emax, stream);
                    e.version = cur_ver;
                }
                cached_shB_keepalive = e.shB;
                cached_scB_keepalive = e.scB;
                cached_shB = reinterpret_cast<const uint32_t*>(cached_shB_keepalive.data_ptr());
                cached_scB = cached_scB_keepalive.data_ptr<float>();
            } else {
                at::Tensor shB_t = at::empty({N}, out.options().dtype(at::kInt));
                at::Tensor scB_t = at::empty({N}, out.options().dtype(at::kFloat));
                uint32_t* tmp_col_emax = reinterpret_cast<uint32_t*>(workspace_ptr) + (M + N) * 2;
                compute_bf16_b_scales_raw(
                    B, N, K, sbk, sbn, is_nn,
                    reinterpret_cast<uint32_t*>(shB_t.data_ptr()),
                    scB_t.data_ptr<float>(),
                    tmp_col_emax, stream);
                Bf16ScaleCacheEntry entry{
                    dev_idx,
                    sid,
                    B,
                    N,
                    K,
                    sbk,
                    sbn,
                    is_nn,
                    mat2.storage().getWeakStorageImpl(),
                    cur_ver,
                    ++g_bf16_scale_tick,
                    shB_t,
                    scB_t,
                };
                if (g_bf16_scale_cache.size() < kMaxBf16ScaleCacheEntries) {
                    g_bf16_scale_cache.push_back(std::move(entry));
                } else if (evict_idx >= 0) {
                    g_bf16_scale_cache[evict_idx] = std::move(entry);
                }
                cached_shB_keepalive = shB_t;
                cached_scB_keepalive = scB_t;
                cached_shB = reinterpret_cast<const uint32_t*>(cached_shB_keepalive.data_ptr());
                cached_scB = cached_scB_keepalive.data_ptr<float>();
            }
        }
    }

    launch_virtual_bf16_gemm_raw(
        A, B, bias_ptr, C, workspace_ptr, cached_shB, cached_scB, M, N, K, batch,
        sam, sak, sab, sbk, sbn, sbb, scm, scn, scb, bsm, bsn,
        alpha, beta, has_bias, is_batched, stream);
}

namespace {

inline bool should_intercept_bf16(const at::Tensor& a, const at::Tensor& b) {
    if (!get_config().enabled.load(std::memory_order_relaxed)) {
        return false;
    }
    if (!a.is_cuda() || !b.is_cuda()) {
        return false;
    }
    int dev_a = a.device().index();
    int dev_b = b.device().index();
    if (dev_a != dev_b || !is_device_sm70(dev_a)) {
        get_telemetry().passthrough_non_sm70_calls.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (a.scalar_type() != at::kBFloat16 || b.scalar_type() != at::kBFloat16) {
        get_telemetry().passthrough_other_dtype_calls.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

at::Tensor bf16_mm_impl(const at::Tensor& self, const at::Tensor& mat2) {
    TORCH_CHECK(self.dim() == 2 && mat2.dim() == 2, "bf16_mm expects 2D tensors");
    TORCH_CHECK(self.size(1) == mat2.size(0), "bf16_mm shape mismatch");
    c10::cuda::CUDAGuard device_guard(self.device());
    auto out = at::empty({self.size(0), mat2.size(1)}, self.options());
    launch_virtual_bf16_gemm(self, mat2, c10::nullopt, out, 1.0f, 0.0f, false);
    get_telemetry().bf16_mm_calls.fetch_add(1, std::memory_order_relaxed);
    if (get_config().log_enabled.load(std::memory_order_relaxed)) {
        std::cerr << "[volta_native] bf16_mm (" << self.size(0) << "x" << mat2.size(1) << "x" << self.size(1) << ")\n";
    }
    return out;
}

at::Tensor bf16_addmm_impl(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha
) {
    TORCH_CHECK(mat1.dim() == 2 && mat2.dim() == 2, "bf16_addmm expects 2D mat1/mat2");
    TORCH_CHECK(mat1.size(1) == mat2.size(0), "bf16_addmm shape mismatch");
    c10::cuda::CUDAGuard device_guard(mat1.device());
    auto out = at::empty({mat1.size(0), mat2.size(1)}, mat1.options());
    launch_virtual_bf16_gemm(
        mat1, mat2, self, out, alpha.toFloat(), beta.toFloat(), false);
    get_telemetry().bf16_addmm_calls.fetch_add(1, std::memory_order_relaxed);
    if (get_config().log_enabled.load(std::memory_order_relaxed)) {
        std::cerr << "[volta_native] bf16_addmm (" << mat1.size(0) << "x" << mat2.size(1) << "x" << mat1.size(1) << ")\n";
    }
    return out;
}

at::Tensor bf16_bmm_impl(const at::Tensor& self, const at::Tensor& mat2) {
    TORCH_CHECK(self.dim() == 3 && mat2.dim() == 3, "bf16_bmm expects 3D tensors");
    TORCH_CHECK(self.size(0) == mat2.size(0) && self.size(2) == mat2.size(1), "bf16_bmm shape mismatch");
    c10::cuda::CUDAGuard device_guard(self.device());
    auto out = at::empty({self.size(0), self.size(1), mat2.size(2)}, self.options());
    launch_virtual_bf16_gemm(self, mat2, c10::nullopt, out, 1.0f, 0.0f, true);
    get_telemetry().bf16_bmm_calls.fetch_add(1, std::memory_order_relaxed);
    if (get_config().log_enabled.load(std::memory_order_relaxed)) {
        std::cerr << "[volta_native] bf16_bmm (" << self.size(0) << "x" << self.size(1) << "x" << mat2.size(2) << "x" << self.size(2) << ")\n";
    }
    return out;
}

// ATen CUDA dispatch overrides with zero-recursion .out passthrough
at::Tensor aten_mm_cuda_override(const at::Tensor& self, const at::Tensor& mat2) {
    if (should_intercept_bf16(self, mat2)) {
        return bf16_mm_impl(self, mat2);
    }
    // Passthrough to stock aten::mm.out (different overload -> zero recursion!)
    auto out = at::empty({self.size(0), mat2.size(1)}, self.options());
    at::mm_out(out, self, mat2);
    return out;
}

at::Tensor aten_addmm_cuda_override(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha
) {
    if (should_intercept_bf16(mat1, mat2) && self.is_cuda() && self.device() == mat1.device() &&
        self.scalar_type() == at::kBFloat16) {
        return bf16_addmm_impl(self, mat1, mat2, beta, alpha);
    }
    if (get_config().enabled.load(std::memory_order_relaxed) &&
        mat1.is_cuda() && is_device_sm70(mat1.device().index()) &&
        (mat1.scalar_type() == at::kBFloat16 || mat2.scalar_type() == at::kBFloat16)) {
        if (get_config().strict_mode.load(std::memory_order_relaxed)) {
            TORCH_CHECK(false, "VOLTA_NATIVE_STRICT: aten::addmm BF16 attempted fallback");
        }
        get_telemetry().fallback_calls.fetch_add(1, std::memory_order_relaxed);
    }
    auto out = at::empty({mat1.size(0), mat2.size(1)}, mat1.options());
    at::addmm_out(out, self, mat1, mat2, beta, alpha);
    return out;
}

at::Tensor aten_bmm_cuda_override(const at::Tensor& self, const at::Tensor& mat2) {
    if (should_intercept_bf16(self, mat2)) {
        return bf16_bmm_impl(self, mat2);
    }
    auto out = at::empty({self.size(0), self.size(1), mat2.size(2)}, self.options());
    at::bmm_out(out, self, mat2);
    return out;
}

// ============================================================================
// Phase 2: FP8 GEMM + Quantize / Dequantize
// ============================================================================

inline bool is_fp8_dtype(at::ScalarType st) {
    return st == at::kFloat8_e4m3fn || st == at::kFloat8_e5m2;
}

inline int fp_dtype_to_code(at::ScalarType st) {
    if (st == at::kBFloat16) return 0;
    if (st == at::kHalf)     return 1;
    if (st == at::kFloat)    return 2;
    return -1;
}

inline bool should_intercept_fp8(const at::Tensor& a, const at::Tensor& b) {
    if (!get_config().enabled.load(std::memory_order_relaxed)) {
        return false;
    }
    if (!a.is_cuda() || !b.is_cuda()) {
        return false;
    }
    int dev_a = a.device().index();
    int dev_b = b.device().index();
    if (dev_a != dev_b || !is_device_sm70(dev_a)) {
        get_telemetry().passthrough_non_sm70_calls.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!is_fp8_dtype(a.scalar_type()) || !is_fp8_dtype(b.scalar_type())) {
        get_telemetry().passthrough_other_dtype_calls.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

inline at::Tensor fp8_gemm_impl_core(
    const at::Tensor& self,
    const at::Tensor& mat2,
    const at::Tensor& scale_a_in,
    const at::Tensor& scale_b_in,
    int scale_mode,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& scale_result_opt,
    c10::optional<at::ScalarType> out_dtype_opt
) {
    TORCH_CHECK(self.dim() == 2 && mat2.dim() == 2, "volta_native fp8_gemm expects 2D tensors");
    TORCH_CHECK(self.size(1) == mat2.size(0), "volta_native fp8_gemm shape mismatch");
    c10::cuda::CUDAGuard device_guard(self.device());

    int M = static_cast<int>(self.size(0));
    int N = static_cast<int>(mat2.size(1));
    int K = static_cast<int>(self.size(1));

    at::ScalarType target_dtype = out_dtype_opt.has_value() ? *out_dtype_opt : self.scalar_type();
    int kernel_out_code = -1;
    if (target_dtype == at::kFloat8_e4m3fn) {
        kernel_out_code = 3;
    } else if (target_dtype == at::kFloat8_e5m2) {
        kernel_out_code = 4;
    } else {
        kernel_out_code = fp_dtype_to_code(target_dtype);
    }
    TORCH_CHECK(kernel_out_code >= 0, "volta_native fp8_gemm: unsupported out_dtype");

    // Direct target_dtype allocation (zero FP32 intermediate temporary for FP8->FP8 outputs!)
    at::Tensor out = at::empty({M, N}, self.options().dtype(target_dtype));

    if (M == 0 || N == 0) {
        return out;
    }
    if (K == 0) {
        if (bias_opt.has_value() && bias_opt->defined()) {
            out.copy_(bias_opt->to(target_dtype));
        } else {
            out.zero_();
        }
        return out;
    }

    at::Tensor sa = (scale_a_in.scalar_type() == at::kFloat && scale_a_in.device() == self.device())
        ? scale_a_in : scale_a_in.to(self.device(), at::kFloat);
    at::Tensor sb = (scale_b_in.scalar_type() == at::kFloat && scale_b_in.device() == self.device())
        ? scale_b_in : scale_b_in.to(self.device(), at::kFloat);

    at::Tensor sr_tensor;
    const float* scale_result_ptr = nullptr;
    if (scale_result_opt.has_value() && scale_result_opt->defined()) {
        sr_tensor = (scale_result_opt->scalar_type() == at::kFloat && scale_result_opt->device() == self.device())
            ? *scale_result_opt : scale_result_opt->to(self.device(), at::kFloat);
        scale_result_ptr = sr_tensor.data_ptr<float>();
    }

    int64_t stride_sa_m = 0, stride_sa_k = 0;
    int64_t stride_sb_k = 0, stride_sb_n = 0;
    if (scale_mode == 1) {
        stride_sa_m = (sa.numel() == 1) ? 0 : sa.stride(0);
        stride_sb_n = (sb.numel() == 1) ? 0 : (sb.dim() == 2 ? sb.stride(1) : sb.stride(0));
    } else if (scale_mode == 2 || scale_mode == 3) {
        stride_sa_m = sa.stride(0);
        stride_sa_k = sa.stride(1);
        stride_sb_k = sb.stride(0);
        stride_sb_n = sb.stride(1);
    }

    const void* bias_ptr = nullptr;
    int bias_dtype_code = 0;
    at::Tensor bias_contig;
    if (bias_opt.has_value() && bias_opt->defined()) {
        const at::Tensor& b = *bias_opt;
        TORCH_CHECK(b.device() == self.device() && b.dim() == 1 && b.size(0) == N,
                    "volta_native fp8_gemm: bias must be 1D [N] on same device");
        bias_dtype_code = fp_dtype_to_code(b.scalar_type());
        TORCH_CHECK(bias_dtype_code >= 0, "volta_native fp8_gemm: unsupported bias dtype");
        bias_contig = b.is_contiguous() ? b : b.contiguous();
        bias_ptr = bias_contig.data_ptr();
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(self.device().index()).stream();
    launch_fp8_gemm_raw(
        reinterpret_cast<const uint8_t*>(self.data_ptr()),
        reinterpret_cast<const uint8_t*>(mat2.data_ptr()),
        self.scalar_type() == at::kFloat8_e4m3fn,
        mat2.scalar_type() == at::kFloat8_e4m3fn,
        sa.data_ptr<float>(),
        sb.data_ptr<float>(),
        scale_mode,
        stride_sa_m, stride_sa_k,
        stride_sb_k, stride_sb_n,
        bias_ptr, bias_dtype_code,
        scale_result_ptr,
        out.data_ptr(), kernel_out_code,
        M, N, K,
        self.stride(0), self.stride(1),
        mat2.stride(0), mat2.stride(1),
        out.stride(0), out.stride(1),
        stream);

    get_telemetry().fp8_scaled_mm_calls.fetch_add(1, std::memory_order_relaxed);
    if (get_config().log_enabled.load(std::memory_order_relaxed)) {
        std::cerr << "[volta_native] fp8_gemm (" << M << "x" << N << "x" << K
                  << ", mode=" << scale_mode << ")\n";
    }
    return out;
}

at::Tensor fp8_gemm_op(
    const at::Tensor& self,
    const at::Tensor& mat2,
    const at::Tensor& scale_a,
    const at::Tensor& scale_b,
    int64_t scale_mode,
    const c10::optional<at::Tensor>& bias,
    c10::optional<at::ScalarType> out_dtype
) {
    return fp8_gemm_impl_core(
        self, mat2, scale_a, scale_b, static_cast<int>(scale_mode),
        bias, c10::nullopt, out_dtype);
}

at::Tensor quantize_per_tensor_fp8_op(
    const at::Tensor& x,
    const at::Tensor& scale,
    at::ScalarType output_type
) {
    TORCH_CHECK(x.is_cuda(), "volta_native::quantize_per_tensor_fp8 expects CUDA tensor");
    int in_code = fp_dtype_to_code(x.scalar_type());
    TORCH_CHECK(in_code >= 0, "volta_native::quantize_per_tensor_fp8: unsupported input dtype");
    TORCH_CHECK(is_fp8_dtype(output_type), "volta_native::quantize_per_tensor_fp8: output_type must be fp8");

    c10::cuda::CUDAGuard device_guard(x.device());
    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    at::Tensor sc = (scale.scalar_type() == at::kFloat && scale.device() == x.device() && scale.is_contiguous())
        ? scale : scale.to(x.device(), at::kFloat).contiguous();
    at::Tensor out = at::empty(x.sizes(), x.options().dtype(output_type));

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    launch_quantize_per_tensor_fp8_raw(
        x_c.data_ptr(), out.data_ptr(), sc.data_ptr<float>(),
        x_c.numel(), in_code, output_type == at::kFloat8_e4m3fn, stream);
    get_telemetry().fp8_quant_calls.fetch_add(1, std::memory_order_relaxed);
    return out;
}

at::Tensor dequantize_per_tensor_fp8_op(
    const at::Tensor& x,
    const at::Tensor& scale,
    at::ScalarType output_type
) {
    TORCH_CHECK(x.is_cuda(), "volta_native::dequantize_per_tensor_fp8 expects CUDA tensor");
    TORCH_CHECK(is_fp8_dtype(x.scalar_type()), "volta_native::dequantize_per_tensor_fp8: input must be fp8");
    int out_code = fp_dtype_to_code(output_type);
    TORCH_CHECK(out_code >= 0, "volta_native::dequantize_per_tensor_fp8: unsupported output_type");

    c10::cuda::CUDAGuard device_guard(x.device());
    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    at::Tensor sc = (scale.scalar_type() == at::kFloat && scale.device() == x.device() && scale.is_contiguous())
        ? scale : scale.to(x.device(), at::kFloat).contiguous();
    at::Tensor out = at::empty(x.sizes(), x.options().dtype(output_type));

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    launch_dequantize_per_tensor_fp8_raw(
        reinterpret_cast<const uint8_t*>(x_c.data_ptr()),
        out.data_ptr(), sc.data_ptr<float>(),
        x_c.numel(), x.scalar_type() == at::kFloat8_e4m3fn, out_code, stream);
    get_telemetry().fp8_dequant_calls.fetch_add(1, std::memory_order_relaxed);
    return out;
}

at::Tensor aten_scaled_mm_cuda_override(
    const at::Tensor& self,
    const at::Tensor& mat2,
    const at::Tensor& scale_a,
    const at::Tensor& scale_b,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& scale_result,
    c10::optional<at::ScalarType> out_dtype,
    bool use_fast_accum
) {
    if (should_intercept_fp8(self, mat2)) {
        int M = static_cast<int>(self.size(0));
        int N = static_cast<int>(mat2.size(1));
        int K = static_cast<int>(self.size(1));
        int scale_mode = -1;
        if (scale_a.numel() == 1 && scale_b.numel() == 1) {
            scale_mode = 0;
        } else if ((scale_a.numel() == 1 || (scale_a.dim() == 2 && scale_a.size(0) == M && scale_a.size(1) == 1))
                && (scale_b.numel() == 1 || (scale_b.dim() == 2 && scale_b.size(0) == 1 && scale_b.size(1) == N))) {
            scale_mode = 1;
        } else if (scale_a.dim() == 2 && scale_a.size(0) == M && scale_a.size(1) == (K + 127) / 128
                && scale_b.dim() == 2 && scale_b.size(0) == (K + 127) / 128) {
            if (scale_b.size(1) == (N + 127) / 128) {
                scale_mode = 2;
            } else if (scale_b.size(1) == N) {
                scale_mode = 3;
            }
        }
        if (scale_mode >= 0) {
            return fp8_gemm_impl_core(
                self, mat2, scale_a, scale_b, scale_mode, bias, scale_result, out_dtype);
        }
        if (get_config().strict_mode.load(std::memory_order_relaxed)) {
            TORCH_CHECK(false, "VOLTA_NATIVE_STRICT: aten::_scaled_mm unsupported scale shape");
        }
        get_telemetry().fallback_calls.fetch_add(1, std::memory_order_relaxed);
    }
    auto target_dt = out_dtype.value_or(self.scalar_type());
    auto out = at::empty({self.size(0), mat2.size(1)}, self.options().dtype(target_dt));
    at::_scaled_mm_out(out, self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum);
    return out;
}

at::Tensor aten_scaled_mm_v2_cuda_override(
    const at::Tensor& self,
    const at::Tensor& mat2,
    at::TensorList scale_a,
    at::IntArrayRef recipe_a,
    at::IntArrayRef swizzle_a,
    at::TensorList scale_b,
    at::IntArrayRef recipe_b,
    at::IntArrayRef swizzle_b,
    const c10::optional<at::Tensor>& bias,
    c10::optional<at::ScalarType> out_dtype,
    at::IntArrayRef contraction_dim,
    bool use_fast_accum
) {
    if (self.scalar_type() == at::kFloat4_e2m1fn_x2 && mat2.scalar_type() == at::kFloat4_e2m1fn_x2) {
        if (!get_config().enabled.load(std::memory_order_relaxed)
            || !self.is_cuda() || !mat2.is_cuda()
            || self.device().index() != mat2.device().index()
            || !is_device_sm70(self.device().index())) {
            if (self.is_cuda() && mat2.is_cuda()
                && (!is_device_sm70(self.device().index()) || self.device().index() != mat2.device().index())) {
                get_telemetry().passthrough_non_sm70_calls.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            bool dims_ok = (self.dim() == 2 && mat2.dim() == 2
                    && self.size(1) == mat2.size(0)
                    && ((self.size(1) * 2) % 16 == 0));
            bool bias_ok = (!bias.has_value() || !bias->defined())
                    || (dims_ok && bias->is_cuda() && bias->device() == self.device()
                        && bias->dim() == 1 && bias->size(0) == mat2.size(1)
                        && fp_dtype_to_code(bias->scalar_type()) >= 0);
            bool ok = (dims_ok && bias_ok
                    && scale_a.size() == 2 && scale_b.size() == 2
                    && recipe_a.size() == 2 && recipe_b.size() == 2
                    && swizzle_a.size() == 2 && swizzle_b.size() == 2
                    && recipe_a[0] == 2 && recipe_a[1] == 0
                    && recipe_b[0] == 2 && recipe_b[1] == 0
                    && swizzle_a[0] == 1 && swizzle_a[1] == 0
                    && swizzle_b[0] == 1 && swizzle_b[1] == 0
                    && scale_a[0].scalar_type() == at::kFloat8_e4m3fn
                    && scale_b[0].scalar_type() == at::kFloat8_e4m3fn);
            if (ok) {
                at::Tensor a_u8 = self.view(at::kByte);
                at::Tensor b_u8 = mat2.t().view(at::kByte);
                // Inline dispatch to nvfp4_gemm_impl_core via forward call
                c10::cuda::CUDAGuard device_guard(self.device());
                at::Tensor a_c = (a_u8.stride(1) == 1) ? a_u8 : a_u8.contiguous();
                at::Tensor b_c = (b_u8.stride(1) == 1) ? b_u8 : b_u8.contiguous();
                int M = static_cast<int>(a_c.size(0));
                int N = static_cast<int>(b_c.size(0));
                int K = static_cast<int>(a_c.size(1)) * 2;
                at::ScalarType target_dt = out_dtype.value_or(at::kBFloat16);
                int out_code = fp_dtype_to_code(target_dt);
                TORCH_CHECK(out_code >= 0, "volta_native nvfp4_gemm: unsupported out_dtype");
                at::Tensor out = at::empty({M, N}, a_c.options().dtype(target_dt));
                if (M > 0 && N > 0 && K > 0) {
                    at::Tensor sa = (scale_a[1].scalar_type() == at::kFloat && scale_a[1].device() == self.device())
                        ? scale_a[1] : scale_a[1].to(self.device(), at::kFloat);
                    at::Tensor sb = (scale_b[1].scalar_type() == at::kFloat && scale_b[1].device() == self.device())
                        ? scale_b[1] : scale_b[1].to(self.device(), at::kFloat);
                    at::Tensor bsa = scale_a[0].is_contiguous() ? scale_a[0] : scale_a[0].contiguous();
                    at::Tensor bsb = scale_b[0].is_contiguous() ? scale_b[0] : scale_b[0].contiguous();
                    const void* bias_ptr = nullptr;
                    int bias_dtype_code = 0;
                    at::Tensor bias_contig;
                    if (bias.has_value() && bias->defined()) {
                        bias_dtype_code = fp_dtype_to_code(bias->scalar_type());
                        TORCH_CHECK(bias_dtype_code >= 0, "volta_native nvfp4_gemm: unsupported bias dtype");
                        bias_contig = bias->is_contiguous() ? *bias : bias->contiguous();
                        bias_ptr = bias_contig.data_ptr();
                    }
                    const uint8_t* a_ptr = a_c.data_ptr<uint8_t>();
                    const uint8_t* b_ptr = b_c.data_ptr<uint8_t>();
                    int split_k = compute_nvfp4_split_k(M, N, K, a_ptr, b_ptr, a_c.stride(0), b_c.stride(0));
                    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(self.device().index()).stream();
                    at::Tensor ws_guard;
                    float* ws_ptr = nullptr;
                    if (split_k > 1) {
                        int64_t ws_bytes = static_cast<int64_t>(split_k) * M * N * sizeof(float);
                        ws_ptr = reinterpret_cast<float*>(
                            get_scratch_workspace(self.device().index(), stream, ws_bytes, a_c.options(), ws_guard));
                    }
                    launch_nvfp4_gemm_raw(
                        a_ptr, b_ptr,
                        reinterpret_cast<const uint8_t*>(bsa.data_ptr()),
                        reinterpret_cast<const uint8_t*>(bsb.data_ptr()),
                        sa.data_ptr<float>(), sb.data_ptr<float>(), nullptr,
                        bias_ptr, bias_dtype_code, out.data_ptr(), ws_ptr, out_code,
                        M, N, K, a_c.stride(0), b_c.stride(0), out.stride(0),
                        split_k, true, stream);
                } else if (M > 0 && N > 0) {
                    if (bias.has_value() && bias->defined()) {
                        out.copy_(bias->to(target_dt));
                    } else {
                        out.zero_();
                    }
                }
                get_telemetry().nvfp4_mm_calls.fetch_add(1, std::memory_order_relaxed);
                return out;
            }
            if (get_config().strict_mode.load(std::memory_order_relaxed)) {
                TORCH_CHECK(false, "VOLTA_NATIVE_STRICT: aten::_scaled_mm_v2 NVFP4 unsupported recipe");
            }
            get_telemetry().fallback_calls.fetch_add(1, std::memory_order_relaxed);
        }
        auto target_dt = out_dtype.value_or(at::kBFloat16);
        auto out = at::empty({self.size(0), mat2.size(1)}, self.options().dtype(target_dt));
        at::_scaled_mm_v2_out(
            out, self, mat2, scale_a, recipe_a, swizzle_a, scale_b, recipe_b, swizzle_b,
            bias, out_dtype, contraction_dim, use_fast_accum);
        return out;
    }

    if (should_intercept_fp8(self, mat2)) {
        bool swizzle_ok = (swizzle_a.empty() || swizzle_a[0] == 0)
                       && (swizzle_b.empty() || swizzle_b[0] == 0);
        if (swizzle_ok && scale_a.size() == 1 && scale_b.size() == 1
            && recipe_a.size() == 1 && recipe_b.size() == 1) {
            int ra = static_cast<int>(recipe_a[0]);
            int rb = static_cast<int>(recipe_b[0]);
            int scale_mode = -1;
            if (ra == 0 && rb == 0) {
                scale_mode = 0;  // TensorWise
            } else if ((ra == 0 || ra == 1) && (rb == 0 || rb == 1)) {
                scale_mode = 1;  // RowWise / TensorWise mix
            } else if (ra == 4 && rb == 5) {
                scale_mode = 2;  // BlockWise1x128 x BlockWise128x128
            } else if (ra == 4 && rb == 4) {
                scale_mode = 3;  // BlockWise1x128 x BlockWise1x128
            }
            if (scale_mode >= 0) {
                return fp8_gemm_impl_core(
                    self, mat2, scale_a[0], scale_b[0], scale_mode, bias, c10::nullopt, out_dtype);
            }
        }
        if (get_config().strict_mode.load(std::memory_order_relaxed)) {
            TORCH_CHECK(false, "VOLTA_NATIVE_STRICT: aten::_scaled_mm_v2 unsupported scaling recipe");
        }
        get_telemetry().fallback_calls.fetch_add(1, std::memory_order_relaxed);
    }
    auto target_dt = out_dtype.value_or(self.scalar_type());
    auto out = at::empty({self.size(0), mat2.size(1)}, self.options().dtype(target_dt));
    at::_scaled_mm_v2_out(
        out, self, mat2, scale_a, recipe_a, swizzle_a, scale_b, recipe_b, swizzle_b,
        bias, out_dtype, contraction_dim, use_fast_accum);
    return out;
}

// ============================================================================
// Phase 3: NVFP4 GEMM + Quantize / Dequantize + Hadamard + SR
// ============================================================================

inline at::Tensor nvfp4_gemm_op(
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& tensor_scale_a,
    const at::Tensor& tensor_scale_b,
    const at::Tensor& block_scale_a,
    const at::Tensor& block_scale_b,
    const c10::optional<at::Tensor>& bias_opt,
    c10::optional<at::ScalarType> out_dtype_opt,
    const c10::optional<at::Tensor>& alpha_opt,
    bool hi_first
) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "volta_native::nvfp4_gemm expects CUDA tensors");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "volta_native::nvfp4_gemm expects 2D tensors");
    TORCH_CHECK(a.size(1) == b.size(1), "volta_native::nvfp4_gemm K/2 mismatch");
    c10::cuda::CUDAGuard device_guard(a.device());

    at::Tensor a_c = (a.stride(1) == 1) ? a : a.contiguous();
    at::Tensor b_c = (b.stride(1) == 1) ? b : b.contiguous();

    int M = static_cast<int>(a_c.size(0));
    int N = static_cast<int>(b_c.size(0));
    int K = static_cast<int>(a_c.size(1)) * 2;
    TORCH_CHECK(K % 16 == 0, "volta_native::nvfp4_gemm requires K divisible by 16");

    at::ScalarType target_dt = out_dtype_opt.value_or(at::kBFloat16);
    int out_code = fp_dtype_to_code(target_dt);
    TORCH_CHECK(out_code >= 0, "volta_native::nvfp4_gemm: unsupported out_dtype");

    at::Tensor out = at::empty({M, N}, a_c.options().dtype(target_dt));
    if (M == 0 || N == 0) return out;
    if (K == 0) {
        if (bias_opt.has_value() && bias_opt->defined()) {
            out.copy_(bias_opt->to(target_dt));
        } else {
            out.zero_();
        }
        return out;
    }

    at::Tensor sa = (tensor_scale_a.scalar_type() == at::kFloat && tensor_scale_a.device() == a.device())
        ? tensor_scale_a : tensor_scale_a.to(a.device(), at::kFloat);
    at::Tensor sb = (tensor_scale_b.scalar_type() == at::kFloat && tensor_scale_b.device() == a.device())
        ? tensor_scale_b : tensor_scale_b.to(a.device(), at::kFloat);
    at::Tensor bsa = block_scale_a.is_contiguous() ? block_scale_a : block_scale_a.contiguous();
    at::Tensor bsb = block_scale_b.is_contiguous() ? block_scale_b : block_scale_b.contiguous();

    at::Tensor alpha_f;
    const float* alpha_ptr = nullptr;
    if (alpha_opt.has_value() && alpha_opt->defined()) {
        alpha_f = (alpha_opt->scalar_type() == at::kFloat && alpha_opt->device() == a.device())
            ? *alpha_opt : alpha_opt->to(a.device(), at::kFloat);
        alpha_ptr = alpha_f.data_ptr<float>();
    }

    const void* bias_ptr = nullptr;
    int bias_dtype_code = 0;
    at::Tensor bias_contig;
    if (bias_opt.has_value() && bias_opt->defined()) {
        const at::Tensor& bi = *bias_opt;
        TORCH_CHECK(bi.device() == a.device() && bi.dim() == 1 && bi.size(0) == N,
                    "volta_native::nvfp4_gemm: bias must be 1D [N] on same device");
        bias_dtype_code = fp_dtype_to_code(bi.scalar_type());
        TORCH_CHECK(bias_dtype_code >= 0, "volta_native::nvfp4_gemm: unsupported bias dtype");
        bias_contig = bi.is_contiguous() ? bi : bi.contiguous();
        bias_ptr = bias_contig.data_ptr();
    }

    const uint8_t* a_ptr = reinterpret_cast<const uint8_t*>(a_c.data_ptr());
    const uint8_t* b_ptr = reinterpret_cast<const uint8_t*>(b_c.data_ptr());
    int split_k = compute_nvfp4_split_k(M, N, K, a_ptr, b_ptr, a_c.stride(0), b_c.stride(0));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(a.device().index()).stream();
    float* ws_ptr = nullptr;
    at::Tensor ws_guard;
    if (split_k > 1) {
        int64_t ws_bytes = static_cast<int64_t>(split_k) * M * N * sizeof(float);
        ws_ptr = reinterpret_cast<float*>(
            get_scratch_workspace(a.device().index(), stream, ws_bytes, a_c.options(), ws_guard));
    }

    launch_nvfp4_gemm_raw(
        a_ptr, b_ptr,
        reinterpret_cast<const uint8_t*>(bsa.data_ptr()),
        reinterpret_cast<const uint8_t*>(bsb.data_ptr()),
        sa.data_ptr<float>(), sb.data_ptr<float>(), alpha_ptr,
        bias_ptr, bias_dtype_code, out.data_ptr(), ws_ptr, out_code,
        M, N, K, a_c.stride(0), b_c.stride(0), out.stride(0),
        split_k, hi_first, stream);

    get_telemetry().nvfp4_mm_calls.fetch_add(1, std::memory_order_relaxed);
    if (get_config().log_enabled.load(std::memory_order_relaxed)) {
        std::cerr << "[volta_native] nvfp4_gemm (" << M << "x" << N << "x" << K
                  << ", split_k=" << split_k << ")\n";
    }
    return out;
}

inline at::Tensor nvfp4_bwd_dx_op(
    const at::Tensor& grad_out,
    const at::Tensor& weight_qdata,
    const at::Tensor& weight_scale,
    const at::Tensor& weight_block_scale,
    int64_t orig_in,
    bool hi_first
) {
    TORCH_CHECK(grad_out.is_cuda() && weight_qdata.is_cuda(), "volta_native::nvfp4_bwd_dx expects CUDA tensors");
    TORCH_CHECK(grad_out.dim() == 2 && weight_qdata.dim() == 2, "volta_native::nvfp4_bwd_dx expects 2D tensors");
    c10::cuda::CUDAGuard device_guard(grad_out.device());

    at::Tensor g_c = (grad_out.scalar_type() == at::kBFloat16 && grad_out.stride(1) == 1)
        ? grad_out : grad_out.to(at::kBFloat16).contiguous();
    at::Tensor w_c = (weight_qdata.stride(1) == 1) ? weight_qdata : weight_qdata.contiguous();
    at::Tensor ws_f = (weight_scale.scalar_type() == at::kFloat && weight_scale.device() == grad_out.device())
        ? weight_scale : weight_scale.to(grad_out.device(), at::kFloat);
    at::Tensor bsw = weight_block_scale.is_contiguous() ? weight_block_scale : weight_block_scale.contiguous();

    int M = static_cast<int>(g_c.size(0));
    int N = static_cast<int>(g_c.size(1));
    int K_pad = static_cast<int>(w_c.size(1)) * 2;
    int K_orig = static_cast<int>(orig_in);
    TORCH_CHECK(K_orig <= K_pad && N <= w_c.size(0), "volta_native::nvfp4_bwd_dx shape mismatch");

    at::Tensor dx = at::empty({M, K_orig}, g_c.options());
    if (M > 0 && K_orig > 0 && N > 0) {
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(grad_out.device().index()).stream();
        at::Tensor ws_guard;
        void* ws_ptr = nullptr;
        if ((M % 128 == 0) && (N % 32 == 0) && (K_orig == K_pad) && (K_orig % 128 == 0)) {
            int64_t ws_bytes = static_cast<int64_t>(M) * 2 * sizeof(float);
            ws_ptr = get_scratch_workspace(grad_out.device().index(), stream, ws_bytes, g_c.options(), ws_guard);
        }
        launch_nvfp4_bwd_dx_raw(
            reinterpret_cast<const uint16_t*>(g_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint8_t*>(w_c.data_ptr()),
            reinterpret_cast<const uint8_t*>(bsw.data_ptr()),
            ws_f.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(dx.data_ptr<at::BFloat16>()),
            ws_ptr,
            M, N, K_orig, K_pad,
            g_c.stride(0), w_c.stride(0), dx.stride(0),
            hi_first, stream);
    } else if (M > 0 && K_orig > 0) {
        dx.zero_();
    }
    get_telemetry().nvfp4_mm_calls.fetch_add(1, std::memory_order_relaxed);
    return dx;
}

inline std::tuple<at::Tensor, at::Tensor> quantize_nvfp4_core(
    const at::Tensor& x,
    const at::Tensor& per_tensor_scale,
    double epsilon,
    bool pad_16x,
    bool hi_first,
    bool use_sr,
    int64_t seed
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2, "volta_native::quantize_nvfp4 expects 2D CUDA tensor");
    int in_code = fp_dtype_to_code(x.scalar_type());
    TORCH_CHECK(in_code >= 0, "volta_native::quantize_nvfp4: unsupported input dtype");

    c10::cuda::CUDAGuard device_guard(x.device());
    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    int orig_rows = static_cast<int>(x_c.size(0));
    int orig_cols = static_cast<int>(x_c.size(1));
    int padded_rows = pad_16x ? ((orig_rows + 15) / 16) * 16 : orig_rows;
    int padded_cols = pad_16x ? ((orig_cols + 15) / 16) * 16 : orig_cols;
    TORCH_CHECK(padded_cols % 16 == 0,
                "volta_native::quantize_nvfp4: cols must be divisible by 16 when pad_16x=False");

    at::Tensor pts = (per_tensor_scale.scalar_type() == at::kFloat && per_tensor_scale.device() == x.device())
        ? per_tensor_scale : per_tensor_scale.to(x.device(), at::kFloat);

    at::Tensor qx = at::empty({padded_rows, padded_cols / 2}, x.options().dtype(at::kByte));
    int scale_rows = ((padded_rows + 127) / 128) * 128;
    int scale_cols = (((padded_cols / 16) + 3) / 4) * 4;
    at::Tensor sx_u8 = at::zeros({scale_rows, scale_cols}, x.options().dtype(at::kByte));

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    launch_quantize_nvfp4_raw(
        x_c.data_ptr(), pts.data_ptr<float>(),
        qx.data_ptr<uint8_t>(), sx_u8.data_ptr<uint8_t>(),
        static_cast<float>(epsilon), orig_rows, orig_cols, padded_rows, padded_cols,
        in_code, hi_first, use_sr, static_cast<uint32_t>(seed), stream);

    get_telemetry().nvfp4_quant_calls.fetch_add(1, std::memory_order_relaxed);
    return std::make_tuple(qx, sx_u8.view(at::kFloat8_e4m3fn));
}

std::tuple<at::Tensor, at::Tensor> quantize_nvfp4_op(
    const at::Tensor& x,
    const at::Tensor& per_tensor_scale,
    double epsilon,
    bool pad_16x,
    bool hi_first
) {
    return quantize_nvfp4_core(x, per_tensor_scale, epsilon, pad_16x, hi_first, false, 0);
}

std::tuple<at::Tensor, at::Tensor> quantize_nvfp4_sr_op(
    const at::Tensor& x,
    const at::Tensor& per_tensor_scale,
    int64_t seed,
    double epsilon,
    bool pad_16x,
    bool hi_first
) {
    return quantize_nvfp4_core(x, per_tensor_scale, epsilon, pad_16x, hi_first, true, seed);
}

at::Tensor dequantize_nvfp4_op(
    const at::Tensor& qx,
    const at::Tensor& per_tensor_scale,
    const at::Tensor& block_scales,
    at::ScalarType output_type,
    bool hi_first
) {
    TORCH_CHECK(qx.is_cuda() && qx.dim() == 2, "volta_native::dequantize_nvfp4 expects 2D CUDA tensor");
    int out_code = fp_dtype_to_code(output_type);
    TORCH_CHECK(out_code >= 0, "volta_native::dequantize_nvfp4: unsupported output_type");

    c10::cuda::CUDAGuard device_guard(qx.device());
    at::Tensor qx_c = qx.is_contiguous() ? qx.view(at::kByte) : qx.view(at::kByte).contiguous();
    at::Tensor pts = (per_tensor_scale.scalar_type() == at::kFloat && per_tensor_scale.device() == qx.device())
        ? per_tensor_scale : per_tensor_scale.to(qx.device(), at::kFloat);
    at::Tensor bs_c = block_scales.view(at::kByte).contiguous();

    int num_rows = static_cast<int>(qx_c.size(0));
    int num_cols = static_cast<int>(qx_c.size(1)) * 2;
    TORCH_CHECK(num_cols % 16 == 0, "volta_native::dequantize_nvfp4: num_cols must be divisible by 16");

    at::Tensor out = at::empty({num_rows, num_cols}, qx.options().dtype(output_type));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qx.device().index()).stream();
    launch_dequantize_nvfp4_raw(
        qx_c.data_ptr<uint8_t>(), pts.data_ptr<float>(), bs_c.data_ptr<uint8_t>(),
        out.data_ptr(), num_rows, num_cols, out_code, hi_first, stream);

    get_telemetry().nvfp4_dequant_calls.fetch_add(1, std::memory_order_relaxed);
    return out;
}

at::Tensor hadamard_transform_16_op(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& signs_opt
) {
    TORCH_CHECK(x.is_cuda() && x.size(-1) % 16 == 0, "hadamard_transform_16: CUDA tensor with last dim % 16 == 0 required");
    int dtype_code = fp_dtype_to_code(x.scalar_type());
    TORCH_CHECK(dtype_code >= 0, "hadamard_transform_16: unsupported dtype");

    c10::cuda::CUDAGuard device_guard(x.device());
    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    at::Tensor out = at::empty_like(x_c);

    const float* signs_ptr = nullptr;
    at::Tensor signs_f;
    if (signs_opt.has_value() && signs_opt->defined()) {
        TORCH_CHECK(signs_opt->numel() == 16, "hadamard_transform_16: signs must have 16 elements");
        signs_f = signs_opt->to(x.device(), at::kFloat).contiguous();
        signs_ptr = signs_f.data_ptr<float>();
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    launch_hadamard_transform_16_raw(
        x_c.data_ptr(), signs_ptr, out.data_ptr(), x_c.numel(), dtype_code, stream);
    return out;
}

std::vector<int64_t> get_stats_op() {
    auto& t = get_telemetry();
    return {
        static_cast<int64_t>(t.bf16_mm_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.bf16_addmm_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.bf16_bmm_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.fp8_scaled_mm_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.nvfp4_mm_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.sdpa_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.passthrough_non_sm70_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.passthrough_other_dtype_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.fallback_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.fp8_quant_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.fp8_dequant_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.nvfp4_quant_calls.load(std::memory_order_relaxed)),
        static_cast<int64_t>(t.nvfp4_dequant_calls.load(std::memory_order_relaxed)),
    };
}

void reset_stats_op() {
    auto& t = get_telemetry();
    t.bf16_mm_calls.store(0, std::memory_order_relaxed);
    t.bf16_addmm_calls.store(0, std::memory_order_relaxed);
    t.bf16_bmm_calls.store(0, std::memory_order_relaxed);
    t.fp8_scaled_mm_calls.store(0, std::memory_order_relaxed);
    t.nvfp4_mm_calls.store(0, std::memory_order_relaxed);
    t.sdpa_calls.store(0, std::memory_order_relaxed);
    t.passthrough_non_sm70_calls.store(0, std::memory_order_relaxed);
    t.passthrough_other_dtype_calls.store(0, std::memory_order_relaxed);
    t.fallback_calls.store(0, std::memory_order_relaxed);
    t.fp8_quant_calls.store(0, std::memory_order_relaxed);
    t.fp8_dequant_calls.store(0, std::memory_order_relaxed);
    t.nvfp4_quant_calls.store(0, std::memory_order_relaxed);
    t.nvfp4_dequant_calls.store(0, std::memory_order_relaxed);
}

void set_config_op(bool enabled, bool strict_mode, bool log_enabled) {
    auto& c = get_config();
    c.enabled.store(enabled, std::memory_order_relaxed);
    c.strict_mode.store(strict_mode, std::memory_order_relaxed);
    c.log_enabled.store(log_enabled, std::memory_order_relaxed);
}

bool is_sm70_device_op(int64_t device_idx) {
    return is_device_sm70(static_cast<int>(device_idx));
}

bool is_strict_mode_op() {
    return get_config().strict_mode.load(std::memory_order_relaxed);
}

void record_sdpa_event_op(int64_t event_type) {
    if (event_type == 0) {
        get_telemetry().passthrough_non_sm70_calls.fetch_add(1, std::memory_order_relaxed);
    } else if (event_type == 1) {
        get_telemetry().passthrough_other_dtype_calls.fetch_add(1, std::memory_order_relaxed);
    } else if (event_type == 2) {
        get_telemetry().fallback_calls.fetch_add(1, std::memory_order_relaxed);
    }
}

inline at::Tensor ensure_fa_aligned_4d(const at::Tensor& t) {
    if (t.stride(3) == 1 && (t.stride(2) % 8 == 0) &&
        (t.stride(1) % 8 == 0) && (t.stride(0) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0)) {
        return t;
    }
    return t.contiguous();
}

std::tuple<at::Tensor, at::Tensor> flash_attn_fwd_op(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool is_causal,
    c10::optional<double> scale_opt
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "volta_native::flash_attn_fwd expects CUDA tensors");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "volta_native::flash_attn_fwd expects 4D [B, H, S, D]");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "volta_native::flash_attn_fwd device mismatch");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "volta_native::flash_attn_fwd dtype mismatch");
    bool is_bf16 = (q.scalar_type() == at::kBFloat16);
    TORCH_CHECK(is_bf16 || q.scalar_type() == at::kHalf, "volta_native::flash_attn_fwd expects bf16 or fp16");

    int B = static_cast<int>(q.size(0));
    int H_q = static_cast<int>(q.size(1));
    int Sq = static_cast<int>(q.size(2));
    int D = static_cast<int>(q.size(3));
    int H_kv = static_cast<int>(k.size(1));
    int Skv = static_cast<int>(k.size(2));
    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "volta_native::flash_attn_fwd batch mismatch");
    TORCH_CHECK(v.size(1) == H_kv && H_kv > 0 && H_q % H_kv == 0, "volta_native::flash_attn_fwd head mismatch");
    TORCH_CHECK(v.size(2) == Skv && k.size(3) == D && v.size(3) == D, "volta_native::flash_attn_fwd shape mismatch");
    TORCH_CHECK(D == 64 || D == 96 || D == 128, "volta_native::flash_attn_fwd supports head_dim in {64, 96, 128}");

    c10::cuda::CUDAGuard device_guard(q.device());
    at::Tensor q_c = ensure_fa_aligned_4d(q);
    at::Tensor k_c = ensure_fa_aligned_4d(k);
    at::Tensor v_c = ensure_fa_aligned_4d(v);

    at::Tensor out = at::empty({B, H_q, Sq, D}, q.options());
    at::Tensor lse = at::empty({B, H_q, Sq}, q.options().dtype(at::kFloat));

    if (B > 0 && H_q > 0 && Sq > 0 && Skv > 0) {
        float softmax_scale = scale_opt.has_value()
            ? static_cast<float>(*scale_opt)
            : (1.0f / std::sqrt(static_cast<float>(D)));
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();
        launch_volta_flash_attn_fwd_raw(
            reinterpret_cast<const uint16_t*>(q_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(k_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(v_c.data_ptr()),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            lse.data_ptr<float>(),
            B, H_q, H_kv, Sq, Skv, D,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            v_c.stride(0), v_c.stride(1), v_c.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1),
            softmax_scale, is_bf16, is_causal, stream);
    } else if (B > 0 && H_q > 0 && Sq > 0) {
        out.zero_();
        lse.fill_(-std::numeric_limits<float>::infinity());
    }

    get_telemetry().sdpa_calls.fetch_add(1, std::memory_order_relaxed);
    if (get_config().log_enabled.load(std::memory_order_relaxed)) {
        std::cerr << "[volta_native] flash_attn_fwd (B=" << B << ", H_q=" << H_q
                  << ", H_kv=" << H_kv << ", Sq=" << Sq << ", Skv=" << Skv
                  << ", D=" << D << ", causal=" << is_causal << ")\n";
    }
    return std::make_tuple(out, lse);
}

at::Tensor flash_attn_fwd_infer_op(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool is_causal,
    c10::optional<double> scale_opt
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "volta_native::flash_attn_fwd_infer expects CUDA tensors");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "volta_native::flash_attn_fwd_infer expects 4D [B, H, S, D]");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "volta_native::flash_attn_fwd_infer device mismatch");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "volta_native::flash_attn_fwd_infer dtype mismatch");
    bool is_bf16 = (q.scalar_type() == at::kBFloat16);
    TORCH_CHECK(is_bf16 || q.scalar_type() == at::kHalf, "volta_native::flash_attn_fwd_infer expects bf16 or fp16");

    int B = static_cast<int>(q.size(0));
    int H_q = static_cast<int>(q.size(1));
    int Sq = static_cast<int>(q.size(2));
    int D = static_cast<int>(q.size(3));
    int H_kv = static_cast<int>(k.size(1));
    int Skv = static_cast<int>(k.size(2));
    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "volta_native::flash_attn_fwd_infer batch mismatch");
    TORCH_CHECK(v.size(1) == H_kv && H_kv > 0 && H_q % H_kv == 0, "volta_native::flash_attn_fwd_infer head mismatch");
    TORCH_CHECK(v.size(2) == Skv && k.size(3) == D && v.size(3) == D, "volta_native::flash_attn_fwd_infer shape mismatch");
    TORCH_CHECK(D == 64 || D == 96 || D == 128, "volta_native::flash_attn_fwd_infer supports head_dim in {64, 96, 128}");

    c10::cuda::CUDAGuard device_guard(q.device());
    at::Tensor q_c = ensure_fa_aligned_4d(q);
    at::Tensor k_c = ensure_fa_aligned_4d(k);
    at::Tensor v_c = ensure_fa_aligned_4d(v);

    at::Tensor out = at::empty({B, H_q, Sq, D}, q.options());

    if (B > 0 && H_q > 0 && Sq > 0 && Skv > 0) {
        float softmax_scale = scale_opt.has_value()
            ? static_cast<float>(*scale_opt)
            : (1.0f / std::sqrt(static_cast<float>(D)));
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();
        launch_volta_flash_attn_fwd_raw(
            reinterpret_cast<const uint16_t*>(q_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(k_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(v_c.data_ptr()),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            nullptr,  // Skip LSE allocation and global write during inference!
            B, H_q, H_kv, Sq, Skv, D,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            v_c.stride(0), v_c.stride(1), v_c.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            0, 0,
            softmax_scale, is_bf16, is_causal, stream);
    } else if (B > 0 && H_q > 0 && Sq > 0) {
        out.zero_();
    }

    get_telemetry().sdpa_calls.fetch_add(1, std::memory_order_relaxed);
    if (get_config().log_enabled.load(std::memory_order_relaxed)) {
        std::cerr << "[volta_native] flash_attn_fwd (B=" << B << ", H_q=" << H_q
                  << ", H_kv=" << H_kv << ", Sq=" << Sq << ", Skv=" << Skv
                  << ", D=" << D << ", causal=" << is_causal << ", infer=1)\n";
    }
    return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> flash_attn_bwd_op(
    const at::Tensor& grad_out,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& out,
    const at::Tensor& lse,
    bool is_causal,
    c10::optional<double> scale_opt
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && out.is_cuda() && grad_out.is_cuda() && lse.is_cuda(),
                "volta_native::flash_attn_bwd expects CUDA tensors");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && out.dim() == 4 && grad_out.dim() == 4,
                "volta_native::flash_attn_bwd expects 4D [B, H, S, D]");
    TORCH_CHECK(lse.dim() == 3, "volta_native::flash_attn_bwd expects 3D lse [B, H_q, Sq]");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() &&
                q.device() == out.device() && q.device() == grad_out.device() && q.device() == lse.device(),
                "volta_native::flash_attn_bwd device mismatch");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type() &&
                q.scalar_type() == out.scalar_type() && q.scalar_type() == grad_out.scalar_type(),
                "volta_native::flash_attn_bwd dtype mismatch");
    TORCH_CHECK(lse.scalar_type() == at::kFloat, "volta_native::flash_attn_bwd expects float32 lse");
    bool is_bf16 = (q.scalar_type() == at::kBFloat16);
    TORCH_CHECK(is_bf16 || q.scalar_type() == at::kHalf, "volta_native::flash_attn_bwd expects bf16 or fp16");

    int B = static_cast<int>(q.size(0));
    int H_q = static_cast<int>(q.size(1));
    int Sq = static_cast<int>(q.size(2));
    int D = static_cast<int>(q.size(3));
    int H_kv = static_cast<int>(k.size(1));
    int Skv = static_cast<int>(k.size(2));
    TORCH_CHECK(k.size(0) == B && v.size(0) == B && out.size(0) == B && grad_out.size(0) == B,
                "volta_native::flash_attn_bwd batch mismatch");
    TORCH_CHECK(v.size(1) == H_kv && H_kv > 0 && H_q % H_kv == 0,
                "volta_native::flash_attn_bwd head mismatch");
    TORCH_CHECK(v.size(2) == Skv && k.size(3) == D && v.size(3) == D,
                "volta_native::flash_attn_bwd shape mismatch");
    TORCH_CHECK(out.sizes() == q.sizes() && grad_out.sizes() == q.sizes(),
                "volta_native::flash_attn_bwd out/grad_out shape mismatch");
    TORCH_CHECK(lse.size(0) == B && lse.size(1) == H_q && lse.size(2) == Sq,
                "volta_native::flash_attn_bwd lse shape mismatch");
    TORCH_CHECK(D == 64 || D == 96 || D == 128,
                "volta_native::flash_attn_bwd supports head_dim in {64, 96, 128}");

    c10::cuda::CUDAGuard device_guard(q.device());
    at::Tensor q_c = ensure_fa_aligned_4d(q);
    at::Tensor k_c = ensure_fa_aligned_4d(k);
    at::Tensor v_c = ensure_fa_aligned_4d(v);
    at::Tensor out_c = ensure_fa_aligned_4d(out);
    at::Tensor do_c = ensure_fa_aligned_4d(grad_out);
    at::Tensor lse_c = lse.is_contiguous() ? lse : lse.contiguous();

    at::Tensor dq = at::empty({B, H_q, Sq, D}, q.options());
    at::Tensor dk = at::empty({B, H_kv, Skv, D}, k.options());
    at::Tensor dv = at::empty({B, H_kv, Skv, D}, v.options());

    if (B > 0 && H_q > 0 && Sq > 0 && Skv > 0) {
        at::Tensor delta = at::empty({B, H_q, Sq}, q.options().dtype(at::kFloat));
        float softmax_scale = scale_opt.has_value()
            ? static_cast<float>(*scale_opt)
            : (1.0f / std::sqrt(static_cast<float>(D)));
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();
        launch_volta_flash_attn_bwd_raw(
            reinterpret_cast<const uint16_t*>(q_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(k_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(v_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(out_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(do_c.data_ptr()),
            lse_c.data_ptr<float>(),
            delta.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(dq.data_ptr()),
            reinterpret_cast<uint16_t*>(dk.data_ptr()),
            reinterpret_cast<uint16_t*>(dv.data_ptr()),
            B, H_q, H_kv, Sq, Skv, D,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            v_c.stride(0), v_c.stride(1), v_c.stride(2),
            out_c.stride(0), out_c.stride(1), out_c.stride(2),
            do_c.stride(0), do_c.stride(1), do_c.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
            lse_c.stride(0), lse_c.stride(1),
            delta.stride(0), delta.stride(1),
            softmax_scale, is_bf16, is_causal, stream);
    } else {
        dq.zero_();
        dk.zero_();
        dv.zero_();
    }
    return std::make_tuple(dq, dk, dv);
}

}  // namespace
}  // namespace volta_native

TORCH_LIBRARY(volta_native, m) {
    m.def("bf16_mm(Tensor self, Tensor mat2) -> Tensor");
    m.def("bf16_addmm(Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1) -> Tensor");
    m.def("bf16_bmm(Tensor self, Tensor mat2) -> Tensor");
    m.def("fp8_gemm(Tensor self, Tensor mat2, Tensor scale_a, Tensor scale_b, int scale_mode, Tensor? bias=None, ScalarType? out_dtype=None) -> Tensor");
    m.def("quantize_per_tensor_fp8(Tensor x, Tensor scale, ScalarType output_type) -> Tensor");
    m.def("dequantize_per_tensor_fp8(Tensor x, Tensor scale, ScalarType output_type) -> Tensor");
    m.def("nvfp4_gemm(Tensor a, Tensor b, Tensor tensor_scale_a, Tensor tensor_scale_b, Tensor block_scale_a, Tensor block_scale_b, Tensor? bias=None, ScalarType? out_dtype=None, Tensor? alpha=None, bool hi_first=True) -> Tensor");
    m.def("nvfp4_bwd_dx(Tensor grad_out, Tensor weight_qdata, Tensor weight_scale, Tensor weight_block_scale, int orig_in, bool hi_first=True) -> Tensor");
    m.def("quantize_nvfp4(Tensor x, Tensor per_tensor_scale, float epsilon=0.0, bool pad_16x=False, bool hi_first=True) -> (Tensor, Tensor)");
    m.def("quantize_nvfp4_sr(Tensor x, Tensor per_tensor_scale, int seed=1, float epsilon=0.0, bool pad_16x=False, bool hi_first=True) -> (Tensor, Tensor)");
    m.def("dequantize_nvfp4(Tensor qx, Tensor per_tensor_scale, Tensor block_scales, ScalarType output_type, bool hi_first=True) -> Tensor");
    m.def("hadamard_transform_16(Tensor x, Tensor? signs=None) -> Tensor");
    m.def("flash_attn_fwd(Tensor q, Tensor k, Tensor v, bool is_causal=False, float? scale=None) -> (Tensor, Tensor)");
    m.def("flash_attn_fwd_infer(Tensor q, Tensor k, Tensor v, bool is_causal=False, float? scale=None) -> Tensor");
    m.def("flash_attn_bwd(Tensor grad_out, Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, bool is_causal=False, float? scale=None) -> (Tensor, Tensor, Tensor)");
    m.def("get_stats() -> int[]");
    m.def("reset_stats() -> ()");
    m.def("set_config(bool enabled, bool strict_mode, bool log_enabled) -> ()");
    m.def("is_sm70_device(int device_idx) -> bool");
    m.def("is_strict_mode() -> bool");
    m.def("record_sdpa_event(int event_type) -> ()");
    m.def("clear_caches() -> ()");
}

TORCH_LIBRARY_IMPL(volta_native, CUDA, m) {
    m.impl("bf16_mm", &volta_native::bf16_mm_impl);
    m.impl("bf16_addmm", &volta_native::bf16_addmm_impl);
    m.impl("bf16_bmm", &volta_native::bf16_bmm_impl);
    m.impl("fp8_gemm", &volta_native::fp8_gemm_op);
    m.impl("quantize_per_tensor_fp8", &volta_native::quantize_per_tensor_fp8_op);
    m.impl("dequantize_per_tensor_fp8", &volta_native::dequantize_per_tensor_fp8_op);
    m.impl("nvfp4_gemm", &volta_native::nvfp4_gemm_op);
    m.impl("nvfp4_bwd_dx", &volta_native::nvfp4_bwd_dx_op);
    m.impl("quantize_nvfp4", &volta_native::quantize_nvfp4_op);
    m.impl("quantize_nvfp4_sr", &volta_native::quantize_nvfp4_sr_op);
    m.impl("dequantize_nvfp4", &volta_native::dequantize_nvfp4_op);
    m.impl("hadamard_transform_16", &volta_native::hadamard_transform_16_op);
    m.impl("flash_attn_fwd", &volta_native::flash_attn_fwd_op);
    m.impl("flash_attn_fwd_infer", &volta_native::flash_attn_fwd_infer_op);
    m.impl("flash_attn_bwd", &volta_native::flash_attn_bwd_op);
}

TORCH_LIBRARY_IMPL(volta_native, CatchAll, m) {
    m.impl("get_stats", &volta_native::get_stats_op);
    m.impl("reset_stats", &volta_native::reset_stats_op);
    m.impl("set_config", &volta_native::set_config_op);
    m.impl("is_sm70_device", &volta_native::is_sm70_device_op);
    m.impl("is_strict_mode", &volta_native::is_strict_mode_op);
    m.impl("record_sdpa_event", &volta_native::record_sdpa_event_op);
    m.impl("clear_caches", &volta_native::clear_scratch_workspaces_op);
}

TORCH_LIBRARY_IMPL(aten, CUDA, m) {
    m.impl("mm", &volta_native::aten_mm_cuda_override);
    m.impl("addmm", &volta_native::aten_addmm_cuda_override);
    m.impl("bmm", &volta_native::aten_bmm_cuda_override);
    m.impl("_scaled_mm", &volta_native::aten_scaled_mm_cuda_override);
    m.impl("_scaled_mm_v2", &volta_native::aten_scaled_mm_v2_cuda_override);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Module load registers TORCH_LIBRARY and TORCH_LIBRARY_IMPL hooks.
}
