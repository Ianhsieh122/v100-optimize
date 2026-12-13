#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>

namespace volta_native {

struct VoltaTelemetry {
    std::atomic<uint64_t> bf16_mm_calls{0};
    std::atomic<uint64_t> bf16_addmm_calls{0};
    std::atomic<uint64_t> bf16_bmm_calls{0};
    std::atomic<uint64_t> fp8_scaled_mm_calls{0};
    std::atomic<uint64_t> nvfp4_mm_calls{0};
    std::atomic<uint64_t> sdpa_calls{0};
    std::atomic<uint64_t> passthrough_non_sm70_calls{0};
    std::atomic<uint64_t> passthrough_other_dtype_calls{0};
    std::atomic<uint64_t> fallback_calls{0};
    std::atomic<uint64_t> fp8_quant_calls{0};
    std::atomic<uint64_t> fp8_dequant_calls{0};
    std::atomic<uint64_t> nvfp4_quant_calls{0};
    std::atomic<uint64_t> nvfp4_dequant_calls{0};
};

struct VoltaConfig {
    std::atomic<bool> enabled;
    std::atomic<bool> strict_mode;
    std::atomic<bool> log_enabled;

    VoltaConfig() : enabled(true), strict_mode(false), log_enabled(false) {
        const char* disable_env = std::getenv("VOLTA_NATIVE_DISABLE");
        if (disable_env && disable_env[0] == '1') {
            enabled.store(false, std::memory_order_relaxed);
        }
        const char* strict_env = std::getenv("VOLTA_NATIVE_STRICT");
        if (strict_env && strict_env[0] == '1') {
            strict_mode.store(true, std::memory_order_relaxed);
        }
        const char* log_env = std::getenv("VOLTA_NATIVE_LOG");
        if (log_env && log_env[0] == '1') {
            log_enabled.store(true, std::memory_order_relaxed);
        }
    }
};

inline VoltaTelemetry& get_telemetry() {
    static VoltaTelemetry instance;
    return instance;
}

inline VoltaConfig& get_config() {
    static VoltaConfig instance;
    return instance;
}

// Fast lock-free per-device sm_70 capability cache (supports up to 32 GPUs).
inline bool is_device_sm70(int device_idx) {
    if (device_idx < 0 || device_idx >= 32) {
        return false;
    }
    static std::atomic<int8_t> cache[32] = {
        -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1
    };
    int8_t cached = cache[device_idx].load(std::memory_order_acquire);
    if (cached >= 0) {
        return cached == 1;
    }
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, device_idx);
    if (err != cudaSuccess) {
        return false;
    }
    int8_t is_70 = (prop.major == 7 && prop.minor == 0) ? 1 : 0;
    cache[device_idx].store(is_70, std::memory_order_release);
    return is_70 == 1;
}

}  // namespace volta_native
