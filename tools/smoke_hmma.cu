#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Probe kernel:
// mode 0: row.col
// mode 1: row.row
// mode 2: col.col
// mode 3: col.row
// Each thread loads its 4 A halfs from a_in[lane * 4 + 0..3],
// 4 B halfs from b_in[lane * 4 + 0..3],
// 8 C floats from c_in[lane * 8 + 0..7],
// executes mma.sync.aligned.m8n8k4, and writes d_out[lane * 8 + 0..7].
__global__ void smoke_mma_probe_kernel(
    const half* __restrict__ a_in,
    const half* __restrict__ b_in,
    const float* __restrict__ c_in,
    float* __restrict__ d_out,
    int mode
) {
    int lane = threadIdx.x & 31;
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(a_in + lane * 4 + 0);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(a_in + lane * 4 + 2);
    uint32_t b0 = *reinterpret_cast<const uint32_t*>(b_in + lane * 4 + 0);
    uint32_t b1 = *reinterpret_cast<const uint32_t*>(b_in + lane * 4 + 2);

    float c0 = c_in[lane * 8 + 0];
    float c1 = c_in[lane * 8 + 1];
    float c2 = c_in[lane * 8 + 2];
    float c3 = c_in[lane * 8 + 3];
    float c4 = c_in[lane * 8 + 4];
    float c5 = c_in[lane * 8 + 5];
    float c6 = c_in[lane * 8 + 6];
    float c7 = c_in[lane * 8 + 7];

    float d0, d1, d2, d3, d4, d5, d6, d7;

    if (mode == 0) {
        asm volatile(
            "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3, %4, %5, %6, %7}, "
            "{%8, %9}, {%10, %11}, "
            "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3),
              "=f"(d4), "=f"(d5), "=f"(d6), "=f"(d7)
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1),
              "f"(c0), "f"(c1), "f"(c2), "f"(c3),
              "f"(c4), "f"(c5), "f"(c6), "f"(c7)
        );
    } else if (mode == 1) {
        asm volatile(
            "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
            "{%0, %1, %2, %3, %4, %5, %6, %7}, "
            "{%8, %9}, {%10, %11}, "
            "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3),
              "=f"(d4), "=f"(d5), "=f"(d6), "=f"(d7)
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1),
              "f"(c0), "f"(c1), "f"(c2), "f"(c3),
              "f"(c4), "f"(c5), "f"(c6), "f"(c7)
        );
    } else if (mode == 2) {
        asm volatile(
            "mma.sync.aligned.m8n8k4.col.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3, %4, %5, %6, %7}, "
            "{%8, %9}, {%10, %11}, "
            "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3),
              "=f"(d4), "=f"(d5), "=f"(d6), "=f"(d7)
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1),
              "f"(c0), "f"(c1), "f"(c2), "f"(c3),
              "f"(c4), "f"(c5), "f"(c6), "f"(c7)
        );
    } else {
        asm volatile(
            "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
            "{%0, %1, %2, %3, %4, %5, %6, %7}, "
            "{%8, %9}, {%10, %11}, "
            "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3),
              "=f"(d4), "=f"(d5), "=f"(d6), "=f"(d7)
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1),
              "f"(c0), "f"(c1), "f"(c2), "f"(c3),
              "f"(c4), "f"(c5), "f"(c6), "f"(c7)
        );
    }

    d_out[lane * 8 + 0] = d0;
    d_out[lane * 8 + 1] = d1;
    d_out[lane * 8 + 2] = d2;
    d_out[lane * 8 + 3] = d3;
    d_out[lane * 8 + 4] = d4;
    d_out[lane * 8 + 5] = d5;
    d_out[lane * 8 + 6] = d6;
    d_out[lane * 8 + 7] = d7;
}

torch::Tensor smoke_mma_probe(torch::Tensor a_in, torch::Tensor b_in, torch::Tensor c_in, int64_t mode) {
    auto d_out = torch::empty({32, 8}, c_in.options());
    smoke_mma_probe_kernel<<<1, 32>>>(
        reinterpret_cast<const half*>(a_in.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(b_in.data_ptr<at::Half>()),
        c_in.data_ptr<float>(),
        d_out.data_ptr<float>(),
        static_cast<int>(mode)
    );
    return d_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("smoke_mma_probe", &smoke_mma_probe, "Volta mma.sync.m8n8k4 probe");
}
