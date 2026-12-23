// src/kernels/cuda/tp_rows_i8.cu - packing a prompt chunk's partial sums for the other card, and their sum (tp_rows_i8.hpp).
#include "basalt/kernels/tp_rows_i8.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_rows_i8.cuh"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;

// A block a row. A thread holds eight values, four neighbouring threads a group of 32.
__global__ void __launch_bounds__(kThreads) tp_i8_pack_rows_kernel(const float* __restrict__ y, uint8_t* __restrict__ out, int width) {
    pdl_launch_dependents();
    pdl_wait();
    const int n8 = width / 8;
    const float4* y4 = reinterpret_cast<const float4*>(y + (size_t) blockIdx.x * width);
    uint8_t* row = out + (size_t) blockIdx.x * tp_i8_row_bytes(width);
    uint16_t* scales = reinterpret_cast<uint16_t*>(row + width);
    for (int i = threadIdx.x; i < n8; i += kThreads) {   // n8 is a multiple of 4: a group's threads leave together
        const float4 a = y4[2 * i], b = y4[2 * i + 1];
        float s = 0.f;
        reinterpret_cast<uint2*>(row)[i] = tp_i8_row_codes(a, b, s);
        if ((i & 3) == 0) scales[i >> 2] = bf16_from_f32(s);   // exact: s is a BF16 value
    }
}

void check(const char* what, int rows, int width) {
    if (width > 0 && width % 32 == 0) return;
    basalt::log::error("basalt tp", "%s: %d rows of %d", what, rows, width);
    std::exit(1);
}

}  // namespace

void tp_i8_pack_rows(const float* y, uint8_t* out, int rows, int width, void* stream) {
    if (rows <= 0) return;
    check("tp_i8_pack_rows", rows, width);
    launch_pdl(tp_i8_pack_rows_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, y, out, width);
}

}  // namespace basalt::kernels
