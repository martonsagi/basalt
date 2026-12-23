#pragma once
// include/basalt/kernels/tp_rows_i8.hpp - a prompt chunk's partial sums as they cross between two tensor-parallel cards: a row of
// `width` FP32 values as int8 codes, then a BF16 scale per 32 values.
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Bytes of one packed row; `width` is a multiple of 32.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr size_t tp_i8_row_bytes(int width) { return (size_t) width + (size_t) width / 16; }

/// y [rows][width] FP32 to packed rows. A row's bytes depend on that row alone.
void tp_i8_pack_rows(const float* y, uint8_t* out, int rows, int width, void* stream);

}  // namespace basalt::kernels
