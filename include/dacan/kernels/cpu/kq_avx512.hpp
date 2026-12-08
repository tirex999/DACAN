// include/dacan/kernels/cpu/kq_avx512.hpp - AVX-512 multi-token dot products for the K-quant expert rows (Q4_K, 12;
// Q6_K, 14) against Q8_K activations, bit-exact against ggml-cpu's AVX2 vec_dot.  See src/kernels/cpu/kq_avx512.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace dacan::kernels::cpu {

/// Q4_K (12), Q5_K (13), Q6_K (14).  Q5_1 (7) and Q8_0 (8) stay on kq_avx2.cpp: their blocks are 32 values wide,
/// so a 512-bit vector can only span two blocks, and that changes ggml's float summation order (the AVX2 kernel is
/// already exact).
bool kq512_supported(int ggml_type) noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
void kq512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).
void kq512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

/// The routing-aware prefetch's BF16 router dot for `nt` <= 8 tokens (x: nt rows of cols, cols % 16 == 0 on the
/// models we ship; a scalar tail is there for the rest), out[t * rows + r].  An estimate only, as in kq_avx2.hpp.
void bf16_rows_dot_multi_512(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out);

}  // namespace dacan::kernels::cpu
