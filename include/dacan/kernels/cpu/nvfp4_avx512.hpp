// include/dacan/kernels/cpu/nvfp4_avx512.hpp - 28.09.2026: NVFP4 expert rows against Q8_0 activations on AVX-512
// VNNI, for several tokens at once.
//
// ggml-cpu computes an NVFP4 x Q8_0 dot on x86 with its AVX2 kernel only, one token per call - so a verify window's
// CPU experts decoded every row's 4-bit codes again for each of the window's tokens, at ~1.6 GB/s per core.  Here a
// row's codes are decoded once (64 per 512-bit register) and each token's share of a block is one VPDPBUSD against
// its activations, prepared once per call (the 64 bytes of a block in one aligned load, the Q8_0 scales as floats).
// 07.10.2026: two rows per register - the 32 codes of a half block of both rows, decoded by one byte permute into
// code + 12 (a non-negative byte, so no sign pass), the +12 taken back by the activations' prepared sums.
// The float side is ggml's AVX2 kernel exactly: the same int32 sum of four products per lane, the same scale
// products, the same eight-lane accumulator with the same two FMAs per block in the same order, the same horizontal
// sum - so every value is bitwise ggml_vec_dot_nvfp4_q8_0's (nvfp4_parity checks it against ggml itself).
// 07.10.2026: dots2g - every 32-bit lane holds a whole 16-element sub-block of two blocks of two rows, four
// VPDPBUSD in a row build its exact int32 sum, and the float conversion, the scale product and the FMA happen
// once per sub-block instead of once per four elements: about half the per-token instructions. The float sums
// go in another order than ggml's (not bitwise any more; within 2e-5 of a double reference, the old path 1.6e-5).
// It takes nvfp4_dots2 for rows of a multiple of 128 elements on CPUs with VBMI; DACAN_NVFP4_G=0 keeps the old.
#pragma once

#include <cstdint>

namespace dacan::kernels::cpu {

/// AVX-512 F/BW/VL/DQ/VNNI and F16C present (the caller keeps ggml-cpu's path otherwise).  Both probes live in
/// expert_layout.cpp, compiled without AVX-512.
bool nvfp4_avx512_ok() noexcept;
/// ... and AVX512-VBMI (the byte-permute decode; DACAN_NO_VBMI=1 answers no).
bool nvfp4_avx512_vbmi_ok() noexcept;

/// One token's Q8_0 activation of up to kNvfp4MaxN elements, laid out for the kernel.  25.10.2026: 8192 (was
/// 4096) - MiniMax-M3's gate/up rows are 6144 wide (src/m3); only the struct grows, the kernels take any multiple
/// of 64 up to it.
constexpr int kNvfp4MaxN = 8192;
struct alignas(64) Nvfp4Act {
    int8_t q[kNvfp4MaxN];        // the Q8_0 quants, each 32-byte block as its 8-byte groups 0, 2, 1, 3
    int32_t c[kNvfp4MaxN / 4];   // -12 x the sum of each four of q (the codes' +12, taken back)
    float d[kNvfp4MaxN / 32];    // the Q8_0 block scales as floats
    // dots2g's layout, per group of two blocks (128 elements): gy[g][k] is VPDPBUSD k's 32 bytes - lane 4b + s
    // (block b of the group, sub-block s) holds the elements 64b + 16s + 4k .. +3; gc = -12 x the sum of the
    // lane's 16 elements; gyd = the Q8_0 scale of the 32-element block the sub-block lies in
    int8_t gy[kNvfp4MaxN / 128][4][32];
    int32_t gc[kNvfp4MaxN / 128][8];
    float gyd[kNvfp4MaxN / 128][8];
};
/// From ggml's block_q8_0 row (`n` a multiple of 64, <= kNvfp4MaxN).
void nvfp4_prepare(const void* act_q8_0, int n, Nvfp4Act* out);

/// out[t] = row . a[t] for `nt` (1..8) prepared activations: ggml's block_nvfp4 row of `n` elements.
void nvfp4_dots(const uint8_t* row, int n, const Nvfp4Act* const* a, int nt, float* out);
/// The same for two rows at once (an expert's gate and up rows, two down rows): o0[t], o1[t] - the fast form.
void nvfp4_dots2(const uint8_t* row0, const uint8_t* row1, int n, const Nvfp4Act* const* a, int nt, float* o0, float* o1);

/// Convenience forms on raw Q8_0 rows (prepare, then the above) - for tests.
void nvfp4_row_dots(const uint8_t* row, int n, const void* const* act, int nt, float* out);
void nvfp4_row2_dots(const uint8_t* row0, const uint8_t* row1, int n, const void* const* act, int nt, float* o0,
                     float* o1);

}  // namespace dacan::kernels::cpu
