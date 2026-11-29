// src/kernels/cpu/nvfp4_avx512.cpp - see include/dacan/kernels/cpu/nvfp4_avx512.hpp.
//
// ggml's AVX2 kernel, per 64-element block ib of a row and one token (y = its Q8_0 blocks 2ib and 2ib+1):
//     q4_01 = the 32 codes of sub-blocks 0-1 as int8 values (kvalues_fp4), q4_23 those of sub-blocks 2-3
//     p_1 = madd(maddubs(|q4_01|, sign(y0, q4_01)), 1)   - eight int32 lanes, lane i = the four products 4i..4i+3
//     p_2 = the same for q4_23 and y1
//     accum = fma([s0 x4 | s1 x4], float(p_1), accum);  accum = fma([s2 x4 | s3 x4], float(p_2), accum)
//       with s_k = ue4m3(d[k]) * fp16(y[2ib + k/2].d)
//     result = hsum_float_8(accum)
// The products are small (|value| <= 12, |q8| <= 127), so every int32 lane is the exact sum of its four products.
// 07.10.2026: the codes go in as value + 12 (0..24, an unsigned byte for VPDPBUSD as it is), and the lane starts
// from -12 x the sum of its four activations instead of zero - the same exact sum, with no sign pass per token.
// A half block's 16 code bytes give 32 codes: their low nibbles are the elements 0-7 and 16-23 of the half, the
// high nibbles 8-15 and 24-31, so the kernel's lanes hold ggml's lanes 0, 1, 4, 5, 2, 3, 6, 7 (the activations are
// prepared in that order, and the lanes go back to ggml's order before the horizontal sum).  Two rows share a
// register: lanes 0-7 one row's half block, 8-15 the other's, for half the work per row.  The scale products are
// the same IEEE products lane by lane, and the floats go through the same FMAs in the same order.
#include "nvfp4_dots_impl.hpp"

#include <memory>

namespace dacan::kernels::cpu {
void nvfp4_prepare(const void* act_q8_0, int n, Nvfp4Act* out) {
    const auto* y = (const BlockQ8_0*) act_q8_0;
    const __m256i twelve = _mm256_set1_epi8(12);
    for (int b = 0; b < n / 32; ++b) {
        // the 8-byte groups 0, 2, 1, 3: the elements 0-7, 16-23, 8-15, 24-31, as a half block's codes come
        const __m256i q = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*) y[b].qs), 0xD8);
        _mm256_store_si256((__m256i*) (out->q + 32 * b), q);
        const __m256i s12 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), twelve, q);
        _mm256_store_si256((__m256i*) (out->c + 8 * b), _mm256_sub_epi32(_mm256_setzero_si256(), s12));
        out->d[b] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y[b].d)));   // GGML_CPU_FP16_TO_FP32 (F16C)
    }
    if (n % 128 != 0) return;
    // 07.10.2026: dots2g's layout - a group's four Q8_0 blocks as 32 dwords; VPDPBUSD k, lane 4b + s takes dword
    // 4(s & 1) + k of block 2b + (s >> 1), so k and k + 1 are one two-source dword permute
    const __m512i i01 = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29);
    const __m512i i23 = _mm512_add_epi32(i01, _mm512_set1_epi32(2));
    const __m512i twelve64 = _mm512_set1_epi8(12);
    for (int g = 0; g < n / 128; ++g) {
        const BlockQ8_0* b4 = y + 4 * g;
        const __m512i A = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) b4[0].qs)),
                                             _mm256_loadu_si256((const __m256i*) b4[1].qs), 1);
        const __m512i B = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) b4[2].qs)),
                                             _mm256_loadu_si256((const __m256i*) b4[3].qs), 1);
        const __m512i o01 = _mm512_permutex2var_epi32(A, i01, B);
        const __m512i o23 = _mm512_permutex2var_epi32(A, i23, B);
        _mm512_store_si512((__m512i*) out->gy[g][0], o01);
        _mm512_store_si512((__m512i*) out->gy[g][2], o23);
        const __m512i s = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), twelve64, o01), twelve64, o23);
        const __m256i cs = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
        _mm256_store_si256((__m256i*) out->gc[g], _mm256_sub_epi32(_mm256_setzero_si256(), cs));
        const float d0 = out->d[4 * g], d1 = out->d[4 * g + 1], d2 = out->d[4 * g + 2], d3 = out->d[4 * g + 3];
        _mm256_store_ps(out->gyd[g], _mm256_setr_ps(d0, d0, d1, d1, d2, d2, d3, d3));
    }
}

void nvfp4_dots(const uint8_t* row, int n, const Nvfp4Act* const* a, int nt, float* out) {
    const auto* x = (const BlockNvfp4*) row;
    if (nvfp4_avx512_vbmi_ok()) nvfp4_dots_vbmi(row, n, a, nt, out);
    else dots1_nt<false>(x, n / 64, a, nt, out);
}

void nvfp4_dots2(const uint8_t* row0, const uint8_t* row1, int n, const Nvfp4Act* const* a, int nt, float* o0, float* o1) {
    const auto* x0 = (const BlockNvfp4*) row0;
    const auto* x1 = (const BlockNvfp4*) row1;
    if (nvfp4_avx512_vbmi_ok()) nvfp4_dots2_vbmi(row0, row1, n, a, nt, o0, o1);
    else dots2_nt<false>(x0, x1, n / 64, a, nt, o0, o1);
}

void nvfp4_row_dots(const uint8_t* row, int n, const void* const* act, int nt, float* out) {
    thread_local const std::unique_ptr<Nvfp4Act[]> prep_own(new Nvfp4Act[8]);   // aligned new keeps the 64 bytes
    Nvfp4Act* const prep = prep_own.get();                                       // the aligned stores need (TLS alignment is the loader's)
    const Nvfp4Act* p[8];
    for (int t = 0; t < nt; ++t) { nvfp4_prepare(act[t], n, &prep[t]); p[t] = &prep[t]; }
    nvfp4_dots(row, n, p, nt, out);
}

void nvfp4_row2_dots(const uint8_t* row0, const uint8_t* row1, int n, const void* const* act, int nt, float* o0,
                     float* o1) {
    thread_local const std::unique_ptr<Nvfp4Act[]> prep_own(new Nvfp4Act[8]);   // aligned new keeps the 64 bytes
    Nvfp4Act* const prep = prep_own.get();                                       // the aligned stores need (TLS alignment is the loader's)
    const Nvfp4Act* p[8];
    for (int t = 0; t < nt; ++t) { nvfp4_prepare(act[t], n, &prep[t]); p[t] = &prep[t]; }
    nvfp4_dots2(row0, row1, n, p, nt, o0, o1);
}

}  // namespace dacan::kernels::cpu
