// src/kernels/cpu/nvfp4_avx512.cpp - see include/strata/kernels/cpu/nvfp4_avx512.hpp.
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
#include "strata/kernels/cpu/nvfp4_avx512.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace strata::kernels::cpu {
namespace {

struct BlockNvfp4 {   // ggml's block_nvfp4
    uint8_t d[4];     // UE4M3 scale per 16-element sub-block
    uint8_t qs[32];   // sub-block s: byte 8s + j holds element j (low nibble) and j + 8 (high nibble)
};
struct BlockQ8_0 {    // ggml's block_q8_0
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockNvfp4) == 36, "block_nvfp4 is 36 bytes");
static_assert(sizeof(BlockQ8_0) == 34, "block_q8_0 is 34 bytes");

// ggml_ue4m3_to_fp32 (ggml-impl.h), the same expressions: value * 0.5 (the kvalues are twice E2M1)
float ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) raw = ldexpf((float) man, -9);
    else raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}
struct Ue4m3Table {
    float v[256];
    Ue4m3Table() { for (int i = 0; i < 256; ++i) v[i] = ue4m3((uint8_t) i); }
};
const float* ue_table() {
    static const Ue4m3Table t;
    return t.v;
}

// ggml's hsum_float_8
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// kvalues_fp4 + 12 by code, repeated in every 16 bytes
inline __m512i code_lut() {
    return _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
}

// The 16 code bytes at p and at q as 64 values + 12: [p low nibbles | p high | q low | q high].  With VBMI one byte
// permute over the 64-byte table, which reads only the low 6 bits of an index (the table repeats every 16); without
// it the nibble is masked first and looked up in-lane.
template <bool VBMI>
inline __m512i codes(const uint8_t* p, const uint8_t* q, __m512i lut) {
    __m512i w = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) p));
    w = _mm512_mask_broadcast_i32x4(w, 0xFF00, _mm_loadu_si128((const __m128i*) q));
    w = _mm512_mask_srli_epi16(w, 0xFF00FF00, w, 4);
    if constexpr (VBMI) return _mm512_permutexvar_epi8(w, lut);
    else return _mm512_shuffle_epi8(lut, _mm512_and_si512(w, _mm512_set1_epi8(0x0f)));
}

// Sixteen lane scales: ue(a) at the lanes 0, 1, 4, 5, ue(b) at 2, 3, 6, 7, ue(c) and ue(e) the same in 8-15 - the
// sub-block of each lane's four elements
inline __m512 scales(const float* ue, uint8_t a, uint8_t b, uint8_t c, uint8_t e) {
    __m512 u = _mm512_set1_ps(ue[a]);
    u = _mm512_mask_broadcastss_ps(u, 0x00CC, _mm_load_ss(ue + b));
    u = _mm512_mask_broadcastss_ps(u, 0x3300, _mm_load_ss(ue + c));
    return _mm512_mask_broadcastss_ps(u, 0xCC00, _mm_load_ss(ue + e));
}

// back to ggml's lane order (0, 1, 4, 5, 2, 3, 6, 7 swaps with itself)
inline __m256 ggml_order(const __m256 v) {
    return _mm256_permutevar8x32_ps(v, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
}

// One row: lanes 0-7 the first half block (sub-blocks 0-1, activations y0), 8-15 the second (2-3, y1); ggml's two
// FMAs per block in a 256-bit accumulator.
template <int NT, bool VBMI>
void dots1(const BlockNvfp4* x, int nb, const Nvfp4Act* const* a, float* out) {
    const float* ue = ue_table();
    const __m512i lut = code_lut();
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m512i w = codes<VBMI>(x[ib].qs, x[ib].qs + 16, lut);
        const __m512 u = scales(ue, x[ib].d[0], x[ib].d[1], x[ib].d[2], x[ib].d[3]);
        for (int t = 0; t < NT; ++t) {
            const __m512i y = _mm512_load_si512((const void*) (a[t]->q + 64 * ib));
            const __m512i c = _mm512_load_si512((const void*) (a[t]->c + 16 * ib));
            const __m512 f = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(c, w, y));
            const __m512 yd = _mm512_mask_broadcastss_ps(_mm512_set1_ps(a[t]->d[2 * ib]), 0xFF00,
                                                         _mm_load_ss(a[t]->d + 2 * ib + 1));
            const __m512 s = _mm512_mul_ps(u, yd);   // s0, s1 | s2, s3
            acc[t] = _mm256_fmadd_ps(_mm512_castps512_ps256(s), _mm512_castps512_ps256(f), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm512_extractf32x8_ps(s, 1), _mm512_extractf32x8_ps(f, 1), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum_float_8(ggml_order(acc[t]));
}

// Two rows: lanes 0-7 row 0, 8-15 row 1, one half block at a time - ggml's two FMAs per block, for both rows at once.
template <int NT, bool VBMI>
void dots2(const BlockNvfp4* x0, const BlockNvfp4* x1, int nb, const Nvfp4Act* const* a, float* o0, float* o1) {
    const float* ue = ue_table();
    const __m512i lut = code_lut();
    __m512 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m512i wa = codes<VBMI>(x0[ib].qs, x1[ib].qs, lut);              // sub-blocks 0-1 of both rows
        const __m512i wb = codes<VBMI>(x0[ib].qs + 16, x1[ib].qs + 16, lut);    // 2-3
        const __m512 ua = scales(ue, x0[ib].d[0], x0[ib].d[1], x1[ib].d[0], x1[ib].d[1]);
        const __m512 ub = scales(ue, x0[ib].d[2], x0[ib].d[3], x1[ib].d[2], x1[ib].d[3]);
        for (int t = 0; t < NT; ++t) {
            const int8_t* q = a[t]->q + 64 * ib;
            const int32_t* c = a[t]->c + 16 * ib;
            const __m512i ya = _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i*) q));
            const __m512i yb = _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i*) (q + 32)));
            const __m512i ca = _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i*) c));
            const __m512i cb = _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i*) (c + 8)));
            const __m512 fa = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(ca, wa, ya));
            const __m512 fb = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(cb, wb, yb));
            acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(ua, _mm512_set1_ps(a[t]->d[2 * ib])), fa, acc[t]);
            acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(ub, _mm512_set1_ps(a[t]->d[2 * ib + 1])), fb, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        o0[t] = hsum_float_8(ggml_order(_mm512_castps512_ps256(acc[t])));
        o1[t] = hsum_float_8(ggml_order(_mm512_extractf32x8_ps(acc[t], 1)));
    }
}

template <bool VBMI>
void dots1_nt(const BlockNvfp4* x, int nb, const Nvfp4Act* const* a, int nt, float* out) {
    switch (nt) {
        case 1: dots1<1, VBMI>(x, nb, a, out); break;
        case 2: dots1<2, VBMI>(x, nb, a, out); break;
        case 3: dots1<3, VBMI>(x, nb, a, out); break;
        case 4: dots1<4, VBMI>(x, nb, a, out); break;
        case 5: dots1<5, VBMI>(x, nb, a, out); break;
        case 6: dots1<6, VBMI>(x, nb, a, out); break;
        case 7: dots1<7, VBMI>(x, nb, a, out); break;
        default: dots1<8, VBMI>(x, nb, a, out); break;
    }
}

template <bool VBMI>
void dots2_nt(const BlockNvfp4* x0, const BlockNvfp4* x1, int nb, const Nvfp4Act* const* a, int nt, float* o0,
              float* o1) {
    switch (nt) {
        case 1: dots2<1, VBMI>(x0, x1, nb, a, o0, o1); break;
        case 2: dots2<2, VBMI>(x0, x1, nb, a, o0, o1); break;
        case 3: dots2<3, VBMI>(x0, x1, nb, a, o0, o1); break;
        case 4: dots2<4, VBMI>(x0, x1, nb, a, o0, o1); break;
        case 5: dots2<5, VBMI>(x0, x1, nb, a, o0, o1); break;
        case 6: dots2<6, VBMI>(x0, x1, nb, a, o0, o1); break;
        case 7: dots2<7, VBMI>(x0, x1, nb, a, o0, o1); break;
        default: dots2<8, VBMI>(x0, x1, nb, a, o0, o1); break;
    }
}

// 07.10.2026: ggml's ue4m3_to_fp32 of 16 scale bytes at once - the same values as ue_table() for all 256 bytes
// (value * 0.5 = (1 + man/8) * 2^(exp - 8), so the fp32 exponent field is exp + 119; exp 0 is man * 2^-10)
inline __m512 ue16(__m128i bytes) {
    const __m512i x = _mm512_cvtepu8_epi32(bytes);
    const __m512i exp = _mm512_and_si512(_mm512_srli_epi32(x, 3), _mm512_set1_epi32(15));
    const __m512i man = _mm512_and_si512(x, _mm512_set1_epi32(7));
    const __m512 normal = _mm512_castsi512_ps(_mm512_or_si512(
        _mm512_slli_epi32(_mm512_add_epi32(exp, _mm512_set1_epi32(119)), 23), _mm512_slli_epi32(man, 20)));
    const __m512 sub = _mm512_mul_ps(_mm512_cvtepi32_ps(man), _mm512_set1_ps(1.0f / 1024.0f));
    const __m512 r = _mm512_mask_blend_ps(_mm512_cmpeq_epi32_mask(exp, _mm512_setzero_si512()), normal, sub);
    return _mm512_maskz_mov_ps(_mm512_cmpneq_epi32_mask(x, _mm512_set1_epi32(0x7F)), r);
}

inline uint32_t scale_bytes(const BlockNvfp4& b) {
    uint32_t v;
    std::memcpy(&v, b.d, 4);
    return v;
}

// 07.10.2026: two rows, two blocks at a time - lanes 0-7 row 0, 8-15 row 1, lane 4b + s within a row holding the
// whole sub-block s of block b. A sub-block's 8 code bytes are dwords 2s (elements 0-3 low, 8-11 high nibbles) and
// 2s + 1 (4-7, 12-15): the even and the odd dwords of the four blocks are two dword permutes, and their low and high
// nibbles the four VPDPBUSD operands, in the order of the prepared gy.
template <int NT>
void dots2g(const BlockNvfp4* x0, const BlockNvfp4* x1, int nb, const Nvfp4Act* const* a, float* o0, float* o1) {
    const __m512i lut = code_lut();
    const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i io = _mm512_add_epi32(ie, _mm512_set1_epi32(1));
    __m512 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
    for (int g = 0; g < nb / 2; ++g) {
        const BlockNvfp4* p0 = x0 + 2 * g;
        const BlockNvfp4* p1 = x1 + 2 * g;
        const __m512i A = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) p0[0].qs)),
                                             _mm256_loadu_si256((const __m256i*) p0[1].qs), 1);
        const __m512i B = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) p1[0].qs)),
                                             _mm256_loadu_si256((const __m256i*) p1[1].qs), 1);
        const __m512i E = _mm512_permutex2var_epi32(A, ie, B);
        const __m512i O = _mm512_permutex2var_epi32(A, io, B);
        const __m512i w0 = _mm512_permutexvar_epi8(E, lut);
        const __m512i w1 = _mm512_permutexvar_epi8(O, lut);
        const __m512i w2 = _mm512_permutexvar_epi8(_mm512_srli_epi16(E, 4), lut);
        const __m512i w3 = _mm512_permutexvar_epi8(_mm512_srli_epi16(O, 4), lut);
        const __m512 u = ue16(_mm_setr_epi32((int) scale_bytes(p0[0]), (int) scale_bytes(p0[1]),
                                             (int) scale_bytes(p1[0]), (int) scale_bytes(p1[1])));
        for (int t = 0; t < NT; ++t) {
            const Nvfp4Act* an = a[t];
            __m512i s = _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i*) an->gc[g]));
            s = _mm512_dpbusd_epi32(s, w0, _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i*) an->gy[g][0])));
            s = _mm512_dpbusd_epi32(s, w1, _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i*) an->gy[g][1])));
            s = _mm512_dpbusd_epi32(s, w2, _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i*) an->gy[g][2])));
            s = _mm512_dpbusd_epi32(s, w3, _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i*) an->gy[g][3])));
            const __m512 yd = _mm512_broadcast_f32x8(_mm256_load_ps(an->gyd[g]));
            acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(u, yd), _mm512_cvtepi32_ps(s), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        o0[t] = _mm512_mask_reduce_add_ps(0x00FF, acc[t]);
        o1[t] = _mm512_mask_reduce_add_ps(0xFF00, acc[t]);
    }
}

void dots2g_nt(const BlockNvfp4* x0, const BlockNvfp4* x1, int nb, const Nvfp4Act* const* a, int nt, float* o0,
               float* o1) {
    switch (nt) {
        case 1: dots2g<1>(x0, x1, nb, a, o0, o1); break;
        case 2: dots2g<2>(x0, x1, nb, a, o0, o1); break;
        case 3: dots2g<3>(x0, x1, nb, a, o0, o1); break;
        case 4: dots2g<4>(x0, x1, nb, a, o0, o1); break;
        case 5: dots2g<5>(x0, x1, nb, a, o0, o1); break;
        case 6: dots2g<6>(x0, x1, nb, a, o0, o1); break;
        case 7: dots2g<7>(x0, x1, nb, a, o0, o1); break;
        default: dots2g<8>(x0, x1, nb, a, o0, o1); break;
    }
}

bool use_dots2g() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_NVFP4_G");
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    }();
    return v;
}

bool has_vbmi() { return nvfp4_avx512_vbmi_ok(); }   // probed in expert_layout.cpp (no AVX-512 flags there)

}  // namespace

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
    if (has_vbmi()) dots1_nt<true>(x, n / 64, a, nt, out);
    else dots1_nt<false>(x, n / 64, a, nt, out);
}

void nvfp4_dots2(const uint8_t* row0, const uint8_t* row1, int n, const Nvfp4Act* const* a, int nt, float* o0, float* o1) {
    const auto* x0 = (const BlockNvfp4*) row0;
    const auto* x1 = (const BlockNvfp4*) row1;
    if (has_vbmi() && n % 128 == 0 && use_dots2g()) dots2g_nt(x0, x1, n / 64, a, nt, o0, o1);
    else if (has_vbmi()) dots2_nt<true>(x0, x1, n / 64, a, nt, o0, o1);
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

}  // namespace strata::kernels::cpu
