// Internal row kernels shared by the VNNI and VNNI+VBMI translation units.
#pragma once
#include "dacan/kernels/cpu/nvfp4_avx512.hpp"

#include <immintrin.h>
#include <cmath>

namespace dacan::kernels::cpu {
// Called only after nvfp4_avx512_vbmi_ok() in nvfp4_avx512.cpp.
void nvfp4_dots_vbmi(const uint8_t* row, int n, const Nvfp4Act* const* a, int nt, float* out);
void nvfp4_dots2_vbmi(const uint8_t* row0, const uint8_t* row1, int n, const Nvfp4Act* const* a,
                      int nt, float* o0, float* o1);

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
}  // namespace
}  // namespace dacan::kernels::cpu
