// src/kernels/cpu/kq_avx512.cpp - Q4_K gate/up expert rows for several tokens at once on AVX-512 (DACAN 08.12.2026).
//
// The AVX-2 kernel (kq_avx2.cpp) is bit-exact with ggml-cpu's __AVX2__ dot: the weight decode happens once per
// block and every token runs ggml's integer chain and ggml's float operations in ggml's order.  This kernel decodes
// 64 bytes of qs per step instead of 32 (two of ggml's j steps at once, and both the scales permute and the q8 loads
// are 512-bit), but its 16-lane partial sums are folded back into ggml's 8 lanes with integer adds before any float
// conversion - integers cannot round, so from there the code is kq_avx2's line for line.  Each token's result is
// therefore ggml's to the bit as well, which native_expert_parity checks for 1..8 tokens.
#include "dacan/kernels/cpu/kq_avx512.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace dacan::kernels::cpu {
namespace {

constexpr int MAXT = 8;   // the verify window's tokens per group (kVerifyMaxT)

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
inline float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}

// ggml's hsum_float_8 (ggml-cpu/arch/x86/quants.c, the AVX2 / non-VNNI forms), verbatim
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// The six-bit scales of a Q4_K block, once unpacked as AVX-2 does, are 16 int16 (scales 0..7 in the low 128-bit
// half, repeated in the high half).  For a 512-bit step over j and j+1, the low nibbles of both 32-byte halves
// carry scales 2j then 2j+2, the high nibbles 2j+1 then 2j+3 (kq_avx2's scale_l/scale_h indices).
alignas(64) const uint16_t k_idx_l[2][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2},
    {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6}};
alignas(64) const uint16_t k_idx_h[2][32] = {
    {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3},
    {5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7}};
// q8_K lays the activations out as {low j=0, high j=0, low j=1, high j=1, ...}; one 512-bit step wants both lows
// (qwords 0-3 of v0 and of v1) or both highs (qwords 4-7) - ggml's own 32-byte loads, just gathered up front.
alignas(64) const uint64_t k_q8_l[8] = {0, 1, 2, 3, 8, 9, 10, 11};
alignas(64) const uint64_t k_q8_h[8] = {4, 5, 6, 7, 12, 13, 14, 15};

// ---- Q4_K x Q8_K (ggml_vec_dot_q4_K_q8_K, __AVX2__), two j steps per iteration
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m512i il0 = _mm512_load_si512((const void*) k_idx_l[0]);
    const __m512i il1 = _mm512_load_si512((const void*) k_idx_l[1]);
    const __m512i ih0 = _mm512_load_si512((const void*) k_idx_h[0]);
    const __m512i ih1 = _mm512_load_si512((const void*) k_idx_h[1]);
    const __m512i iq8l = _mm512_load_si512((const void*) k_q8_l);
    const __m512i iq8h = _mm512_load_si512((const void*) k_q8_h);
    __m256 acc[MAXT];
    __m128 acc_m[MAXT];
    for (int t = 0; t < nt; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        const __m512i sc512 = _mm512_zextsi256_si512(scales);
        __m512i scale_l[2], scale_h[2], q4l[2], q4h[2];
        const uint8_t* q4 = x[i].qs;
        const __m512i il[2] = {il0, il1}, ih[2] = {ih0, ih1};
        for (int jj = 0; jj < 2; ++jj) {
            scale_l[jj] = _mm512_permutexvar_epi16(il[jj], sc512);
            scale_h[jj] = _mm512_permutexvar_epi16(ih[jj], sc512);
            const __m512i q4bits = _mm512_loadu_si512((const void*) q4);
            q4 += 64;
            q4l[jj] = _mm512_and_si512(q4bits, m4);
            q4h[jj] = _mm512_and_si512(_mm512_srli_epi16(q4bits, 4), m4);
        }
        for (int t = 0; t < nt; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const int8_t* q8 = y->qs;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            __m512i sumi = _mm512_setzero_si512();
            for (int jj = 0; jj < 2; ++jj) {
                const __m512i v0 = _mm512_loadu_si512((const void*) q8);
                const __m512i v1 = _mm512_loadu_si512((const void*) (q8 + 64));
                q8 += 128;
                const __m512i q8l = _mm512_permutex2var_epi64(v0, iq8l, v1);
                __m512i p16l = _mm512_maddubs_epi16(q4l[jj], q8l);
                p16l = _mm512_madd_epi16(scale_l[jj], p16l);
                const __m512i q8h = _mm512_permutex2var_epi64(v0, iq8h, v1);
                __m512i p16h = _mm512_maddubs_epi16(q4h[jj], q8h);
                p16h = _mm512_madd_epi16(scale_h[jj], p16h);
                sumi = _mm512_add_epi32(sumi, _mm512_add_epi32(p16l, p16h));
            }
            // integers cannot round: this is ggml's 8-lane sumi exactly, and the rest is kq_avx2's float chain
            const __m256i s8 = _mm256_add_epi32(_mm512_castsi512_si256(sumi), _mm512_extracti64x4_epi64(sumi, 1));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s8), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q5_K x Q8_K (ggml_vec_dot_q5_K_q8_K, __AVX2__), two j steps of a block at once
//
// The fifth bits live in 32 bytes of qh for the whole block; ggml shifts a one-bit mask left by one per half step.
// A 512-bit step covers j and j+1, so the mask (and the shift) is variable per half: bit k for j, k+2 for j+1
// (k = 0, 4) - sllv/srlv on 16-bit lanes keep ggml's per-byte shift.  Scales: q5_0's halves carry scales 2j, 2j+2
// and q5_1's 2j+1, 2j+3, the same k4 pairs as Q4_K.
alignas(64) const uint16_t k_q5_scale[2][2][32] = {
    {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2},
     {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3}},
    {{4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6},
     {5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7}}};
alignas(64) const uint16_t k_q5_srl[2][2][32] = {
    {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2},
     {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3}},
    {{4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6},
     {5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7}}};
alignas(64) const uint64_t k_q5_ql_lo[8] = {0, 1, 2, 3, 8, 9, 10, 11};
alignas(64) const uint64_t k_q5_ql_hi[8] = {4, 5, 6, 7, 12, 13, 14, 15};

void q5k_dot(const block_q5_K* x, int nb, const void* const* act, int nt, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m512i mone = _mm512_set1_epi8(1);   // ggml's mone: one bit per byte, i.e. 0x0101 per 16-bit lane
    const __m512i iql = _mm512_load_si512((const void*) k_q5_ql_lo);   // same 32-byte gather as Q6_K
    const __m512i iqh = _mm512_load_si512((const void*) k_q5_ql_hi);
    const __m512i isc[2][2] = {{_mm512_load_si512((const void*) k_q5_scale[0][0]),
                                _mm512_load_si512((const void*) k_q5_scale[0][1])},
                               {_mm512_load_si512((const void*) k_q5_scale[1][0]),
                                _mm512_load_si512((const void*) k_q5_scale[1][1])}};
    const __m512i isr[2][2] = {{_mm512_load_si512((const void*) k_q5_srl[0][0]),
                                _mm512_load_si512((const void*) k_q5_srl[0][1])},
                               {_mm512_load_si512((const void*) k_q5_srl[1][0]),
                                _mm512_load_si512((const void*) k_q5_srl[1][1])}};
    __m256 acc[MAXT];
    float summs[MAXT];
    for (int t = 0; t < nt; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.f; }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);   // {d, dmin} open the block
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        const __m512i sc512 = _mm512_zextsi256_si512(scales);
        const __m512i hbits = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) x[i].qh));
        const uint8_t* q5 = x[i].qs;
        __m512i q5_0v[2], q5_1v[2], sc0[2], sc1[2];
        for (int st = 0; st < 2; ++st) {   // st: j = 2*st and 2*st + 1
            const __m512i q5bits = _mm512_loadu_si512((const void*) (q5 + 64 * st));   // ql first/second 64 bytes
            const __m512i q5l_0 = _mm512_and_si512(q5bits, m4);
            const __m512i h0 = _mm512_slli_epi16(
                _mm512_srlv_epi16(_mm512_and_si512(hbits, _mm512_sllv_epi16(mone, isr[st][0])), isr[st][0]), 4);
            q5_0v[st] = _mm512_add_epi8(q5l_0, h0);
            const __m512i q5l_1 = _mm512_and_si512(_mm512_srli_epi16(q5bits, 4), m4);
            const __m512i h1 = _mm512_slli_epi16(
                _mm512_srlv_epi16(_mm512_and_si512(hbits, _mm512_sllv_epi16(mone, isr[st][1])), isr[st][1]), 4);
            q5_1v[st] = _mm512_add_epi8(q5l_1, h1);
            sc0[st] = _mm512_permutexvar_epi16(isc[st][0], sc512);
            sc1[st] = _mm512_permutexvar_epi16(isc[st][1], sc512);
        }
        for (int t = 0; t < nt; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, _mm_setzero_si128()), _mm_setzero_si128());
            summs[t] += dmin * (float) _mm_extract_epi32(hsum, 0);
            const int8_t* q8 = y->qs;
            __m512i sumi = _mm512_setzero_si512();
            for (int st = 0; st < 2; ++st) {
                const __m512i v0 = _mm512_loadu_si512((const void*) q8);
                const __m512i v1 = _mm512_loadu_si512((const void*) (q8 + 64));
                q8 += 128;
                const __m512i q8_0 = _mm512_permutex2var_epi64(v0, iql, v1);
                const __m512i q8_1 = _mm512_permutex2var_epi64(v0, iqh, v1);
                __m512i p0 = _mm512_madd_epi16(sc0[st], _mm512_maddubs_epi16(q5_0v[st], q8_0));
                __m512i p1 = _mm512_madd_epi16(sc1[st], _mm512_maddubs_epi16(q5_1v[st], q8_1));
                sumi = _mm512_add_epi32(sumi, _mm512_add_epi32(p0, p1));
            }
            const __m256i s8 = _mm256_add_epi32(_mm512_castsi512_si256(sumi), _mm512_extracti64x4_epi64(sumi, 1));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s8), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q6_K x Q8_K (ggml_vec_dot_q6_K_q8_K, __AVX2__), both j steps of a block at once
//
// One 512-bit step covers ggml's j = 0 and j = 1: ql's two 32-byte halves are gathered per half (qwords 0-3 of the
// two 64-byte loads for q4bits1, qwords 4-7 for q4bits2), and the four q8 groups are gathered the same way, so
// every 512-bit lane is exactly one of ggml's 256-bit lanes.  Scales come through a permute: pair k of j0 and pair
// k of j1 for the same q4_k (ggml's get_scale_shuffle(is + k) at is = k and k + 4).
alignas(64) const uint16_t k_q6_scale[4][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9},
    {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
    {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13},
    {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15}};
alignas(64) const uint64_t k_q6_ql_lo[8] = {0, 1, 2, 3, 8, 9, 10, 11};
alignas(64) const uint64_t k_q6_ql_hi[8] = {4, 5, 6, 7, 12, 13, 14, 15};

void q6k_dot(const block_q6_K* x, int nb, const void* const* act, int nt, float* res) {
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m512i m12 = _mm512_set1_epi8(12);
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m512i m48 = _mm512_set1_epi8(48);
    const __m512i m192 = _mm512_set1_epi8((char) 0xC0);
    const __m512i iql = _mm512_load_si512((const void*) k_q6_ql_lo);
    const __m512i iqh = _mm512_load_si512((const void*) k_q6_ql_hi);
    const __m512i isc[4] = {_mm512_load_si512((const void*) k_q6_scale[0]),
                            _mm512_load_si512((const void*) k_q6_scale[1]),
                            _mm512_load_si512((const void*) k_q6_scale[2]),
                            _mm512_load_si512((const void*) k_q6_scale[3])};
    __m256 acc[MAXT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float xd = h2f(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const __m128i sc8 = _mm_loadu_si128((const __m128i*) x[i].scales);
        const __m512i sc512 = _mm512_zextsi256_si512(_mm256_cvtepi8_epi16(sc8));
        const __m512i v0 = _mm512_loadu_si512((const void*) ql);        // j0: q4bits1 | q4bits2
        const __m512i v1 = _mm512_loadu_si512((const void*) (ql + 64)); // j1: q4bits1 | q4bits2
        const __m512i q4bits1 = _mm512_permutex2var_epi64(v0, iql, v1);
        const __m512i q4bits2 = _mm512_permutex2var_epi64(v0, iqh, v1);
        const __m512i qhb = _mm512_loadu_si512((const void*) qh);
        const __m512i q4h_0 = _mm512_slli_epi16(_mm512_and_si512(qhb, m3), 4);
        const __m512i q4h_1 = _mm512_slli_epi16(_mm512_and_si512(qhb, m12), 2);
        const __m512i q4h_2 = _mm512_and_si512(qhb, m48);
        const __m512i q4h_3 = _mm512_srli_epi16(_mm512_and_si512(qhb, m192), 2);
        const __m512i q4_0 = _mm512_or_si512(_mm512_and_si512(q4bits1, m15), q4h_0);
        const __m512i q4_1 = _mm512_or_si512(_mm512_and_si512(q4bits2, m15), q4h_1);
        const __m512i q4_2 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q4bits1, 4), m15), q4h_2);
        const __m512i q4_3 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q4bits2, 4), m15), q4h_3);
        __m512i sc[4];
        for (int k = 0; k < 4; ++k) sc[k] = _mm512_permutexvar_epi16(isc[k], sc512);
        for (int t = 0; t < nt; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            const int8_t* q8 = y->qs;
            const __m512i g0 = _mm512_loadu_si512((const void*) q8);         // q8_0(j0) | q8_1(j0)
            const __m512i g1 = _mm512_loadu_si512((const void*) (q8 + 64));  // q8_2(j0) | q8_3(j0)
            const __m512i g2 = _mm512_loadu_si512((const void*) (q8 + 128));
            const __m512i g3 = _mm512_loadu_si512((const void*) (q8 + 192));
            const __m512i q8_0 = _mm512_permutex2var_epi64(g0, iql, g2);
            const __m512i q8_1 = _mm512_permutex2var_epi64(g0, iqh, g2);
            const __m512i q8_2 = _mm512_permutex2var_epi64(g1, iql, g3);
            const __m512i q8_3 = _mm512_permutex2var_epi64(g1, iqh, g3);
            __m512i p0 = _mm512_madd_epi16(sc[0], _mm512_maddubs_epi16(q4_0, q8_0));
            __m512i p1 = _mm512_madd_epi16(sc[1], _mm512_maddubs_epi16(q4_1, q8_1));
            __m512i p2 = _mm512_madd_epi16(sc[2], _mm512_maddubs_epi16(q4_2, q8_2));
            __m512i p3 = _mm512_madd_epi16(sc[3], _mm512_maddubs_epi16(q4_3, q8_3));
            __m512i sumi = _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3));
            // the -32 offset of the 6-bit codes, as in ggml: 32 * sum(scales * q8 block sums)
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i scales_16 = _mm256_cvtepi8_epi16(sc8);
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            const __m256i s8 = _mm256_sub_epi32(
                _mm256_add_epi32(_mm512_castsi512_si256(sumi), _mm512_extracti64x4_epi64(sumi, 1)), q8sclsub);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s8), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]);
}

void dot_rows(int type, const uint8_t* row, int n, const void* const* act, int nt, float* res) {
    switch (type) {
        case 12: q4k_dot((const block_q4_K*) row, n / QK_K, act, nt, res); break;
        case 13: q5k_dot((const block_q5_K*) row, n / QK_K, act, nt, res); break;
        case 14: q6k_dot((const block_q6_K*) row, n / QK_K, act, nt, res); break;
        default: break;
    }
}

}  // namespace

void bf16_rows_dot_multi_512(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    // Each row is read once for all `nt` (<= 8) tokens, as in kq_avx2.cpp; 32 BF16 weights per step.
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) cols;
        __m512 acc[8];
        for (int t = 0; t < nt; ++t) acc[t] = _mm512_setzero_ps();
        int c = 0;
        for (; c + 16 <= cols; c += 16) {
            const __m256i h = _mm256_loadu_si256((const __m256i*) (wr + c));
            const __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
            for (int t = 0; t < nt; ++t) acc[t] = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + (size_t) t * cols + c), acc[t]);
        }
        for (int t = 0; t < nt; ++t) {
            float s = _mm512_reduce_add_ps(acc[t]);
            for (int cc = c; cc < cols; ++cc) {   // cols % 16 != 0 on no model we ship; kept for the same reason kq_avx2 has it
                const uint32_t b = (uint32_t) wr[cc] << 16;
                float f;
                std::memcpy(&f, &b, 4);
                s += f * x[(size_t) t * cols + cc];
            }
            out[(size_t) t * rows + r] = s;
        }
    }
}

void kq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float g[MAXT], u[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, blob + (size_t) r * gu_row, n, act + t0, m, g);
            dot_rows(type, blob + up_off + (size_t) r * gu_row, n, act + t0, m, u);
            // native_gu_rows' own SwiGLU expression: the same bits as the per-token ggml path
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

void kq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float s[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, w + (size_t) r * row_bytes, n, act + t0, m, s);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
        }
    }
}

}  // namespace dacan::kernels::cpu
