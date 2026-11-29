// Only the VBMI entry points are compiled with AVX512VBMI. The VNNI-only
// translation unit calls these after checking the independent CPUID bit.
#include "nvfp4_dots_impl.hpp"

#include <cstdlib>
#include <cstring>

namespace dacan::kernels::cpu {
namespace {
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
        const char* e = std::getenv("DACAN_NVFP4_G");
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    }();
    return v;
}

}  // namespace

void nvfp4_dots_vbmi(const uint8_t* row, int n, const Nvfp4Act* const* a, int nt, float* out) {
    dots1_nt<true>(reinterpret_cast<const BlockNvfp4*>(row), n / 64, a, nt, out);
}

void nvfp4_dots2_vbmi(const uint8_t* row0, const uint8_t* row1, int n, const Nvfp4Act* const* a,
                      int nt, float* o0, float* o1) {
    const auto* x0 = reinterpret_cast<const BlockNvfp4*>(row0);
    const auto* x1 = reinterpret_cast<const BlockNvfp4*>(row1);
    if (n % 128 == 0 && use_dots2g()) dots2g_nt(x0, x1, n / 64, a, nt, o0, o1);
    else dots2_nt<true>(x0, x1, n / 64, a, nt, o0, o1);
}
}  // namespace dacan::kernels::cpu
