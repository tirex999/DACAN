// src/kernels/cpu/kq512_q6k_parity.cpp - kq_avx512.cpp's Q5_K / Q6_K rows against ggml-cpu's vec_dot (the AVX2
// branch this build of ggml-cpu has), BIT FOR BIT, for 1..8 tokens; then the time of 4 tokens both ways.  Synthetic
// weights: random rows quantized by ggml's own from_float.  No GPU, no model; skipped (pass) without AVX-512.
#include "dacan/kernels/cpu/expert_layout.hpp"
#include "dacan/kernels/cpu/kq_avx512.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = dacan::kernels::cpu;

namespace {

// one ggml type: rows of random weights, 1..8 tokens against ggml's per-token dot, then 4-token timing
int check_type(int type) {
    constexpr int N = 2560, ROWS = 37, MAXT = 8;   // ROWS not a multiple of 4: the multi-row loops' tail
    const auto* tc = ggml_get_type_traits_cpu((ggml_type) type);
    const size_t rb = ggml_row_size((ggml_type) type, N);
    std::mt19937 rng(1408 + type);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> w((size_t) ROWS * rb);
    std::vector<float> xs((size_t) N);
    for (int r = 0; r < ROWS; ++r) {
        for (auto& v : xs) v = nd(rng) * (1.f + (float) (r % 5));
        tc->from_float(xs.data(), w.data() + (size_t) r * rb, N);
    }
    const ggml_type at = tc->vec_dot_type;
    std::vector<std::vector<uint8_t>> acts((size_t) MAXT, std::vector<uint8_t>(ggml_row_size(at, N)));
    const void* ap[MAXT];
    for (int t = 0; t < MAXT; ++t) {
        for (auto& v : xs) v = nd(rng);
        ggml_get_type_traits_cpu(at)->from_float(xs.data(), acts[(size_t) t].data(), N);
        ap[t] = acts[(size_t) t].data();
    }
    std::vector<float> ref((size_t) MAXT * ROWS), got((size_t) MAXT * ROWS);
    for (int t = 0; t < MAXT; ++t)
        for (int r = 0; r < ROWS; ++r)
            tc->vec_dot(N, &ref[(size_t) t * ROWS + r], 0, w.data() + (size_t) r * rb, 0, ap[t], 0, 1);
    size_t differ = 0;
    for (int nt = 1; nt <= MAXT; ++nt) {
        float* op[MAXT];
        for (int t = 0; t < nt; ++t) op[t] = got.data() + (size_t) t * ROWS;
        cpu::kq512_rows(type, w.data(), rb, N, ap, nt, op, 0, ROWS);
        for (int t = 0; t < nt; ++t)
            differ += std::memcmp(op[t], ref.data() + (size_t) t * ROWS, (size_t) ROWS * 4) != 0;
    }
    const int it = 30;
    float* op4[4] = {got.data(), got.data() + ROWS, got.data() + 2 * ROWS, got.data() + 3 * ROWS};
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < it; ++i) cpu::kq512_rows(type, w.data(), rb, N, ap, 4, op4, 0, ROWS);
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < it; ++i)
        for (int r = 0; r < ROWS; ++r)
            for (int t = 0; t < 4; ++t) tc->vec_dot(N, op4[t] + r, 0, w.data() + (size_t) r * rb, 0, ap[t], 0, 1);
    auto t2 = std::chrono::steady_clock::now();
    const double us_k = std::chrono::duration<double, std::micro>(t1 - t0).count() / it;
    const double us_g = std::chrono::duration<double, std::micro>(t2 - t1).count() / it;
    std::printf("  %s rows, AVX-512 multi-token vs ggml vec_dot: %zu of %d token-sets differ in any bit; 4 tokens "
                "one thread %.0f us vs ggml %.0f us (%.2fx)\n", ggml_type_name((ggml_type) type), differ,
                MAXT * (MAXT + 1) / 2, us_k, us_g, us_g / us_k);
    return differ ? 1 : 0;
}

}  // namespace

int main() {
    if (!cpu::cpu_avx512_ok()) {
        std::printf("kq512_q6k_parity: no AVX-512 on this CPU, nothing to check\n");
        return 0;
    }
    ggml_cpu_init();
    int failures = 0;
    for (const int type : {13, 14}) if (cpu::kq512_supported(type)) failures += check_type(type);
    std::printf("kq512_q6k_parity: %s\n", failures ? "FAILED" : "bit-identical");
    return failures ? 1 : 0;
}
