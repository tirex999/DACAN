// src/kernels/cpu/down_iq_parity.cpp - native_down_rows' i-quant down dispatch (DACAN 08.12.2026): on an AVX-512
// CPU an i-quant down format (IQ4_XS, type 23, here) must go through iq512_rows and match that kernel bit for bit;
// ggml's per-token vec_dot is the accuracy reference.  Geometry 2048/512 (the Qwen4 small profile): an i-quant
// block is 256 values, so n_ff must be a whole number of blocks (the full profile's 640 is not).
#include "dacan/kernels/cpu/native_expert.hpp"
#include "dacan/kernels/cpu/expert_layout.hpp"
#include "dacan/kernels/cpu/iq_avx512.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = dacan::kernels::cpu;

int main() {
    constexpr int H = 2048, FF = 512, NT = 8;
    ggml_cpu_init();
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(12, 23, H, FF, f, err)) {
        std::printf("native_fmt: %s\n", err.c_str());
        return 1;
    }
    if (!cpu::cpu_avx512_ok()) {
        std::printf("down_iq_parity: no AVX-512 on this CPU, nothing to check\n");
        return 0;
    }
    std::vector<uint8_t> blob(f.bytes, 0);
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto* t12 = ggml_get_type_traits_cpu((ggml_type) 12);
    const auto* t23 = ggml_get_type_traits_cpu((ggml_type) 23);
    std::vector<float> xs((size_t) H);
    for (int r = 0; r < FF; ++r) {
        for (auto& v : xs) v = nd(rng) * (1.f + (float) (r % 7));
        t12->from_float(xs.data(), blob.data() + (size_t) r * f.gu_row, H);
        t12->from_float(xs.data(), blob.data() + f.up_off + (size_t) r * f.gu_row, H);
    }
    xs.resize((size_t) FF);
    for (int r = 0; r < H; ++r) {
        for (auto& v : xs) v = nd(rng) * (1.f + (float) (r % 7));
        t23->from_float(xs.data(), blob.data() + f.down_off + (size_t) r * f.d_row, FF);
    }
    std::vector<std::vector<uint8_t>> hq((size_t) NT, std::vector<uint8_t>(f.h_bytes));
    std::vector<std::vector<float>> hv((size_t) NT, std::vector<float>((size_t) FF));
    std::vector<const void*> hp((size_t) NT);
    for (int t = 0; t < NT; ++t) {
        for (auto& v : hv[(size_t) t]) v = nd(rng);
        cpu::native_quant_h(f, hv[(size_t) t].data(), hq[(size_t) t].data());
        hp[(size_t) t] = hq[(size_t) t].data();
    }
    std::vector<float> got((size_t) NT * H), direct((size_t) NT * H), gml((size_t) NT * H);
    std::vector<float*> op((size_t) NT);
    for (int t = 0; t < NT; ++t) op[(size_t) t] = got.data() + (size_t) t * H;
    cpu::native_down_rows(f, blob.data(), hp.data(), NT, op.data(), 0, H);
    for (int t = 0; t < NT; ++t) op[(size_t) t] = direct.data() + (size_t) t * H;
    cpu::iq512_rows(23, blob.data() + f.down_off, f.d_row, FF, hp.data(), NT, op.data(), 0, H);
    size_t differ = 0;
    for (int t = 0; t < NT; ++t)
        for (int r = 0; r < H; ++r)
            differ += std::memcmp(&got[(size_t) t * H + r], &direct[(size_t) t * H + r], 4) != 0;
    const uint8_t* d0 = blob.data() + f.down_off;
    double num = 0.0, den = 0.0;   // iq_avx2_parity's aggregate rel: sum |a-b| / sum |b|
    for (int t = 0; t < NT; ++t) {
        for (int r = 0; r < H; ++r) {
            float s = 0.f;
            t23->vec_dot(FF, &s, 0, d0 + (size_t) r * f.d_row, 0, hp[(size_t) t], 0, 1);
            num += std::fabs((double) got[(size_t) t * H + r] - (double) s);
            den += std::fabs((double) s);
        }
    }
    const double r_ggml = num / (den + 1e-30);
    std::printf("down_iq_parity: IQ4_XS down rows, native_down_rows vs iq512_rows: %zu of %d values differ in any "
                "bit; vs ggml vec_dot rel %.2e\n",
                differ, NT * H, r_ggml);
    return differ != 0 || !(r_ggml <= 1e-5) ? 1 : 0;
}
