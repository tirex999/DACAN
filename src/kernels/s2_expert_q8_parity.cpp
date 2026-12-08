// src/kernels/s2_expert_q8_parity.cpp - the Q8_0 grouped expert kernel (the MTP drafter's routed layer,
// DACAN 08.12.2026) against a double-precision host reference (GPU, synthetic, no model).
//
//     build/s2_expert_q8_parity            the checks; exit 1 on any difference
//
// The tests do NOT need the model pack: random Q8_0 expert blobs are laid out exactly as tools/mtp_rt.py's
// `blob_of_q8` writes them ([gu codes | dn codes | gu d | dn d]), the activations are quantized here with the
// CPU's fp32-scale contract (`quantize_q8_0_scaled`), and `moe_group_resident` + `moe_grouped_s2_q8` are called
// the way mtp.cpp calls them.  Three things are checked:
//   1. every up row the gu kernel wrote against the host's double dot over the same blob row
//   2. the intermediate (SwiGLU + Q8_0 quantize) against the reference's quantized silu(gate)*up: codes within
//      one step, fp32 scales within a relative 2e-3 - the kernel's own arithmetic differs in last bits, so an
//      exact match is not the contract here
//   3. every sampled down row against a double dot over THE KERNEL'S OWN quantized intermediate, which is what
//      the down projection is supposed to consume
// Both activation paths run: fp32 scales (what mtp.cpp passes) and the fp16 `d` fallback (x_scales = nullptr).
#include "dacan/kernels/f16_bits.hpp"
#include "dacan/kernels/s2_expert_grouped.hpp"
#include "dacan/qwen_profile.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = dacan::kernels;

namespace {
constexpr int H = dacan::qwen::hidden;
constexpr int FF = dacan::qwen::expert_ff;
constexpr int NCH = H / 32, NCHD = FF / 32;
constexpr size_t ROW_GU8 = H, ROW_D8 = FF;
constexpr size_t SC_GU8 = H / 32, SC_D8 = FF / 32;
constexpr size_t O_D_CODES8 = 2ull * FF * ROW_GU8;
constexpr size_t O_GU_SCALES8 = O_D_CODES8 + (size_t) H * ROW_D8;
constexpr size_t O_D_SCALES8 = O_GU_SCALES8 + 2ull * FF * SC_GU8 * 2;
constexpr size_t BLOB8 = O_D_SCALES8 + (size_t) H * SC_D8 * 2;
static_assert(BLOB8 == 3ull * H * FF * 17 / 16, "the Q8_0 expert blob is 3*H*FF*17/16 bytes");
constexpr size_t XROW = (size_t) NCH * 34;

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
    return p;
}
template <typename T> void upload(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
}
template <typename T> std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

float f16f(const uint8_t* p) { return k::f32_from_f16((uint16_t) (p[0] | (p[1] << 8))); }
void put16(uint8_t* p, float f) {
    const uint16_t h = k::f16_from_f32(f);
    p[0] = (uint8_t) h;
    p[1] = (uint8_t) (h >> 8);
}

// Random Q8_0 weights in the blob_of_q8 layout: int8 codes, one fp16 d per 32 values in [1e-3, 3e-2].
void fill_blob(uint8_t* b, std::mt19937& rng) {
    for (size_t i = 0; i < O_D_CODES8 + (size_t) H * ROW_D8; ++i) b[i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    std::uniform_real_distribution<float> mag(1e-3f, 3e-2f);
    for (size_t i = O_GU_SCALES8; i < BLOB8; i += 2) put16(b + i, (rng() & 1 ? -1.0f : 1.0f) * mag(rng));
}

// The CPU's scaled contract (`quantize_q8_0_scaled` / cpu/expert.cpp): s = amax/127 in fp32, reciprocal
// multiply, t + copysign(0.5, t) truncated toward zero, clamp +-127.  The fp16 d is written as well so the
// x_scales = nullptr path has its fallback block.
void quantize_scaled(const float* x, int n, uint8_t* blocks, float* scales) {
    for (int c = 0; c < n / 32; ++c) {
        const float* xb = x + (size_t) c * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        scales[c] = s;
        uint8_t* out = blocks + (size_t) c * 34;
        put16(out, s);
        for (int i = 0; i < 32; ++i) {
            const float t = xb[i] * inv;
            const float r = t + (t >= 0.f ? 0.5f : -0.5f);
            int v = (int) r;
            v = v < -127 ? -127 : (v > 127 ? 127 : v);
            out[2 + i] = (uint8_t) (int8_t) v;
        }
    }
}

// Double dot of one Q8_0 weight row against one Q8_0 activation row.  `mag` receives sum |term|.
double row_ref(const uint8_t* codes, const uint8_t* scales, const uint8_t* xblocks, const float* xs, int n,
               double* mag) {
    double acc = 0.0, a = 0.0;
    for (int c = 0; c < n / 32; ++c) {
        const uint8_t* xb = xblocks + (size_t) c * 34;
        const double dx = xs ? (double) xs[c] : (double) f16f(xb);
        const double dw = (double) f16f(scales + (size_t) c * 2);
        const int8_t* w = (const int8_t*) (codes + (size_t) c * 32);
        const int8_t* q = (const int8_t*) (xb + 2);
        int s = 0;
        for (int e = 0; e < 32; ++e) s += (int) w[e] * (int) q[e];
        const double t = dw * dx * (double) s;
        acc += t;
        a += std::fabs(t);
    }
    *mag = a;
    return acc;
}

bool close_to(float got, double ref, double mag, double rel = 4e-5) {
    return std::isfinite(got) && std::fabs((double) got - ref) <= rel * mag + 1e-30;
}

struct Entry {
    const uint8_t* blob;   // host copy of the entry's blob
    int tok;               // activation row it reads
    int dst;               // output row it writes
};

// 1. every sampled UP row the kernel wrote (the swiglu kernel overwrites the gate half in place, so only the
//    up half of the scratch survives), against the host's double dot over the same blob row
void check_up_rows(const char* name, const float* gu, int cap, const std::vector<Entry>& ent,
                   const std::vector<uint8_t>& x, const std::vector<float>* xs) {
    long checked = 0, bad = 0;
    double worst = 0.0;
    for (size_t e = 0; e < ent.size(); ++e) {
        const uint8_t* b = ent[e].blob;
        const uint8_t* xrow = x.data() + (size_t) ent[e].tok * XROW;
        const float* xsr = xs ? xs->data() + (size_t) ent[e].tok * NCH : nullptr;
        long ent_bad = 0;
        for (int r = 0; r < FF; r += 5) {
            const int i = 2 * r + 1;   // up row
            double mag;
            const double ref = row_ref(b + (size_t) i * ROW_GU8, b + O_GU_SCALES8 + (size_t) i * SC_GU8 * 2, xrow,
                                       xsr, H, &mag);
            const float got = gu[(size_t) cap * FF + e * FF + (size_t) r];
            ++checked;
            if (!close_to(got, ref, mag)) ++bad;
            if (!close_to(got, ref, mag) && ent_bad < 3) {
                std::printf("    entry %zu (tok %d) row %d: got %.6f ref %.6f mag %.3f\n", e, ent[e].tok, r,
                            (double) got, ref, mag);
            }
            if (!close_to(got, ref, mag)) ++ent_bad;
            if (mag > 0) worst = std::max(worst, std::fabs((double) got - ref) / mag);
        }
        if (ent_bad) std::printf("    entry %zu (tok %d): %ld of %d up rows bad\n", e, ent[e].tok, ent_bad,
                                 (FF + 4) / 5);
    }
    std::printf("  %-44s up rows: %ld rows, %ld outside tolerance, worst %.2e of sum|term|\n", name, checked, bad,
                worst);
    if (bad || checked == 0) ++g_fail;
}

// 2. the intermediate against the reference's quantized silu(gate)*up, both gate and up from the host double dot
void check_intermediate(const char* name, const uint8_t* hq, const float* hs, const std::vector<Entry>& ent,
                        const std::vector<uint8_t>& x, const std::vector<float>& xs) {
    long checked = 0, bad = 0;
    int worst_code = 0;
    double worst_scale = 0.0;
    std::vector<float> h(FF);
    std::vector<uint8_t> ref_blocks((size_t) NCHD * 34);
    std::vector<float> ref_scales(NCHD);
    for (size_t e = 0; e < ent.size(); ++e) {
        const uint8_t* b = ent[e].blob;
        const uint8_t* xrow = x.data() + (size_t) ent[e].tok * XROW;
        const float* xsr = xs.data() + (size_t) ent[e].tok * NCH;
        for (int r = 0; r < FF; ++r) {
            double gm, um;
            const double g = row_ref(b + (size_t) (2 * r) * ROW_GU8,
                                     b + O_GU_SCALES8 + (size_t) (2 * r) * SC_GU8 * 2, xrow, xsr, H, &gm);
            const double u = row_ref(b + (size_t) (2 * r + 1) * ROW_GU8,
                                     b + O_GU_SCALES8 + (size_t) (2 * r + 1) * SC_GU8 * 2, xrow, xsr, H, &um);
            h[r] = (float) (g / (1.0 + std::exp(-g)) * u);
        }
        quantize_scaled(h.data(), FF, ref_blocks.data(), ref_scales.data());
        const uint8_t* kb = hq + e * (size_t) NCHD * 34;
        for (int c = 0; c < NCHD; ++c) {
            const float ks = hs[e * (size_t) NCHD + c];
            const double rel = std::fabs((double) ks - (double) ref_scales[c]) /
                               std::max(1e-30, std::fabs((double) ref_scales[c]));
            worst_scale = std::max(worst_scale, rel);
            if (rel > 2e-3) ++bad;
            for (int i = 0; i < 32; ++i) {
                const int d = std::abs((int) (int8_t) kb[(size_t) c * 34 + 2 + i] -
                                       (int) (int8_t) ref_blocks[(size_t) c * 34 + 2 + i]);
                worst_code = std::max(worst_code, d);
                if (d > 1) ++bad;
            }
            ++checked;
        }
    }
    std::printf("  %-44s intermediate: %ld blocks, %ld bad, worst code delta %d, worst scale rel %.1e\n", name,
                checked, bad, worst_code, worst_scale);
    if (bad || checked == 0) ++g_fail;
}

// 3. sampled down rows against a double dot over the kernel's own intermediate
void check_down(const char* name, const float* out, const uint8_t* hq, const float* hs, int cap,
                const std::vector<Entry>& ent) {
    long checked = 0, bad = 0;
    double worst = 0.0;
    for (size_t e = 0; e < ent.size(); ++e) {
        const uint8_t* b = ent[e].blob;
        const uint8_t* hrow = hq + e * (size_t) NCHD * 34;
        const float* hsr = hs ? hs + e * (size_t) NCHD : nullptr;
        for (int r = 0; r < H; r += 7) {
            double mag;
            const double ref = row_ref(b + O_D_CODES8 + (size_t) r * ROW_D8,
                                       b + O_D_SCALES8 + (size_t) r * SC_D8 * 2, hrow, hsr, FF, &mag);
            const float got = out[(size_t) ent[e].dst * H + r];
            ++checked;
            if (!close_to(got, ref, mag)) ++bad;
            if (mag > 0) worst = std::max(worst, std::fabs((double) got - ref) / mag);
        }
    }
    std::printf("  %-44s down: %ld rows, %ld outside tolerance, worst %.2e of sum|term|\n", name, checked, bad,
                worst);
    if (bad || checked == 0) ++g_fail;
}

void run_case(const char* name, int tokens, int k, const std::vector<uint8_t>& blobs, int n_blobs,
              const std::vector<int32_t>& ids, bool scaled) {
    const int cap_entries = tokens * k;
    (void) n_blobs;
    std::mt19937 rng(20261208u + (scaled ? 0 : 1));
    // activation rows
    std::vector<float> x((size_t) tokens * H);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (auto& v : x) v = dist(rng);
    std::vector<uint8_t> xblocks((size_t) tokens * XROW);
    std::vector<float> xscales((size_t) tokens * NCH);
    for (int t = 0; t < tokens; ++t)
        quantize_scaled(x.data() + (size_t) t * H, H, xblocks.data() + (size_t) t * XROW,
                        xscales.data() + (size_t) t * NCH);

    uint8_t* d_blobs = dalloc<uint8_t>(blobs.size());
    upload(d_blobs, blobs);
    uint8_t* d_x = dalloc<uint8_t>(xblocks.size());
    upload(d_x, xblocks);
    float* d_xs = dalloc<float>(xscales.size());
    upload(d_xs, xscales);
    int32_t* d_ids = dalloc<int32_t>(cap_entries);
    upload(d_ids, ids);

    unsigned long long* d_ptr = dalloc<unsigned long long>(cap_entries);
    int32_t* d_start = dalloc<int32_t>(cap_entries + 1);
    int32_t* d_counts = dalloc<int32_t>(2);
    int32_t* d_dst = dalloc<int32_t>(cap_entries);
    int32_t* d_tok = dalloc<int32_t>(cap_entries);
    k::moe_group_resident(d_ids, cap_entries, k, d_blobs, (int64_t) BLOB8, d_ptr, d_start, d_counts, d_dst, d_tok,
                          nullptr);
    ck(cudaDeviceSynchronize(), "group_resident");
    const auto counts = download(d_counts, 2);

    const uint64_t scratch_bytes = k::moe_hit_grouped_scratch_bytes(cap_entries, H, FF);
    void* d_scratch = dalloc<uint8_t>(scratch_bytes);
    float* d_out = dalloc<float>((size_t) cap_entries * H);

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
    ck(cudaEventRecord(e0), "ev");
    k::moe_grouped_s2_q8(d_ptr, d_start, d_counts, d_dst, d_tok, cap_entries, cap_entries, d_x, scaled ? d_xs : nullptr,
                         d_scratch, d_out, nullptr);
    ck(cudaEventRecord(e1), "ev");
    ck(cudaDeviceSynchronize(), "sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");

    const uint64_t gu_bytes = ((uint64_t) cap_entries * 2 * FF * 4 + 15) & ~15ull;
    const uint64_t q8_bytes = ((uint64_t) cap_entries * (FF / 32) * 34 + 15) & ~15ull;
    const auto scratch = download((const uint8_t*) d_scratch, (size_t) scratch_bytes);
    const auto out = download(d_out, (size_t) cap_entries * H);
    const float* gu = (const float*) scratch.data();
    const uint8_t* hq = scratch.data() + gu_bytes;
    const float* hs = (const float*) (scratch.data() + gu_bytes + q8_bytes);

    // The gate/up scratch and the intermediate are SLOT-major (group_resident's order: groups in first-appearance
    // order, entries in routing order within a group); the output row is the routing index, from ent_dst.
    const auto slot_dst = download(d_dst, cap_entries);
    const auto slot_tok = download(d_tok, cap_entries);
    std::vector<Entry> ent;
    for (int s = 0; s < cap_entries; ++s) {
        ent.push_back({blobs.data() + (size_t) ids[slot_dst[s]] * BLOB8, slot_tok[s], slot_dst[s]});
    }
    std::printf("%s (tokens %d, k %d, groups %d, entries %d, %s, %.3f ms)\n", name, tokens, k, counts[0], counts[1],
                scaled ? "fp32 scales" : "fp16 d", ms);
    check_up_rows(name, gu, cap_entries, ent, xblocks, scaled ? &xscales : nullptr);
    if (scaled) check_intermediate(name, hq, hs, ent, xblocks, xscales);
    check_down(name, out.data(), hq, scaled ? hs : nullptr, cap_entries, ent);
    std::printf("\n");
    cudaFree(d_blobs); cudaFree(d_x); cudaFree(d_xs); cudaFree(d_ids); cudaFree(d_ptr); cudaFree(d_start);
    cudaFree(d_counts); cudaFree(d_dst); cudaFree(d_tok); cudaFree(d_scratch); cudaFree(d_out);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc; (void) argv;
    std::printf("Q8_0 grouped experts: H=%d FF=%d blob=%zu B (qwen4_35b=%d)\n\n", H, FF, (size_t) BLOB8,
                (int) dacan::qwen::small);
    std::mt19937 rng(20261208);
    constexpr int n_blobs = 12;
    std::vector<uint8_t> blobs((size_t) n_blobs * BLOB8);
    for (int i = 0; i < n_blobs; ++i) fill_blob(blobs.data() + (size_t) i * BLOB8, rng);

    // One routed entry at a time: the smallest possible call, isolates the row math from the grouping.
    run_case("moe_grouped_s2_q8 single", 1, 1, blobs, n_blobs, {5}, true);

    // The drafter's shape: a verify window of 2 tokens x top-8, with one expert hit by both tokens.
    std::vector<int32_t> ids2 = {0, 3, 5, 7, 9, 11, 1, 4, 0, 3, 5, 8, 10, 2, 6, 4};
    run_case("moe_grouped_s2_q8 window 2x8", 2, 8, blobs, n_blobs, ids2, true);
    run_case("moe_grouped_s2_q8 window 2x8", 2, 8, blobs, n_blobs, ids2, false);

    // A wider routing: 4 tokens x top-8 with more collisions.
    std::vector<int32_t> ids4 = {1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 8, 9, 10, 11,
                                 1, 2, 3, 4, 0, 5, 6, 7, 2, 3, 4, 5, 6, 7, 8, 9};
    run_case("moe_grouped_s2_q8 window 4x8", 4, 8, blobs, n_blobs, ids4, true);

    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
