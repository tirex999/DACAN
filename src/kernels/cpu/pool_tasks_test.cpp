// CPU-only task partition parity. Optional real expert: pool_tasks_test GU_TYPE DOWN_TYPE BLOB_FILE
#include "dacan/kernels/cpu/pool.hpp"
#include "dacan/kernels/cpu/expert_layout.hpp"
#include "dacan/prefill/share_rules.hpp"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace cpu = dacan::kernels::cpu;

// Route distinct tokens to a scaled NVFP4 expert, including a tail smaller than a kernel job.
// Compare the staged output to the original eight-token jobs, and measure its difference from singleton calls.
static bool wide_prefill_parity() {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, cpu::H, cpu::FF, f, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return false;
    }
    cpu::native_fmt_add_scales(f);
    const float scales[] = {0.5f, 0.25f, 0.125f, 0.0f};
    std::vector<uint8_t> blob(f.bytes);
    std::mt19937 rng(312);
    for (size_t p = 0; p < f.w_bytes; p += 36) {
        for (int i = 0; i < 4; ++i) blob[p+i] = (uint8_t) (0x18 + rng() % 9);
        for (int i = 4; i < 36; ++i) blob[p+i] = (uint8_t) rng();
    }
    std::memcpy(blob.data() + f.scale_off, scales, sizeof(scales));
    cpu::ExpertPool pool(3, false);
    std::vector<float> x(cpu::H);
    for (int n : {9, 32, 63}) {
        std::vector<uint8_t> activations((size_t) n * f.act_bytes);
        std::vector<float> reference((size_t) n * cpu::H);
        for (int t = 0; t < n; ++t) {
            for (float& v : x) v = (float) ((int) (rng() % 201) - 100) / 128.0f;
            auto* act = activations.data() + (size_t) t * f.act_bytes;
            cpu::native_quant_act(f, x.data(), act);
            cpu::ExpertJobMulti one{};
            one.nt = 1;
            one.blob = blob.data();
            one.nact[0] = act;
            one.out[0] = reference.data() + (size_t) t * cpu::H;
            pool.run_split_multi_native(f, &one, 1);
        }
        std::vector<float> original((size_t) n * cpu::H, std::numeric_limits<float>::quiet_NaN());
        std::vector<cpu::ExpertJobMulti> narrow((n + cpu::MAXT - 1) / cpu::MAXT);
        for (int row = 0; row < n; ++row) {
            const int src = (row * 13 + 5) % n;
            auto& job = narrow[row / cpu::MAXT];
            job.blob = blob.data();
            const int slot = row % cpu::MAXT;
            job.nt = slot + 1;
            job.nact[slot] = activations.data() + (size_t) src * f.act_bytes;
            job.out[slot] = original.data() + (size_t) src * cpu::H;
        }
        pool.run_split_multi_native(f, narrow.data(), (int) narrow.size());
        std::vector<float> out((size_t) n * cpu::H, std::numeric_limits<float>::quiet_NaN());
        std::vector<cpu::ExpertJobMulti> jobs;
        dacan::prefill::share_rules::for_each_expert_job<cpu::MAXT>(n, [&](int first, int count) {
            cpu::ExpertJobMulti job{};
            job.nt = count;
            job.blob = blob.data();
            for (int r = 0; r < count; ++r) {
                const int src = ((first+r) * 13 + 5) % n;
                job.nact[r] = activations.data() + (size_t) src * f.act_bytes;
                job.out[r] = out.data() + (size_t) (first+r) * cpu::H;
            }
            jobs.push_back(job);
        });
        pool.run_split_multi_native(f, jobs.data(), (int) jobs.size());
        if (!std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }) ||
            std::all_of(out.begin(), out.end(), [](float v) { return v == 0; })) return false;
        double error2 = 0.0, signal2 = 0.0;
        double max_abs = 0.0;
        for (int r = 0; r < n; ++r) {
            const int src = (r * 13 + 5) % n;
            const float* actual = out.data() + (size_t) r * cpu::H;
            if (std::memcmp(original.data() + (size_t) src * cpu::H, actual, sizeof(float) * cpu::H)) {
                std::fprintf(stderr, "scaled NVFP4 prefill routed output mismatch n=%d row=%d\n", n, r);
                return false;
            }
            for (int i = 0; i < cpu::H; ++i) {
                const double want = reference[(size_t) src * cpu::H + i];
                const double delta = (double) actual[i] - want;
                error2 += delta * delta;
                signal2 += want * want;
                max_abs = std::max(max_abs, std::fabs(delta));
            }
        }
        const double rel = std::sqrt(error2 / signal2);
        std::printf("scaled NVFP4 n=%d: original job parity bitwise, singleton max_abs %.8g, relative L2 %.8g\n", n, max_abs, rel);
        // The AVX-512 grouped/scaled dot sums its lanes in a different order. The AVX2 path uses the same
        // dot at every width; pass DACAN_TEST_SINGLETON_EXACT=1 on that path to require exact singleton parity.
        if (!(rel <= 0.0001) || (std::getenv("DACAN_TEST_SINGLETON_EXACT") && max_abs != 0)) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 1 && argc != 4) return 2;
    if (!wide_prefill_parity()) return 1;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(argc == 4 ? std::atoi(argv[1]) : GGML_TYPE_Q4_0,
                         argc == 4 ? std::atoi(argv[2]) : GGML_TYPE_Q4_0, cpu::H, cpu::FF, f, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> blob(f.bytes);
    if (argc == 4) {
        std::FILE* file = std::fopen(argv[3], "rb");
        if (!file) return 2;
        const size_t got = std::fread(blob.data(), 1, blob.size(), file);
        std::fclose(file);
        if (got != blob.size()) return 2;
    } else {
        std::vector<float> weights((size_t) cpu::H * cpu::FF);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.02f * std::sin((float) i * 0.17f);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data(), 0, cpu::FF, cpu::H, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.up_off, 0, cpu::FF, cpu::H, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.down_off, 0, cpu::H, cpu::FF, nullptr);
    }
    for (int tasks : {-1, cpu::ExpertPool::kMaxTasks + 1}) {
        try { cpu::ExpertPool invalid(1, false, true, cpu::PoolAffinity::All, tasks); return 1; }
        catch (const std::invalid_argument&) {}
    }
    std::vector<std::vector<uint8_t>> act(cpu::MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<cpu::ActQ> qact(cpu::MAXT);
    std::vector<float> x(cpu::H);
    for (int t = 0; t < cpu::MAXT; ++t) {
        for (int i = 0; i < cpu::H; ++i) x[i] = std::sin((float) (i + 13 * t) * 0.031f);
        cpu::native_quant_act(f, x.data(), act[t].data());
        cpu::act_quant_any(x.data(), cpu::H, qact[t]);
    }
    int checks = 0;
    for (int n : {1, 7, cpu::ExpertPool::kMaxSplitMulti + 1}) {
        std::vector<cpu::ExpertJobMulti> jobs(n);
        std::vector<float> out((size_t) n * cpu::MAXT * cpu::H);
        for (int e = 0; e < n; ++e) {
            jobs[e].blob = blob.data();
            jobs[e].nt = e % 3 == 0 ? 1 : e % 3 == 1 ? 4 : cpu::MAXT;
            for (int t = 0; t < jobs[e].nt; ++t) {
                jobs[e].nact[t] = act[t].data();
                jobs[e].act[t] = &qact[t];
                jobs[e].out[t] = out.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
            }
        }
        { // The default partition is the arithmetic reference; inactive token slots remain zero.
            cpu::ExpertPool baseline(3, false);
            baseline.run_split_multi_native(f, jobs.data(), n);
        }
        const auto ref = out;
        for (float v : ref) if (!std::isfinite(v)) return 1;
        for (bool host : {false, true}) for (int workers : {1, 3})
            for (int tasks : {0, 1, 41, 128, 192, 256, cpu::ExpertPool::kMaxTasks}) {
                cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                for (int repeat = 0; repeat < 2; ++repeat) {
                    std::fill(out.begin(), out.end(), 0.0f);
                    for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                        std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                    pool.run_split_multi_native(f, jobs.data(), n);
                    if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "mismatch n=%d workers=%d host=%d tasks=%d repeat=%d\n",
                                     n, workers, host, tasks, repeat);
                        return 1;
                    }
                    ++checks;
                }
            }
    }
    std::printf("pool tasks: %d bitwise comparisons passed\n", checks);
    return 0;
}
