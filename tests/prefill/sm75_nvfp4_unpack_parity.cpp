#include "dacan/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(2);
    }
}

template <class T>
T* allocate(size_t count) {
    T* data = nullptr;
    check(cudaMalloc(&data, count * sizeof(T)));
    return data;
}

// An opt-in operator calibration, not a model throughput test. Alternate order
// after warming both paths; measure the same input/output and stream with CUDA events.
template <class Generic, class Fused>
void compare_times(Generic generic, Fused fused) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    generic();
    fused();
    auto measure = [&](auto unpack) {
        constexpr int repeats = 16;
        check(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i) unpack();
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, stop));
        return ms * 1000 / repeats;
    };
    for (int i = 0; i < 8; ++i) {
        float a, b;
        if (i % 2 == 0) { a = measure(generic); b = measure(fused); }
        else { b = measure(fused); a = measure(generic); }
        std::printf("2048 x 512 unpack trial %d: generic_us=%.3f fused_us=%.3f\n", i, a, b);
    }
    check(cudaEventDestroy(stop));
    check(cudaEventDestroy(start));
}

bool check_shape(int columns, int rows, bool expect_fused, bool time_unpack = false) {
    const size_t elements = size_t(rows) * columns;
    const size_t bytes = elements / 64 * 36;   // NVFP4: 4 group scales and 32 packed bytes per 64 weights.
    std::vector<uint8_t> packed(3 * bytes);
    std::mt19937 random(867);
    for (auto& v : packed) v = static_cast<uint8_t>(random());
    uint8_t* weights = allocate<uint8_t>(packed.size());
    uint16_t* decoded = allocate<uint16_t>(3 * elements);
    float* scales = allocate<float>(3);
    const float host_scales[] = {0.125f, 0.875f, 0.53125f};
    check(cudaMemcpy(weights, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(scales, host_scales, sizeof(host_scales), cudaMemcpyHostToDevice));
    const size_t out_bytes = 3 * elements * sizeof(uint16_t);
    std::vector<uint16_t> reference(3 * elements), fused(3 * elements);
    using namespace dacan::kernels;
    auto generic_unpack = [&] {
        iq_dequant_gu_f16_scaled(40, weights, weights + bytes, rows, columns, decoded, scales, nullptr);
        iq_dequant_f16_scaled(40, weights + 2 * bytes, elements, decoded + 2 * elements, scales + 2, nullptr);
    };
    auto candidate_unpack = [&] {
        return nvfp4_expert_f16(weights, weights + bytes, weights + 2 * bytes, rows, columns,
                                decoded, decoded + 2 * elements, scales, nullptr);
    };
    check(cudaMemset(decoded, 0xdd, out_bytes));
    generic_unpack();
    check(cudaMemcpy(reference.data(), decoded, out_bytes, cudaMemcpyDeviceToHost));
    check(cudaMemset(decoded, 0xff, out_bytes));
    const bool used_fused = candidate_unpack();
    check(cudaMemcpy(fused.data(), decoded, out_bytes, cudaMemcpyDeviceToHost));
    if (time_unpack && used_fused && reference == fused)
        compare_times(generic_unpack, candidate_unpack);
    check(cudaFree(scales));
    check(cudaFree(decoded));
    check(cudaFree(weights));
    if (used_fused != expect_fused) {
        std::fprintf(stderr, "%d x %d: unexpected %s dispatch\n", rows, columns, used_fused ? "fused" : "generic");
        return false;
    }
    const auto mismatch = std::mismatch(reference.begin(), reference.end(), fused.begin());
    if (mismatch.first != reference.end()) {
        std::fprintf(stderr, "%d x %d: first mismatch at %zu\n", rows, columns,
                     size_t(mismatch.first - reference.begin()));
        return false;
    }
    std::printf("%d x %d: %zu half values match bit for bit\n", rows, columns, reference.size());
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    const bool time_unpack = argc == 3 && std::strcmp(argv[2], "--time-unpack") == 0;
    if (argc > 2 && !time_unpack) return 2;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || device < 0 || device >= count) return 77;
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device));
    if (properties.major != 7 || properties.minor != 5) return 77;
    check(cudaSetDevice(device));
    // An incomplete final group of warps, model geometry, and the generic width fallback.
    return check_shape(2560, 1, true) && check_shape(2560, 3, true) && check_shape(2560, 640, true) &&
           check_shape(2048, 1, true) && check_shape(2048, 3, true) && check_shape(2048, 512, true, time_unpack) &&
           check_shape(2304, 3, false) ? 0 : 1;
}
