#include "dacan/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

bool check_shape(int columns, int rows) {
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
    check(cudaMemset(decoded, 0xdd, out_bytes));
    iq_dequant_gu_f16_scaled(40, weights, weights + bytes, rows, columns, decoded, scales, nullptr);
    iq_dequant_f16_scaled(40, weights + 2 * bytes, elements, decoded + 2 * elements, scales + 2, nullptr);
    check(cudaMemcpy(reference.data(), decoded, out_bytes, cudaMemcpyDeviceToHost));
    check(cudaMemset(decoded, 0xff, out_bytes));
    nvfp4_expert_f16(weights, weights + bytes, weights + 2 * bytes, rows, columns,
                     decoded, decoded + 2 * elements, scales, nullptr);
    check(cudaMemcpy(fused.data(), decoded, out_bytes, cudaMemcpyDeviceToHost));
    check(cudaFree(scales));
    check(cudaFree(decoded));
    check(cudaFree(weights));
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
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || device < 0 || device >= count) return 77;
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device));
    if (properties.major != 7 || properties.minor != 5) return 77;
    check(cudaSetDevice(device));
    // An incomplete final group of warps, model geometry, and the generic width fallback.
    return check_shape(2560, 1) && check_shape(2560, 3) && check_shape(2560, 640) && check_shape(2048, 8) ? 0 : 1;
}
