// include/dacan/program/split_rules.hpp - rules for the automatic layer split that do not need a GPU to check.
//
// A stage that owns one or two layers holds a handful of expert slots (a 12 GB 3060 with one layer held 512), and
// the prompt chunk of the whole pipeline is clamped to what the smallest cache can lend (#448): 576 -> 347 tok/s in
// #1616.  So the search first looks for a placement in which every stage owns at least kMinStageLayers layers, and
// only falls back to the unrestricted best when no such placement can start the prompt path.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace dacan::program::split_rules {

constexpr int64_t kMinStageLayers = 3;

// The 48-layer Flash-Next prefill was measured on the 24 GiB 5080 and 48 GiB 4090.
struct GpuIdentity {
    std::string_view name;
    uint64_t bytes;
};

inline int64_t flash_next_prefill_cut(GpuIdentity first, GpuIdentity second) {
    constexpr uint64_t gib = 1ull << 30;
    auto is_card = [=](GpuIdentity gpu, std::string_view name, unsigned nominal_gib) {
        return gpu.name == name && gpu.bytes >= (nominal_gib - 1) * gib &&
               gpu.bytes <= (nominal_gib + 1) * gib;
    };
    constexpr auto small = "NVIDIA GeForce RTX 5080";
    constexpr auto large = "NVIDIA GeForce RTX 4090";
    if (is_card(first, small, 24) && is_card(second, large, 48)) return 12;
    if (is_card(second, small, 24) && is_card(first, large, 48)) return 36;
    return 0;
}

/// CUDA0 owns the input. Choose its partners by measured throughput and put the
/// fastest partner last, where the language-model head and draft model run.
/// A zero limit keeps every device. Never rank a partial set of measurements.
inline void select_partners(std::vector<int>& devices, const std::vector<double>& rates,
                            int device_limit, bool measured) {
    if (measured) {
        std::stable_sort(devices.begin(), devices.end(),
                         [&](int a, int b) { return rates[a] > rates[b]; });
    }
    if (device_limit > 0 && devices.size() > static_cast<std::size_t>(device_limit - 1))
        devices.resize(static_cast<std::size_t>(device_limit - 1));
    if (measured && devices.size() > 1)
        std::rotate(devices.begin(), devices.begin() + 1, devices.end());
}

/// Bound the rows in flight without changing any stage's scratch or resident expert budget.
/// An automatic split keeps at least one streaming GEMM group per piece and avoids tiny tails.
inline int64_t pipeline_rows(int64_t tokens, int64_t capacity, int stages, int64_t limit, int64_t group) {
    if (stages < 2 || tokens <= 0 || capacity <= 0 || limit == 0) return capacity;
    if (limit > 0) return std::min(capacity, limit);
    group = std::max<int64_t>(1, group);
    const int64_t pieces = std::min<int64_t>(stages, tokens / group);
    if (pieces < 2) return capacity;
    // Round to a tensor-core-friendly row multiple, keeping the large-prompt allocation cap.
    const int64_t rows = (tokens - 1) / pieces + 1;
    const int64_t rounded = rows <= capacity - 127 ? ((rows + 127) / 128) * 128 : capacity;
    return std::min(capacity, rounded);
}

/// Cost of replacing resident bytes displaced by prompt scratch, in ms per verification window.
/// One PCIe GB/s is one million bytes per ms. An unavailable link measurement supplies no estimate.
inline double refill_window_ms(int64_t scratch_bytes, int64_t free_bytes, double gbps, double windows) {
    if (gbps <= 0.0 || windows <= 0.0 || scratch_bytes <= free_bytes) return 0.0;
    return static_cast<double>(scratch_bytes - std::max<int64_t>(0, free_bytes)) / (gbps * 1e6 * windows);
}

/// Search contiguous layer ranges on the actual devices. Only a range for which
/// all expert blobs and its prompt workspace fit may participate in this search.
template<class Fits>
std::vector<int64_t> full_resident_cuts(int64_t layers, const std::vector<double>& layer_ms, Fits fits) {
    const int stages = static_cast<int>(layer_ms.size());
    if (stages < 2 || layers < stages + 1) return {};
    struct Path {
        double total = std::numeric_limits<double>::infinity();
        double slowest = std::numeric_limits<double>::infinity();
        int64_t start = -1;
    };
    std::vector<std::vector<Path>> table(stages + 1, std::vector<Path>(layers + 1));
    table[0][0] = {0.0, 0.0, 0};
    for (int s = 0; s < stages; ++s) {
        for (int64_t start = 0; start < layers; ++start) {
            const auto& prefix = table[s][start];
            if (prefix.start < 0) continue;
            const int64_t last = layers - (stages - s - 1);
            const int64_t first = s + 1 == stages ? layers : start + (s == 0 ? 2 : 1);
            for (int64_t end = first; end <= last; ++end) {
                if (!fits(s, start, end)) continue;
                const double runtime = (end - start) * layer_ms[s];
                const double total = prefix.total + runtime;
                const double slowest = std::max(prefix.slowest, runtime);
                auto& best = table[s+1][end];
                constexpr double eps = 1e-8;
                if (total < best.total - eps || (total <= best.total + eps && slowest < best.slowest))
                    best = {total, slowest, start};
            }
        }
    }
    if (table[stages][layers].start < 0) return {};
    std::vector<int64_t> cuts(stages - 1);
    int64_t end = layers;
    for (int s = stages; s > 1; --s) cuts[s-2] = end = table[s][end].start;
    return cuts;
}

/// The restriction only makes sense when the model has the layers for it.
inline bool restriction_possible(int64_t n_layers, int stages) {
    return stages >= 2 && n_layers >= kMinStageLayers * stages;
}

/// cuts: the first layer of each later stage (stages - 1 of them); n_layers: the model's layers.
/// Returns the size of the smallest stage.
inline int64_t smallest_stage(const std::vector<int64_t>& cuts, int64_t n_layers) {
    int64_t lo = n_layers, prev = 0;
    for (const int64_t c : cuts) {
        if (c - prev < lo) lo = c - prev;
        prev = c;
    }
    if (n_layers - prev < lo) lo = n_layers - prev;
    return lo;
}

/// True when some stage owns fewer than kMinStageLayers layers.
inline bool has_tiny_stage(const std::vector<int64_t>& cuts, int64_t n_layers) {
    return smallest_stage(cuts, n_layers) < kMinStageLayers;
}

}  // namespace dacan::program::split_rules
