// Included by the standalone operator probe, not the serving runtime.
#pragma once

struct ReplayRow {
    int64_t position;
    int32_t token;
    std::array<int32_t, K> experts;
    std::array<float, K> weights;
    std::array<float, H> input;
};

std::vector<ReplayRow> read_replay(const char* path) {
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    std::array<uint32_t, 3> dims{};
    exact(f, magic, 4);
    exact(f, dims.data(), sizeof(dims));
    if (std::memcmp(magic, "MRT1", 4) || dims != std::array<uint32_t, 3>{H, K, 0})
        throw std::runtime_error("invalid MoE replay header");
    std::vector<ReplayRow> rows;
    while (f.peek() != EOF) {
        ReplayRow r;
        exact(f, &r.position, sizeof(r.position));
        exact(f, &r.token, sizeof(r.token));
        exact(f, r.experts.data(), sizeof(r.experts));
        exact(f, r.weights.data(), sizeof(r.weights));
        exact(f, r.input.data(), sizeof(r.input));
        std::array<bool, 256> seen{};
        double total = 0;
        for (int k = 0; k < K; ++k) {
            const int e = r.experts[k];
            if (e < 0 || e >= 256 || seen[e] || !std::isfinite(r.weights[k]) || r.weights[k] < 0)
                throw std::runtime_error("invalid replay route");
            seen[e] = true;
            total += r.weights[k];
        }
        if (!total || r.position < 0 || r.token < 0 ||
            !std::all_of(r.input.begin(), r.input.end(), [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("invalid replay activation or position");
        rows.push_back(r);
    }
    if (rows.empty())
        throw std::runtime_error("empty MoE replay");
    return rows;
}
