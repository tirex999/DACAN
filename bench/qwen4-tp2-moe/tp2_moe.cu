// Opt-in SM75 operator experiment. This is not a two-rank model server.
#include "dacan/kernels/iq_kernels.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dk = dacan::kernels;
constexpr int H = 2048, F = 512, K = 8, sources = 24;
using Blob = std::vector<uint8_t>;

void check(cudaError_t status, const char *at) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(at) + ": " + cudaGetErrorString(status));
}
void select_gpu(int d) { check(cudaSetDevice(d), "set device"); }
void exact(std::istream &f, void *dest, size_t bytes) {
    if (!f.read(static_cast<char *>(dest), bytes))
        throw std::runtime_error("short fixture");
}
dk::NativeExpertLayout layout(int ff) {
    if (!dk::native_expert_supported(40, 40, H, ff))
        throw std::runtime_error("unsupported native dimensions");
    auto l = dk::native_expert_layout(40, 40, H, ff);
    l.scaled = 1;
    l.scale_off = l.bytes;
    l.bytes += 4 * sizeof(float);
    return l;
}
std::vector<Blob> read_weights(const char *path) {
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    std::array<uint32_t, 4> hdr{};
    exact(f, magic, sizeof(magic));
    exact(f, hdr.data(), sizeof(hdr));
    if (std::memcmp(magic, "TPM1", 4) || hdr != std::array<uint32_t, 4>{H, F, sources, 0})
        throw std::runtime_error("wrong artifact");
    std::vector<Blob> result;
    for (int i = 0; i < sources; ++i) {
        uint32_t expert;
        exact(f, &expert, sizeof(expert));
        if (expert != (13 + 37 * i) % 256)
            throw std::runtime_error("wrong expert order");
        result.emplace_back(layout(F).bytes);
        exact(f, result.back().data(), result.back().size());
    }
    if (f.peek() != EOF)
        throw std::runtime_error("extra fixture data");
    return result;
}
// Column-parallel gate/up: take rows. Row-parallel down: take the matching
// columns within every output row. Every boundary is also an NVFP4 quant block boundary.
Blob slice_expert(const Blob &src, int rank) {
    const auto full = layout(F), part = layout(F / 2);
    Blob dest(part.bytes);
    const size_t gu = part.up_off;
    std::memcpy(dest.data(), src.data() + rank * gu, gu);
    std::memcpy(dest.data() + part.up_off, src.data() + full.up_off + rank * gu, gu);
    for (int h = 0; h < H; ++h)
        std::memcpy(dest.data() + part.down_off + h * part.d_row,
                    src.data() + full.down_off + h * full.d_row + rank * part.d_row, part.d_row);
    std::memcpy(dest.data() + part.scale_off, src.data() + full.scale_off, 4 * sizeof(float));
    return dest;
}

__global__ void sum_routed(const float *rows, const float *weights, float *out, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * H)
        return;
    const int t = i / H, h = i % H;
    float sum = 0;
    for (int k = 0; k < K; ++k)
        sum = fmaf(rows[(t * K + k) * H + h], weights[t * K + k], sum);
    out[i] = sum;
}
__global__ void sum_peer(const float *local, const float *peer, float *out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = local[i] + peer[i];
}
struct Routing {
    std::vector<int> groups, starts, destination, token;
    std::vector<float> weights, input;
    explicit Routing(int n) : weights(n * K), input(n * H) {
        std::vector<std::vector<int>> by_expert(sources);
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < K; ++k) {
                by_expert[(3 * t + k) % sources].push_back(t * K + k);
                weights[t * K + k] = float(((k + t) % K) + 1) / 36.0f;
            }
            for (int h = 0; h < H; ++h)
                input[t * H + h] = std::sin((h + 1) * (t + 1) * 0.071f) + 0.4f * std::cos((h + 7) * 0.013f);
        }
        for (int e = 0; e < sources; ++e)
            if (!by_expert[e].empty()) {
                groups.push_back(e);
                starts.push_back(static_cast<int>(destination.size()));
                for (int i : by_expert[e]) {
                    destination.push_back(i);
                    token.push_back(i / K);
                }
            }
        starts.push_back(static_cast<int>(destination.size()));
    }
};

struct Rank {
    int dev, tokens, groups;
    dk::NativeExpertLayout format;
    cudaStream_t stream{};
    cudaEvent_t ready{};
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    std::vector<void *> allocations;
    float *x{}, *local{}, *reduced{};

    template <class T> T *allocate(size_t n) {
        void *p = nullptr;
        check(cudaMalloc(&p, n * sizeof(T)), "allocate");
        allocations.push_back(p);
        return static_cast<T *>(p);
    }
    template <class T> T *upload(const std::vector<T> &data) {
        auto *p = allocate<T>(data.size());
        check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
        return p;
    }
    Rank(int gpu, int n, int shard, const std::vector<Blob> &weights, const Routing &routes)
        : dev(gpu), tokens(n), groups(int(routes.groups.size())), format(layout(shard < 0 ? F : F / 2)) {
        select_gpu(dev);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "create event");
        std::vector<unsigned long long> addresses;
        for (int e : routes.groups) {
            const Blob &full = weights[e];
            Blob chunk;
            if (shard >= 0)
                chunk = slice_expert(full, shard);
            auto *p = upload(shard < 0 ? full : chunk);
            addresses.push_back(reinterpret_cast<unsigned long long>(p));
        }
        auto *ptr = upload(addresses);
        auto *starts = upload(routes.starts);
        auto *count = upload(std::vector<int>{groups});
        auto *dst = upload(routes.destination);
        auto *tok = upload(routes.token);
        auto *rat = upload(routes.weights);
        x = upload(routes.input);
        auto *q = allocate<uint8_t>(size_t(n) * (H / 32) * 36);
        auto *scratch = allocate<uint8_t>(dk::native_expert_scratch_bytes(n * K, format.n_ff));
        auto *outputs = allocate<float>(size_t(n) * K * H);
        local = allocate<float>(n * H);
        reduced = allocate<float>(n * H);
        auto record = [&]() {
            dk::quantize_q8_1_rows(x, tokens, H, q, stream);
            dk::native_expert_grouped(format, ptr, starts, count, dst, tok, groups, tokens * K, q, scratch,
                                      outputs, stream, groups);
            sum_routed<<<(n * H + 255) / 256, 256, 0, stream>>>(outputs, rat, local, n);
            check(cudaGetLastError(), "local weighted sum");
        };
        // Materialize the linked kernels before capture.
        record();
        check(cudaStreamSynchronize(stream), "warm kernels");
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        record();
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        check(cudaGraphInstantiate(&executable, graph, 0), "instantiate");
    }
    Rank(const Rank &) = delete;
    Rank &operator=(const Rank &) = delete;
    ~Rank() {
        cudaSetDevice(dev);
        cudaStreamSynchronize(stream);
        cudaGraphExecDestroy(executable);
        cudaGraphDestroy(graph);
        cudaEventDestroy(ready);
        for (auto p : allocations)
            cudaFree(p);
        cudaStreamDestroy(stream);
    }
    void launch() {
        select_gpu(dev);
        check(cudaGraphLaunch(executable, stream), "launch native grouped graph");
    }
    void wait() {
        select_gpu(dev);
        check(cudaStreamSynchronize(stream), "finish local stream");
    }
    std::vector<float> read(const float *ptr) {
        select_gpu(dev);
        std::vector<float> out(tokens * H);
        check(cudaMemcpy(out.data(), ptr, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "download");
        return out;
    }
};
void run_tp(Rank &a, Rank &b, bool exchange, bool broadcast) {
    // All weights stay on the GPU that owns its part of the FF dimension.
    a.launch();
    check(cudaEventRecord(a.ready, a.stream), "rank 0 local sum");
    select_gpu(b.dev);
    if (broadcast)
        check(cudaMemcpyPeerAsync(b.x, b.dev, a.x, a.dev, size_t(a.tokens) * H * sizeof(float), b.stream),
              "input broadcast");
    b.launch();
    check(cudaEventRecord(b.ready, b.stream), "rank 1 local sum");
    if (exchange) {
        for (Rank *rank : {&a, &b}) {
            Rank &other = (rank == &a) ? b : a;
            select_gpu(rank->dev);
            check(cudaStreamWaitEvent(rank->stream, other.ready, 0), "wait for other partial");
            const int n = rank->tokens * H;
            sum_peer<<<(n + 255) / 256, 256, 0, rank->stream>>>(rank->local, other.local, rank->reduced, n);
            check(cudaGetLastError(), "two-rank all-reduce");
        }
    }
    // A dependent next step cannot overwrite a partial while the peer is reading it.
    a.wait();
    b.wait();
}
struct Difference {
    double rel, maxabs;
};
Difference diff(const std::vector<float> &out, const std::vector<float> &ref) {
    double norm = 0, delta = 0, maxabs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(out[i]) || !std::isfinite(ref[i]))
            throw std::runtime_error("nonfinite output");
        const double d = double(out[i]) - ref[i];
        delta += d * d;
        norm += double(ref[i]) * ref[i];
        maxabs = std::max(maxabs, std::abs(d));
    }
    if (!norm)
        throw std::runtime_error("zero reference");
    return {std::sqrt(delta / norm), maxabs};
}

// Both independent rank subgraphs and the two result nodes are owned by one
// executable graph. The dependencies are device-work dependencies, not host
// synchronization points. Each result is materialized in its own GPU's VRAM.
class TwoRankGraph {
    int launch_dev_;
    cudaGraph_t graph_{};
    cudaGraphExec_t executable_{};

  public:
    TwoRankGraph(Rank &a, Rank &b) : launch_dev_(a.dev) {
        select_gpu(launch_dev_);
        check(cudaGraphCreate(&graph_, 0), "create two-rank graph");
        cudaGraphNode_t partial[2]{};
        select_gpu(a.dev);
        check(cudaGraphAddChildGraphNode(&partial[0], graph_, nullptr, 0, a.graph), "add first rank");
        select_gpu(b.dev);
        check(cudaGraphAddChildGraphNode(&partial[1], graph_, nullptr, 0, b.graph), "add second rank");
        for (Rank *rank : {&a, &b}) {
            Rank &other = (rank == &a) ? b : a;
            select_gpu(rank->dev);
            int n = rank->tokens * H;
            float *local = rank->local;
            float *remote = other.local;
            float *output = rank->reduced;
            void *args[] = {&local, &remote, &output, &n};
            cudaKernelNodeParams params{};
            params.func = reinterpret_cast<void *>(sum_peer);
            params.gridDim = dim3((n + 255) / 256);
            params.blockDim = dim3(256);
            params.kernelParams = args;
            cudaGraphNode_t node{};
            check(cudaGraphAddKernelNode(&node, graph_, partial, 2, &params), "add peer reduction");
        }
        select_gpu(launch_dev_);
        check(cudaGraphInstantiate(&executable_, graph_, 0), "instantiate two-rank graph");
    }
    void run(cudaStream_t stream) {
        select_gpu(launch_dev_);
        check(cudaGraphLaunch(executable_, stream), "launch two-rank graph");
        check(cudaStreamSynchronize(stream), "complete two-rank graph");
    }
    TwoRankGraph(const TwoRankGraph &) = delete;
    TwoRankGraph &operator=(const TwoRankGraph &) = delete;
    ~TwoRankGraph() {
        cudaSetDevice(launch_dev_);
        cudaGraphExecDestroy(executable_);
        cudaGraphDestroy(graph_);
    }
};

void bench(int tokens, const std::vector<Blob> &weights) {
    Routing routes(tokens);
    Rank full0(0, tokens, -1, weights, routes), full1(1, tokens, -1, weights, routes);
    Rank a(0, tokens, 0, weights, routes), b(1, tokens, 1, weights, routes);
    full0.launch();
    full0.wait();
    full1.launch();
    full1.wait();
    auto ref = full0.read(full0.local);
    if (ref != full1.read(full1.local))
        throw std::runtime_error("unsharded GPUs disagree");
    run_tp(a, b, true, true);
    auto tp0 = a.read(a.reduced), tp1 = b.read(b.reduced);
    auto error = diff(tp0, ref), missing = diff(a.read(a.local), ref);
    if (tp0 != tp1 || error.rel > 3e-4 || missing.rel < 0.05)
        throw std::runtime_error("failed numerical parity: relative=" + std::to_string(error.rel) +
                                 ", missing=" + std::to_string(missing.rel));
    TwoRankGraph fused(a, b);
    // Poison both outputs: a stale result from the independently checked event
    // path must not make an incorrectly placed multi-GPU node look correct.
    for (Rank *rank : {&a, &b}) {
        select_gpu(rank->dev);
        check(cudaMemset(rank->reduced, 0xff, size_t(tokens) * H * sizeof(float)), "poison output");
    }
    fused.run(a.stream);
    if (a.read(a.reduced) != tp0 || b.read(b.reduced) != tp1)
        throw std::runtime_error("graph vs event-path mismatch");
    // Reuse the same graph with new data. Clear both intermediates as well as
    // both destinations so a missing rank or a stale first run is observable.
    auto set_inputs = [&](const std::vector<float> &values) {
        for (Rank *rank : {&full0, &full1, &a, &b}) {
            select_gpu(rank->dev);
            check(cudaMemcpy(rank->x, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice),
                  "change input");
        }
    };
    auto alternate = routes.input;
    std::rotate(alternate.begin(), alternate.begin() + 17, alternate.end());
    set_inputs(alternate);
    full0.launch();
    full0.wait();
    auto second_ref = full0.read(full0.local);
    for (Rank *rank : {&a, &b}) {
        select_gpu(rank->dev);
        check(cudaMemset(rank->local, 0xff, size_t(tokens) * H * sizeof(float)), "poison partial");
        check(cudaMemset(rank->reduced, 0xff, size_t(tokens) * H * sizeof(float)), "poison reduced");
    }
    fused.run(a.stream);
    auto second = a.read(a.reduced);
    auto second_error = diff(second, second_ref);
    if (second_error.rel > 3e-4 || second != b.read(b.reduced) || second_ref == ref)
        throw std::runtime_error("graph failed changed-input test");
    set_inputs(routes.input);

    std::fprintf(stderr, "changed-input validation: T=%d rel_l2=%.9g\n", tokens, second_error.rel);
    const std::array<const char *, 6> names = {"full0",
                                               "full1",
                                               "shards_without_exchange",
                                               "tp2_replicated_input",
                                               "tp2_with_input_broadcast",
                                               "tp2_single_graph"};
    auto call = [&](int mode) {
        if (mode < 2) {
            Rank &r = mode == 0 ? full0 : full1;
            r.launch();
            r.wait();
        } else if (mode == 5)
            fused.run(a.stream);
        else
            run_tp(a, b, mode >= 3, mode == 4);
    };
    for (int i = 0; i < 96; i++)
        call(i % 6);
    std::array<std::vector<double>, 6> times;
    // Rotate order; each latency includes the host wait for the output and all GPU work.
    constexpr int repetitions = 100;
    for (int batch = 0; batch < 9; ++batch)
        for (int j = 0; j < 6; ++j) {
            const int mode = (j + batch) % 6;
            auto start = std::chrono::steady_clock::now();
            for (int iter = 0; iter < repetitions; ++iter)
                call(mode);
            double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                repetitions;
            times[mode].push_back(us);
        }
    std::printf(
        "{\"tokens\":%d,\"experts_per_token\":%d,\"distinct_experts\":%zu,\"rel_l2\":%.9g,\"max_abs\":%.9g,"
        "\"missing_rank_rel_l2\":%.6f,\"gpu_reference_bit_identical\":true,\"both_reduced_outputs_bit_"
        "identical\":true,"
        "\"bytes_per_rank_for_peer_sum\":%zu,\"samples_us\":{",
        tokens, K, routes.groups.size(), error.rel, error.maxabs, missing.rel,
        size_t(tokens) * H * sizeof(float));
    for (int m = 0; m < 6; ++m) {
        std::printf("%s\"%s\":[", m ? "," : "", names[m]);
        for (size_t i = 0; i < times[m].size(); ++i)
            std::printf("%s%.3f", i ? "," : "", times[m][i]);
        std::printf("]");
    }
    std::puts("}}");
    std::fflush(stdout);
}
int main(int argc, char **argv) {
    try {
        if (argc != 2) {
            std::fprintf(stderr, "usage: tp2_moe <TPM1-expert-fixture>\n");
            return 2;
        }
        auto weights = read_weights(argv[1]);
        int n = 0;
        check(cudaGetDeviceCount(&n), "get devices");
        if (n != 2)
            throw std::runtime_error("select exactly two SM75 GPUs");
        for (int d = 0; d < 2; ++d) {
            select_gpu(d);
            cudaDeviceProp p{};
            check(cudaGetDeviceProperties(&p, d), "GPU properties");
            if (p.major != 7 || p.minor != 5)
                throw std::runtime_error("probe is for SM75");
            int can = 0;
            check(cudaDeviceCanAccessPeer(&can, d, 1 - d), "P2P capability");
            if (!can)
                throw std::runtime_error("no direct peer access");
            auto rc = cudaDeviceEnablePeerAccess(1 - d, 0);
            if (rc != cudaSuccess && rc != cudaErrorPeerAccessAlreadyEnabled)
                check(rc, "enable peer access");
            cudaGetLastError();
        }
        for (int t : {1, 2, 4})
            bench(t, weights);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
