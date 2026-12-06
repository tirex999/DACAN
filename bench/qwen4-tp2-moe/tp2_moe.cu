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
#include "replay.hpp"

std::vector<Blob> read_weights(const char *path, bool replay, std::array<int, 256> &index) {
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    std::array<uint32_t, 4> hdr{};
    exact(f, magic, sizeof(magic));
    exact(f, hdr.data(), sizeof(hdr));
    index.fill(-1);
    if (std::memcmp(magic, replay ? "TPM2" : "TPM1", 4) || hdr[0] != H || hdr[1] != F ||
        hdr[3] != 0 || hdr[2] == 0 || hdr[2] > 256 || (!replay && hdr[2] != sources))
        throw std::runtime_error("wrong artifact");
    std::vector<Blob> result;
    for (uint32_t i = 0; i < hdr[2]; ++i) {
        uint32_t expert;
        exact(f, &expert, sizeof(expert));
        if (expert >= index.size() || index[expert] >= 0 || (!replay && expert != (13 + 37 * i) % 256))
            throw std::runtime_error("invalid expert index");
        index[expert] = int(i);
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
// Pull the sharded down rows directly from the peer; trade more NVLink bytes for one less graph level.
__global__ void sum_routed_pair(const float *rows, const float *peer, const float *weights, float *out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = i / H, h = i % H;
    float a = 0, b = 0;
    for (int k = 0; k < K; ++k) {
        const int row = t * K + k;
        a = fmaf(rows[row * H + h], weights[row], a);
        b = fmaf(peer[row * H + h], weights[row], b);
    }
    out[i] = a + b;
}

// Push only the reduced vector into the other GPU's inbox while writing the local partial.
__global__ void sum_routed_push(const float *rows, const float *weights, float *out, float *inbox, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = i / H, h = i % H;
    float s = 0;
    for (int k = 0; k < K; ++k) {
        const int row = t * K + k;
        s = fmaf(rows[row * H + h], weights[row], s);
    }
    out[i] = s;
    inbox[i] = s;
}

struct Routing {
    std::vector<int> groups, starts, destination, token;
    std::vector<float> weights, input;
    Routing(int n, const ReplayRow *rows, const std::array<int, 256> &index)
        : weights(n * K), input(n * H) {
        std::vector<std::vector<int>> by_expert(256);
        for (int t = 0; t < n; ++t) {
            if (rows) {
                if (rows[t].position != rows[0].position + t)
                    throw std::runtime_error("selected replay window crosses a request boundary");
                std::copy(rows[t].input.begin(), rows[t].input.end(), input.begin() + t * H);
                for (int k = 0; k < K; ++k) {
                    const int e = index[rows[t].experts[k]];
                    if (e < 0) throw std::runtime_error("replay expert missing from weight fixture");
                    by_expert[e].push_back(t * K + k);
                    weights[t * K + k] = rows[t].weights[k];
                }
                continue;
            }
            for (int k = 0; k < K; ++k) {
                by_expert[(3 * t + k) % sources].push_back(t * K + k);
                weights[t * K + k] = float(((k + t) % K) + 1) / 36.0f;
            }
            for (int h = 0; h < H; ++h)
                input[t * H + h] = std::sin((h + 1) * (t + 1) * 0.071f) + 0.4f * std::cos((h + 7) * 0.013f);
        }
        for (int e = 0; e < int(by_expert.size()); ++e)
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
    cudaGraph_t graph{}, compute_graph{};
    cudaGraphExec_t executable{};
    std::vector<void *> allocations;
    float *x{}, *local{}, *reduced{}, *inbox{}, *rows{}, *route_weights{};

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
        route_weights = upload(routes.weights);
        x = upload(routes.input);
        auto *q = allocate<uint8_t>(size_t(n) * (H / 32) * 36);
        auto *scratch = allocate<uint8_t>(dk::native_expert_scratch_bytes(n * K, format.n_ff));
        rows = allocate<float>(size_t(n) * K * H);
        inbox = allocate<float>(n * H);
        local = allocate<float>(n * H);
        reduced = allocate<float>(n * H);
        auto compute = [&]() {
            dk::quantize_q8_1_rows(x, tokens, H, q, stream);
            dk::native_expert_grouped(format, ptr, starts, count, dst, tok, groups, tokens * K, q, scratch,
                                      rows, stream, groups);
        };
        auto record = [&]() {
            compute();
            sum_routed<<<(n * H + 255) / 256, 256, 0, stream>>>(rows, route_weights, local, n);
            check(cudaGetLastError(), "local weighted sum");
        };
        // Materialize the linked kernels before capture.
        record();
        check(cudaStreamSynchronize(stream), "warm kernels");
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        record();
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        check(cudaGraphInstantiate(&executable, graph, 0), "instantiate");
        if (shard >= 0) {
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin compute capture");
            compute();
            check(cudaStreamEndCapture(stream, &compute_graph), "end compute capture");
        }
    }
    Rank(const Rank &) = delete;
    Rank &operator=(const Rank &) = delete;
    ~Rank() {
        cudaSetDevice(dev);
        cudaStreamSynchronize(stream);
        cudaGraphExecDestroy(executable);
        cudaGraphDestroy(graph);
        if (compute_graph) cudaGraphDestroy(compute_graph);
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
enum class Exchange { reduced_pull, routed_pull, reduced_push };

template <typename Kernel, typename... Args>
cudaGraphNode_t kernel_node(cudaGraph_t graph, const cudaGraphNode_t *deps, size_t count,
                            int n, Kernel kernel, Args... args) {
    void *values[] = {static_cast<void *>(&args)...};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void *>(kernel);
    params.gridDim = dim3((n + 255) / 256);
    params.blockDim = dim3(256);
    params.kernelParams = values;
    cudaGraphNode_t node{};
    check(cudaGraphAddKernelNode(&node, graph, deps, count, &params), "add exchange kernel");
    return node;
}

class TwoRankGraph {
    int launch_dev_;
    cudaGraph_t graph_{};
    cudaGraphExec_t executable_{};

  public:
    TwoRankGraph(Rank &a, Rank &b, Exchange mode) : launch_dev_(a.dev) {
        select_gpu(launch_dev_);
        check(cudaGraphCreate(&graph_, 0), "create two-rank graph");
        cudaGraphNode_t partial[2]{}, pushed[2]{};
        Rank *ranks[] = {&a, &b};
        const int n = a.tokens * H;
        for (int d = 0; d < 2; ++d) {
            Rank &r = *ranks[d], &peer = *ranks[1 - d];
            select_gpu(r.dev);
            cudaGraph_t child = mode == Exchange::reduced_pull ? r.graph : r.compute_graph;
            check(cudaGraphAddChildGraphNode(&partial[d], graph_, nullptr, 0, child), "add rank graph");
            if (mode == Exchange::reduced_push)
                pushed[d] = kernel_node(graph_, &partial[d], 1, n, sum_routed_push,
                                        r.rows, r.route_weights, r.local, peer.inbox, n);
        }
        for (int d = 0; d < 2; ++d) {
            Rank &r = *ranks[d], &peer = *ranks[1 - d];
            select_gpu(r.dev);
            if (mode == Exchange::routed_pull)
                kernel_node(graph_, partial, 2, n, sum_routed_pair, r.rows, peer.rows, r.route_weights, r.reduced, n);
            else if (mode == Exchange::reduced_push)
                kernel_node(graph_, pushed, 2, n, sum_peer, r.local, r.inbox, r.reduced, n);
            else
                kernel_node(graph_, partial, 2, n, sum_peer, r.local, peer.local, r.reduced, n);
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

// Include both full references in the result to compare opt-in native kernel builds.
uint64_t output_fingerprint(const std::vector<float> &values) {
    uint64_t hash = 14695981039346656037ULL;
    const auto *bytes = reinterpret_cast<const unsigned char *>(values.data());
    for (size_t i = 0; i < values.size() * sizeof(float); ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

void bench(int tokens, const std::vector<Blob> &weights, const ReplayRow *rows,
           const std::array<int, 256> &index, int offset) {
    Routing routes(tokens, rows, index);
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
    TwoRankGraph baseline(a, b, Exchange::reduced_pull);
    TwoRankGraph pull(a, b, Exchange::routed_pull);
    TwoRankGraph push(a, b, Exchange::reduced_push);
    auto verify_graphs = [&](const std::vector<float> &expected) {
        for (TwoRankGraph *graph : {&baseline, &pull, &push}) {
            for (Rank *rank : {&a, &b}) {
                select_gpu(rank->dev);
                const size_t bytes = size_t(tokens) * H * sizeof(float);
                check(cudaMemset(rank->rows, 0xff, K * bytes), "poison down rows");
                for (float *p : {rank->local, rank->inbox, rank->reduced})
                    check(cudaMemset(p, 0xff, bytes), "poison exchange buffer");
            }
            graph->run(a.stream);
            if (a.read(a.reduced) != expected || b.read(b.reduced) != expected)
                throw std::runtime_error("graph vs event-path mismatch");
        }
    };
    verify_graphs(tp0);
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
    run_tp(a, b, true, false);
    auto second = a.read(a.reduced);
    verify_graphs(second);
    auto second_error = diff(second, second_ref);
    if (second_error.rel > 3e-4 || second != b.read(b.reduced) || second_ref == ref)
        throw std::runtime_error("graph failed changed-input test");
    set_inputs(routes.input);

    std::fprintf(stderr, "changed-input validation: T=%d rel_l2=%.9g\n", tokens, second_error.rel);
    const std::array<const char *, 8> names = {"full0",
                                               "full1",
                                               "shards_without_exchange",
                                               "tp2_replicated_input",
                                               "tp2_with_input_broadcast",
                                               "tp2_single_graph",
                                               "tp2_routed_pull",
                                               "tp2_reduced_push"};
    auto call = [&](int mode) {
        if (mode < 2) {
            Rank &r = mode == 0 ? full0 : full1;
            r.launch();
            r.wait();
        } else if (mode == 5)
            baseline.run(a.stream);
        else if (mode == 6)
            pull.run(a.stream);
        else if (mode == 7)
            push.run(a.stream);
        else
            run_tp(a, b, mode >= 3, mode == 4);
    };
    for (int i = 0; i < 96; i++)
        call(i % names.size());
    std::array<std::vector<double>, names.size()> times;
    // Rotate order; each latency includes the host wait for the output and all GPU work.
    constexpr int repetitions = 100;
    for (int batch = 0; batch < 9; ++batch)
        for (size_t j = 0; j < names.size(); ++j) {
            const int mode = (j + batch) % names.size();
            auto start = std::chrono::steady_clock::now();
            for (int iter = 0; iter < repetitions; ++iter)
                call(mode);
            double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                repetitions;
            times[mode].push_back(us);
        }
    std::printf(
        "{\"replay_offset\":%d,\"position\":%lld,\"ref_fp\":\"%016llx\",\"changed_fp\":\"%016llx\",\"tokens\":%d,\"experts_per_token\":%d,\"distinct_experts\":%zu,\"rel_l2\":%.9g,\"max_abs\":%.9g,"
        "\"missing_rank_rel_l2\":%.6f,\"gpu_reference_bit_identical\":true,\"both_reduced_outputs_bit_"
        "identical\":true,"
        "\"bytes_per_rank_for_peer_sum\":%zu,\"samples_us\":{",
        rows ? offset : -1, rows ? static_cast<long long>(rows->position) : -1LL,
        static_cast<unsigned long long>(output_fingerprint(ref)), static_cast<unsigned long long>(output_fingerprint(second_ref)),
        tokens, K, routes.groups.size(), error.rel, error.maxabs, missing.rel,
        size_t(tokens) * H * sizeof(float));
    for (size_t m = 0; m < names.size(); ++m) {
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
        if (argc != 2 && argc < 4) {
            std::fprintf(stderr, "usage: tp2_moe <TPM1-weights> | <TPM2-weights> <MRT1-rows> <row-offset>...\n");
            return 2;
        }
        const bool real = argc >= 4;
        std::array<int, 256> index{};
        auto weights = read_weights(argv[1], real, index);
        std::vector<ReplayRow> rows;
        std::vector<int> offsets;
        if (real) {
            rows = read_replay(argv[2]);
            for (int i = 3; i < argc; ++i) {
                const std::string arg = argv[i];
                size_t used = 0;
                const int start = std::stoi(arg, &used);
                if (used != arg.size() || start < 0 || size_t(start) + 4 > rows.size())
                    throw std::runtime_error("invalid four-row replay offset");
                offsets.push_back(start);
            }
        } else {
            offsets.push_back(0);
        }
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
        for (int start : offsets)
            for (int t : {1, 2, 4})
                bench(t, weights, real ? &rows[start] : nullptr, index, start);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
