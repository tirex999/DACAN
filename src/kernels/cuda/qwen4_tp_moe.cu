// Native Qwen4 TP experiment: the existing resident plan groups the real routed
// experts. Keep a half-width copy on each GPU for this stage's first fully resident
// layer. The peer sends only a weighted FP32 vector back to the residual owner.
#include "dacan/kernels/iq_kernels.hpp"
#include "dacan/kernels/qwen4_tp_moe.hpp"

#include <cstdio>
#include <cuda_runtime.h>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace dacan::kernels {
namespace {
constexpr int H = 2048, F = 512, K = 8, T = 4, NE = 256, entries = T * K;
constexpr int q_bytes = T * H / 32 * 36;
struct Packet {
    int count, starts[entries + 1], dst[entries], tokens[entries], experts[entries];
    float weights[entries];
    alignas(16) uint32_t xq[q_bytes / sizeof(uint32_t)];
};
void ck(cudaError_t e, const char* at) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(at) + ": " + cudaGetErrorString(e));
}
struct RestoreDevice {
    int old;
    RestoreDevice() { ck(cudaGetDevice(&old), "current device"); }
    ~RestoreDevice() { cudaSetDevice(old); }
};
__global__ void pack_plan(Packet* p, const int32_t* ids, const float* weights, const uint32_t* xq,
                          const int32_t* count, const int32_t* starts, const int32_t* dst,
                          const int32_t* tok) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    const int groups = *count;
    if (i == 0)
        p->count = groups;
    if (i <= groups)
        p->starts[i] = starts[i];
    if (i < groups)
        p->experts[i] = ids[dst[starts[i]]];
    if (i < entries) {
        p->dst[i] = dst[i];
        p->tokens[i] = tok[i];
        p->weights[i] = weights[i];
    }
    if (i < q_bytes / sizeof(uint32_t))
        p->xq[i] = xq[i];
}
// cudaMemcpyPeerAsync may synchronize primary contexts and is rejected by an active
// cross-device capture. A helper-local load/store kernel is an ordinary graph node.
__global__ void copy_packet(Packet* to, const Packet* from) {
    auto* dst = reinterpret_cast<unsigned char*>(to);
    const auto* src = reinterpret_cast<const unsigned char*>(from);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sizeof(Packet))
        dst[i] = src[i];
}
__global__ void addresses(const Packet* p, const uint8_t* blobs, size_t stride, unsigned long long* ptrs) {
    const int i = threadIdx.x;
    if (i < p->count)
        ptrs[i] = reinterpret_cast<unsigned long long>(blobs + size_t(p->experts[i]) * stride);
}
__global__ void reduce_rows(const float* rows, const Packet* p, float* output, unsigned long long* calls) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = i / H, col = i % H;
    if (i >= T * H)
        return;
    if (i == 0)
        atomicAdd(calls, 1ULL);
    float s = 0;
    for (int k = 0; k < K; ++k)
        s = fmaf(rows[(t * K + k) * H + col], p->weights[t * K + k], s);
    output[i] = s;
}
__global__ void weighted_half(const float* rows, const float* weights, float* half,
                              unsigned long long* calls) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= T * (H / 2))
        return;
    if (i == 0)
        atomicAdd(calls, 1ULL);
    const int t = i / (H / 2), col = i % (H / 2);
    float s = rows[t * K * (H / 2) + col] * weights[t * K];
    for (int k = 1; k < K; ++k)
        s += rows[(t * K + k) * (H / 2) + col] * weights[t * K + k];
    half[i] = s;
}
__global__ void complete_halves(const float* lo, const float* hi, const float* shared, const float* gate,
                                float* out) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= T * H)
        return;
    const int t = i / H, col = i % H;
    const float routed = (col < H / 2 ? lo : hi)[t * (H / 2) + col % (H / 2)];
    const float sh = gate ? __fmul_rn(shared[i], __fdividef(1.0f, 1.0f + __expf(-gate[t]))) : shared[i];
    out[i] = __fadd_rn(routed, sh);
}
__global__ void residual_input(const float* a, const float* b, const float* shared, const float* gate,
                               float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * H)
        return;
    const float z = gate ? __fmul_rn(shared[i], __fdividef(1.0f, 1.0f + __expf(-gate[i / H]))) : shared[i];
    out[i] = __fadd_rn(__fadd_rn(a[i], b[i]), z);
}
constexpr int half_q_words = (F / 2 / 32) * 36 / sizeof(uint32_t);
__global__ void gather_hidden(const uint32_t* lo, const uint32_t* hi, uint32_t* all) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= entries * 2 * half_q_words)
        return;
    const int e = i / (2 * half_q_words), col = i % (2 * half_q_words);
    all[i] = (col < half_q_words ? lo : hi)[e * half_q_words + col % half_q_words];
}
__global__ void publish_rows(const float* half, float* rows, int rank, unsigned long long* calls) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= entries * (H / 2))
        return;
    if (i == 0)
        atomicAdd(calls, 1ULL);
    rows[(i / (H / 2)) * H + rank * (H / 2) + i % (H / 2)] = half[i];
}
struct Rank {
    int device = 0;
    Packet* packet = nullptr;
    uint32_t *half_q = nullptr, *all_q = nullptr;
    cudaEvent_t activated{};
    unsigned long long *ptrs = nullptr, *calls = nullptr;
    uint8_t *blobs = nullptr, *scratch = nullptr;
    float* rows = nullptr;
    std::vector<void*> allocations;
    template <class V> V* alloc(size_t n) {
        V* v = nullptr;
        ck(cudaMalloc(&v, n * sizeof(V)), "TP allocation");
        allocations.push_back(v);
        return v;
    }
    void initialize(int dev, const NativeExpertLayout& part, bool output_sharded) {
        device = dev;
        ck(cudaSetDevice(dev), "select rank");
        packet = alloc<Packet>(1);
        ptrs = alloc<unsigned long long>(entries);
        calls = alloc<unsigned long long>(1);
        ck(cudaMemset(calls, 0, sizeof(*calls)), "clear calls");
        if (!output_sharded)
            blobs = alloc<uint8_t>(NE * part.bytes);
        scratch = alloc<uint8_t>(native_expert_scratch_bytes(entries, part.n_ff));
        rows = alloc<float>(entries * H);
        if (output_sharded) {
            half_q = alloc<uint32_t>(entries * half_q_words);
            all_q = alloc<uint32_t>(entries * 2 * half_q_words);
            ck(cudaEventCreateWithFlags(&activated, cudaEventDisableTiming), "gate done event");
        }
    }
    ~Rank() {
        cudaSetDevice(device);
        if (activated)
            cudaEventDestroy(activated);
        for (void* p : allocations)
            cudaFree(p);
    }
};
} // namespace

// Even and odd pipeline verifiers can run concurrently: only immutable weights
// are shared. Their routes, events, streams, scratch and output remain independent.
struct PeerWeights {
    int device;
    uint8_t* blobs = nullptr;
    explicit PeerWeights(int d) : device(d) {}
    ~PeerWeights() {
        int prior = 0;
        cudaGetDevice(&prior);
        cudaSetDevice(device);
        if (blobs)
            cudaFree(blobs);
        cudaSetDevice(prior);
    }
};
using CacheKey = std::tuple<int, int, uintptr_t>;
static std::mutex pack_mutex;
static std::map<CacheKey, std::weak_ptr<PeerWeights>> weight_cache;

struct Qwen4TpMoe {
    Rank rank[2];
    int owner = 0, layer = 0;
    NativeExpertLayout part{}, down{}, owner_gu{}, owner_down{};
    std::shared_ptr<PeerWeights> peer_weights;
    bool output_sharded = false, reduce_on_rank = false;
    cudaStream_t helper{};
    cudaEvent_t fork{}, join{};
    float *local = nullptr, *inbox = nullptr;
    ~Qwen4TpMoe() {
        cudaSetDevice(1 - owner);
        if (helper)
            cudaStreamSynchronize(helper);
        if (join)
            cudaEventDestroy(join);
        if (helper)
            cudaStreamDestroy(helper);
        cudaSetDevice(owner);
        if (fork)
            cudaEventDestroy(fork);
    }
};

Qwen4TpMoe* make_qwen4_tp_moe(int owner, int layer, const uint8_t* cache, const int32_t* slots,
                              const uint64_t* offsets, int64_t stride, int64_t nslots, bool output_sharded,
                              bool reduce_on_rank) {
    RestoreDevice restore;
    int devices = 0;
    ck(cudaGetDeviceCount(&devices), "device count");
    if (devices != 2 || (owner != 0 && owner != 1))
        throw std::runtime_error("TP requires two GPUs");
    const int peer = 1 - owner;
    auto p = std::make_unique<Qwen4TpMoe>();
    p->owner = owner;
    p->layer = layer;
    const auto full = native_expert_layout(40, 40, H, F);
    p->part = native_expert_layout(40, 40, H, F / 2);
    p->part.scaled = 1;
    p->part.scale_off = p->part.bytes;
    p->part.bytes += 4 * sizeof(float);
    const auto& part = p->part;
    p->output_sharded = output_sharded;
    p->reduce_on_rank = reduce_on_rank;
    p->down = full;
    p->down.n_embd = H / 2;
    p->down.down_off = part.down_off;
    // The owner reads the first gate/up channels and the first complete down rows
    // directly from the original full blob using its original offsets.
    p->owner_gu = part;
    p->owner_gu.up_off = full.up_off;
    p->owner_gu.scale_off = full.bytes;
    p->owner_down = p->down;
    p->owner_down.down_off = full.down_off;
    for (int d : {owner, peer}) {
        ck(cudaSetDevice(d), "select device");
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, d), "GPU geometry");
        int access = 0;
        ck(cudaDeviceCanAccessPeer(&access, d, 1 - d), "query P2P");
        if (!access || prop.major != 7 || prop.minor != 5)
            throw std::runtime_error("TP requires SM75 peer access");
        const auto e = cudaDeviceEnablePeerAccess(1 - d, 0);
        if (e != cudaErrorPeerAccessAlreadyEnabled)
            ck(e, "enable P2P");
        else
            cudaGetLastError();
    }
    p->rank[0].initialize(owner, part, output_sharded);
    p->rank[1].initialize(peer, part, output_sharded);
    ck(cudaSetDevice(peer), "select peer");
    ck(cudaStreamCreateWithFlags(&p->helper, cudaStreamNonBlocking), "helper stream");
    ck(cudaEventCreateWithFlags(&p->join, cudaEventDisableTiming), "join event");
    ck(cudaSetDevice(owner), "select owner");
    ck(cudaEventCreateWithFlags(&p->fork, cudaEventDisableTiming), "fork event");
    p->local = p->rank[0].alloc<float>(T * H);
    p->inbox = p->rank[0].alloc<float>(T * H);
    std::unique_lock<std::mutex> lock;
    const CacheKey key{owner, layer, reinterpret_cast<uintptr_t>(cache)};
    if (output_sharded) {
        lock = std::unique_lock<std::mutex>(pack_mutex);
        for (auto it = weight_cache.begin(); it != weight_cache.end();) {
            if (it->second.expired())
                it = weight_cache.erase(it);
            else
                ++it;
        }
        auto cached = weight_cache.find(key);
        if (cached != weight_cache.end())
            p->peer_weights = cached->second.lock();
        if (p->peer_weights) {
            p->rank[1].blobs = p->peer_weights->blobs;
            std::fprintf(stderr,
                         "dacan TP2: native layer %d owner=%d peer=%d reused peer weights; only T=4, "
                         "down=full-dot rows\n",
                         layer, owner, peer);
            return p.release();
        }
        p->peer_weights = std::make_shared<PeerWeights>(peer);
        ck(cudaSetDevice(peer), "allocate persistent peer weights");
        ck(cudaMalloc(&p->peer_weights->blobs, NE * part.bytes), "allocate peer weights");
        p->rank[1].blobs = p->peer_weights->blobs;
        ck(cudaSetDevice(owner), "restore packing owner");
    }
    // Stage a single peer half on the owner; do not download expert weights or reload the model.
    uint8_t* staging = nullptr;
    ck(cudaMalloc(&staging, part.bytes), "packing workspace");
    try {
        for (int e = 0; e < NE; ++e) {
            const int slot = slots[e];
            if (slot < 0 || (nslots > 0 && slot >= nslots))
                throw std::runtime_error("incomplete resident TP layer");
            const auto* src = cache + (offsets ? offsets[slot] : uint64_t(slot) * stride);
            for (int r = output_sharded ? 1 : 0; r < 2; ++r) {
                auto* d = r ? staging : p->rank[0].blobs + e * part.bytes;
                ck(cudaMemcpy(d, src + r * part.up_off, part.up_off, cudaMemcpyDeviceToDevice), "pack gate");
                ck(cudaMemcpy(d + part.up_off, src + full.up_off + r * part.up_off, part.up_off,
                              cudaMemcpyDeviceToDevice),
                   "pack up");
                if (output_sharded)
                    ck(cudaMemcpy(d + part.down_off, src + full.down_off + r * (H / 2) * full.d_row,
                                  (H / 2) * full.d_row, cudaMemcpyDeviceToDevice),
                       "pack complete down rows");
                else
                    ck(cudaMemcpy2D(d + part.down_off, part.d_row, src + full.down_off + r * part.d_row,
                                    full.d_row, part.d_row, H, cudaMemcpyDeviceToDevice),
                       "pack down columns");
                ck(cudaMemcpy(d + part.scale_off, src + full.bytes, 4 * sizeof(float),
                              cudaMemcpyDeviceToDevice),
                   "pack scales");
                if (r)
                    ck(cudaMemcpyPeer(p->rank[1].blobs + e * part.bytes, peer, d, owner, part.bytes),
                       "move peer shard");
            }
        }
    } catch (...) {
        cudaFree(staging);
        throw;
    }
    ck(cudaFree(staging), "free packing workspace");
    if (output_sharded)
        weight_cache[key] = p->peer_weights;
    std::fprintf(
        stderr, "dacan TP2: native layer %d owner=%d peer=%d packed %zu bytes/rank; only T=4, down=%s\n",
        layer, owner, peer, size_t(NE) * part.bytes, output_sharded ? "full-dot rows" : "partial-dot reduce");
    return p.release();
}

void run_qwen4_tp_moe(Qwen4TpMoe* p, const int32_t* ids, const float* weights, const void* xq,
                      const unsigned long long* owner_ptr, const int32_t* count, const int32_t* starts,
                      const int32_t* dst, const int32_t* tok, float* full_rows, void* raw) {
    RestoreDevice restore;
    auto stream = static_cast<cudaStream_t>(raw);
    auto& a = p->rank[0];
    auto& b = p->rank[1];
    pack_plan<<<(q_bytes / 4 + 255) / 256, 256, 0, stream>>>(
        a.packet, ids, weights, static_cast<const uint32_t*>(xq), count, starts, dst, tok);
    ck(cudaGetLastError(), "pack real route");
    ck(cudaEventRecord(p->fork, stream), "record fork");
    ck(cudaSetDevice(b.device), "select helper");
    ck(cudaStreamWaitEvent(p->helper, p->fork, 0), "fork helper rank");
    copy_packet<<<(sizeof(Packet) + 255) / 256, 256, 0, p->helper>>>(b.packet, a.packet);
    ck(cudaGetLastError(), "send peer route and input");
    for (int r : {1, 0}) {
        auto& rank = p->rank[r];
        auto s = r ? p->helper : stream;
        auto* q = rank.packet;
        ck(cudaSetDevice(rank.device), "select FFN rank");
        if (r || !p->output_sharded)
            addresses<<<1, 32, 0, s>>>(q, rank.blobs, p->part.bytes, rank.ptrs);
        if (p->output_sharded) {
            qwen4_tp_gu_q8(r ? p->part : p->owner_gu, r ? rank.ptrs : owner_ptr, q->starts, &q->count,
                           q->tokens, q->xq, reinterpret_cast<float*>(rank.scratch), rank.half_q, s);
            ck(cudaEventRecord(rank.activated, s), "publish gate-half completion");
            continue;
        }
        native_expert_grouped(p->part, rank.ptrs, q->starts, &q->count, q->dst, q->tokens, entries, entries,
                              q->xq, rank.scratch, rank.rows, s, entries);
        reduce_rows<<<T * H / 256, 256, 0, s>>>(rank.rows, q, r ? p->inbox : p->local, rank.calls);
        ck(cudaGetLastError(), "reduce sharded FFN");
        if (r)
            ck(cudaEventRecord(p->join, s), "record peer completion");
    }
    if (p->output_sharded) {
        for (int r : {1, 0}) {
            auto& rank = p->rank[r];
            auto* q = rank.packet;
            auto s = r ? p->helper : stream;
            ck(cudaSetDevice(rank.device), "select down rank");
            ck(cudaStreamWaitEvent(s, p->rank[1 - r].activated, 0), "wait for both activated halves");
            gather_hidden<<<(entries * 2 * half_q_words + 255) / 256, 256, 0, s>>>(a.half_q, b.half_q,
                                                                                   rank.all_q);
            qwen4_tp_down_half(r ? p->down : p->owner_down, r ? rank.ptrs : owner_ptr, q->starts, &q->count,
                               q->dst, rank.all_q, rank.rows, s);
            if (p->reduce_on_rank)
                weighted_half<<<T*(H / 2) / 256, 256, 0, s>>>(rank.rows, q->weights, r ? p->inbox : p->local,
                                                              rank.calls);
            else
                publish_rows<<<entries*(H / 2) / 256, 256, 0, s>>>(rank.rows, full_rows, r, rank.calls);
            ck(cudaGetLastError(), "assemble complete down rows");
            if (r)
                ck(cudaEventRecord(p->join, s), "publish peer down completion");
        }
    }
    ck(cudaStreamWaitEvent(stream, p->join, 0), "join FFN ranks");
}
bool qwen4_tp_output_sharded(const Qwen4TpMoe* p) { return p->output_sharded; }
bool qwen4_tp_reduces_rows(const Qwen4TpMoe* p) { return p->reduce_on_rank; }
void finish_qwen4_tp_moe(Qwen4TpMoe* p, const float* shared, const float* gate, float* out, void* raw) {
    if (p->reduce_on_rank)
        complete_halves<<<T * H / 256, 256, 0, static_cast<cudaStream_t>(raw)>>>(p->local, p->inbox, shared,
                                                                                 gate, out);
    else
        residual_input<<<T * H / 256, 256, 0, static_cast<cudaStream_t>(raw)>>>(p->local, p->inbox, shared,
                                                                                gate, out);
    ck(cudaGetLastError(), "combine routed and shared output");
}
void free_qwen4_tp_moe(Qwen4TpMoe* p) noexcept {
    if (!p)
        return;
    int prior = 0;
    cudaGetDevice(&prior);
    unsigned long long calls[2]{};
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(p->rank[r].device);
        cudaMemcpy(&calls[r], p->rank[r].calls, sizeof(calls[r]), cudaMemcpyDeviceToHost);
    }
    std::fprintf(stderr, "dacan TP2: layer %d executed T=4 windows owner=%llu peer=%llu\n", p->layer,
                 calls[0], calls[1]);
    delete p;
    cudaSetDevice(prior);
}
} // namespace dacan::kernels
