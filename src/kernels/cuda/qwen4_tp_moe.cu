// SM75 tensor-parallel routed FFN. The owner uses its original resident blobs;
// the peer holds packed complementary weights. Two splits:
//  - gather/push: each rank computes half the down rows with the full 512-column
//    activation dot (the activated halves are gathered/mirrored between ranks);
//  - reduce (mode 2): each rank computes a partial down over its own 256 activation
//    columns for all 2048 rows, then the two partials are summed over P2P.
#include "dacan/kernels/iq_kernels.hpp"
#include "dacan/kernels/native_mmvq.hpp"
#include "dacan/kernels/qwen4_tp_moe.hpp"
#include "dacan/kernels/sampler.hpp"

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
    // Copy only the window's actual tokens: groups = tokens * K, so a short window
    // must not read past its xq buffer (it used to copy all 4 tokens' worth).
    const int qw = groups / K * (H / 32) * 36 / sizeof(uint32_t);
    if (i < qw)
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
constexpr int half_q_words = (F / 2 / 32) * 36 / sizeof(uint32_t);
__global__ void gather_hidden(const uint32_t* lo, const uint32_t* hi, uint32_t* all) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= entries * 2 * half_q_words)
        return;
    const int e = i / (2 * half_q_words), col = i % (2 * half_q_words);
    all[i] = (col < half_q_words ? lo : hi)[e * half_q_words + col % half_q_words];
}
// Отладочный дамп q8-активации обеих ранок (сверка с базой): в capture только копируем в pinned,
// файл пишем на следующем вызове, когда события копий отпустили (стрим-синк здесь двербеллы морит)
constexpr int hq_bytes = entries * 8 * 36;
const char* g_hq_path = nullptr;
uint8_t* g_hq_pin[2] = {};
int32_t* g_hq_cnt = nullptr;
cudaStream_t g_hq_qs[2] = {};   // потоки обеих ранок: снаружи capture дожидаемся их простоя
bool g_hq_pending = false;
int g_hq_wr = 0, g_hq_layer = 0;
// подготовка — ТОЛЬКО вне capture (в run поток уже захвачен: pinned-аллокация и создание событий
// там падают): зовётся из make_qwen4_tp_moe, события создаются на своих устройствах
void hq_prepare(int owner, int peer) {
    if (g_hq_path == nullptr) {
        const char* e = std::getenv("DACAN_TP_GU_DUMP");
        if (e && e[0] != '\0') g_hq_path = e;
    }
    if (g_hq_path == nullptr || g_hq_pin[0] != nullptr) return;
    if (cudaHostAlloc((void**) &g_hq_pin[0], hq_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &g_hq_pin[1], hq_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &g_hq_cnt, sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
        g_hq_path = nullptr;
        return;
    }
    (void) owner;
    (void) peer;
}
void hq_flush() {
    if (!g_hq_pending) return;
    if (g_hq_qs[0] == nullptr || cudaStreamQuery(g_hq_qs[0]) == cudaErrorNotReady) return;
    if (FILE* f = std::fopen(g_hq_path, "ab")) {
        const int cnt = *g_hq_cnt;
        std::fprintf(f, "R L%d cnt=%d T%d\n", g_hq_layer, cnt, g_hq_wr++);
        std::fwrite(g_hq_pin[0], 1, (size_t) cnt * 8 * 36, f);
        std::fwrite(g_hq_pin[1], 1, (size_t) cnt * 8 * 36, f);
        std::fclose(f);
    }
    g_hq_pending = false;
}
// Bound by the window's real entries (*count), not the 4-token table size: a short
// window must not write rows for the stale entries past its own.
__global__ void publish_rows(const float* half, float* rows, const int32_t* count, int rank,
                             unsigned long long* calls) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= *count * (H / 2))
        return;
    if (i == 0)
        atomicAdd(calls, 1ULL);
    rows[(i / (H / 2)) * H + rank * (H / 2) + i % (H / 2)] = half[i];
}
// reduce: сумма частичных вкладов обеих карт; читает rows соседа по P2P
__global__ void sum_peer_rows(const float* own, const float* peer, float* out, const int32_t* count,
                              unsigned long long* calls) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i == 0)
        atomicAdd(calls, 1ULL);
    if (i < *count * H)
        out[i] = own[i] + peer[i];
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
    void initialize(int dev, const NativeExpertLayout& part) {
        device = dev;
        ck(cudaSetDevice(dev), "select rank");
        packet = alloc<Packet>(1);
        ptrs = alloc<unsigned long long>(entries);
        calls = alloc<unsigned long long>(1);
        ck(cudaMemset(calls, 0, sizeof(*calls)), "clear calls");
        scratch = alloc<uint8_t>(native_expert_scratch_bytes(entries, part.n_ff));
        rows = alloc<float>(entries * H);
        half_q = alloc<uint32_t>(entries * half_q_words);
        all_q = alloc<uint32_t>(entries * 2 * half_q_words);
        ck(cudaEventCreateWithFlags(&activated, cudaEventDisableTiming), "gate done event");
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
using CacheKey = std::tuple<int, int, int, uintptr_t>;
static std::mutex pack_mutex;
static std::map<CacheKey, std::weak_ptr<PeerWeights>> weight_cache;

struct Qwen4TpMoe {
    Rank rank[2];
    int owner = 0, layer = 0;
    NativeExpertLayout part{}, down{}, owner_gu{}, owner_down{}, owner_down_reduce{}, peer_down_reduce{};
    std::shared_ptr<PeerWeights> peer_weights;
    int mode = 0;   // 0 = gather, 1 = push (зеркало), 2 = reduce (частичные суммы через P2P)
    cudaStream_t helper{};
    cudaEvent_t fork{}, join{};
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
                              const uint64_t* offsets, int64_t stride, int64_t nslots, int mode) {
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
    p->mode = mode;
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
    // reduce: частичный down по своим 256 каналам на все 2048 строк. Owner читает
    // верхние 256 колонок прямо из своего блоба (шаг строки — полный 512-колоночный),
    // peer держит упакованные верхние 256 колонок плотными строками part.d_row.
    p->owner_down_reduce = p->part;
    p->owner_down_reduce.down_off = full.down_off;
    p->owner_down_reduce.d_row = full.d_row;
    p->peer_down_reduce = p->part;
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
    p->rank[0].initialize(owner, part);
    p->rank[1].initialize(peer, part);
    ck(cudaSetDevice(peer), "select peer");
    ck(cudaStreamCreateWithFlags(&p->helper, cudaStreamNonBlocking), "helper stream");
    ck(cudaEventCreateWithFlags(&p->join, cudaEventDisableTiming), "join event");
    ck(cudaSetDevice(owner), "select owner");
    ck(cudaEventCreateWithFlags(&p->fork, cudaEventDisableTiming), "fork event");
    hq_prepare(owner, peer);   // дамп активации — аллокации и события вне capture
    ck(cudaSetDevice(owner), "restore pack owner");
    const CacheKey key{owner, layer, mode, reinterpret_cast<uintptr_t>(cache)};
    std::lock_guard<std::mutex> lock(pack_mutex);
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
    // Stage a single peer half on the owner; do not download expert weights or reload the model.
    uint8_t* staging = nullptr;
    ck(cudaMalloc(&staging, part.bytes), "packing workspace");
    try {
        for (int e = 0; e < NE; ++e) {
            const int slot = slots[e];
            if (slot < 0 || (nslots > 0 && slot >= nslots))
                throw std::runtime_error("incomplete resident TP layer");
            const auto* src = cache + (offsets ? offsets[slot] : uint64_t(slot) * stride);
            ck(cudaMemcpy(staging, src + part.up_off, part.up_off, cudaMemcpyDeviceToDevice), "pack gate");
            ck(cudaMemcpy(staging + part.up_off, src + full.up_off + part.up_off, part.up_off,
                          cudaMemcpyDeviceToDevice),
               "pack up");
            if (p->mode == 2)
                // reduce: верхние 256 колонок каждой из всех H строк, плотные 256-колоночные строки
                ck(cudaMemcpy2D(staging + part.down_off, part.d_row,
                                src + full.down_off + part.d_row, full.d_row,
                                part.d_row, (size_t) H, cudaMemcpyDeviceToDevice),
                   "pack down columns");
            else
                ck(cudaMemcpy(staging + part.down_off, src + full.down_off + (H / 2) * full.d_row,
                              (H / 2) * full.d_row, cudaMemcpyDeviceToDevice),
                   "pack complete down rows");
            ck(cudaMemcpy(staging + part.scale_off, src + full.bytes, 4 * sizeof(float),
                          cudaMemcpyDeviceToDevice),
               "pack scales");
            ck(cudaMemcpyPeer(p->rank[1].blobs + e * part.bytes, peer, staging, owner, part.bytes),
               "move peer shard");
        }
    } catch (...) {
        cudaFree(staging);
        throw;
    }
    ck(cudaFree(staging), "free packing workspace");
    weight_cache[key] = p->peer_weights;
    std::fprintf(stderr,
                 "dacan TP2: native layer %d owner=%d peer=%d packed %zu peer bytes; only T=4, down=%s\n",
                 layer, owner, peer, size_t(NE) * part.bytes,
                 mode == 2 ? "partial Q8 reduce" : mode == 1 ? "full-dot Q8 push" : "full-dot Q8 gather");
    return p.release();
}

void qwen4_tp_dump_info(Qwen4TpMoe* p, Qwen4TpMoeDump* out) {
    out->half_q[0] = p->rank[0].half_q;
    out->half_q[1] = p->rank[1].half_q;
    out->in_q = p->rank[0].packet->xq;
    out->count = &p->rank[1].packet->count;
    out->helper = p->helper;
    out->peer_dev = p->rank[1].device;
    out->layer = p->layer;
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
    if (p->mode == 2) {
        // reduce: gu на своих 256 каналах, частичный down на все 2048 строк,
        // затем сумма двух вкладов через P2P (allreduce вместо gather).
        for (int r : {1, 0}) {
            auto& rank = p->rank[r];
            auto s = r ? p->helper : stream;
            auto* q = rank.packet;
            ck(cudaSetDevice(rank.device), "select reduce FFN rank");
            if (r)
                addresses<<<1, 32, 0, s>>>(q, rank.blobs, p->part.bytes, rank.ptrs);
            qwen4_tp_gu_q8(r ? p->part : p->owner_gu, r ? rank.ptrs : owner_ptr, q->starts, &q->count, q->tokens,
                           q->xq, reinterpret_cast<float*>(rank.scratch), rank.half_q, nullptr, r, s);
            qwen4_tp_down_half(r ? p->peer_down_reduce : p->owner_down_reduce,
                               r ? rank.ptrs : owner_ptr, q->starts, &q->count, q->dst, rank.half_q, rank.rows, s);
            if (r)
                ck(cudaEventRecord(p->join, s), "publish peer partial down");
        }
        ck(cudaStreamWaitEvent(stream, p->join, 0), "join reduce FFN ranks");
        sum_peer_rows<<<(entries * H + 255) / 256, 256, 0, stream>>>(
            a.rows, b.rows, full_rows, &a.packet->count, a.calls);
        ck(cudaGetLastError(), "sum partial down rows");
        return;
    }
    for (int r : {1, 0}) {
        auto& rank = p->rank[r];
        auto s = r ? p->helper : stream;
        auto* q = rank.packet;
        ck(cudaSetDevice(rank.device), "select FFN rank");
        if (r)
            addresses<<<1, 32, 0, s>>>(q, rank.blobs, p->part.bytes, rank.ptrs);
        qwen4_tp_gu_q8(r ? p->part : p->owner_gu, r ? rank.ptrs : owner_ptr, q->starts, &q->count, q->tokens,
                       q->xq, reinterpret_cast<float*>(rank.scratch),
                       p->mode == 1 ? rank.all_q : rank.half_q,
                       p->mode == 1 ? p->rank[1 - r].all_q : nullptr, r, s);
        ck(cudaEventRecord(rank.activated, s), "publish gate-half completion");
    }
    for (int r : {1, 0}) {
        auto& rank = p->rank[r];
        auto* q = rank.packet;
        auto s = r ? p->helper : stream;
        ck(cudaSetDevice(rank.device), "select down rank");
        ck(cudaStreamWaitEvent(s, p->rank[1 - r].activated, 0), "wait for both activated halves");
        if (p->mode == 0)
            gather_hidden<<<(entries * 2 * half_q_words + 255) / 256, 256, 0, s>>>(a.half_q, b.half_q,
                                                                                   rank.all_q);
        qwen4_tp_down_half(r ? p->down : p->owner_down, r ? rank.ptrs : owner_ptr, q->starts, &q->count,
                           q->dst, rank.all_q, rank.rows, s);
        publish_rows<<<entries*(H / 2) / 256, 256, 0, s>>>(rank.rows, full_rows, &q->count, r, rank.calls);
        ck(cudaGetLastError(), "assemble complete down rows");
        if (r)
            ck(cudaEventRecord(p->join, s), "publish peer down completion");
    }
    ck(cudaStreamWaitEvent(stream, p->join, 0), "join FFN ranks");
}
// ---------------------------------------------------------------- TP головы: половина словаря на ранк
namespace {
__global__ void copy_bytes_dev(uint8_t* to, const uint8_t* from, size_t n) {   // kernel-копия (в capture годится, в отличие от cudaMemcpyPeerAsync)
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        to[i] = from[i];
}
// строки половинных логитов: лучший (значение, индекс) по половине на каждый токен
__global__ void half_argmax(const float* __restrict__ l, int v, int t_cap, float* __restrict__ mxs,
                            int32_t* __restrict__ idxs) {
    __shared__ float sv[256];
    __shared__ int si[256];
    const int t = blockIdx.x;
    if (t >= t_cap)
        return;
    const float* row = l + (size_t) t * v;
    float best = -__int_as_float(0x7f800000);   // -inf
    int bi = 0;
    for (int i = threadIdx.x; i < v; i += blockDim.x)
        if (row[i] > best) { best = row[i]; bi = i; }
    sv[threadIdx.x] = best;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s && sv[threadIdx.x + s] > sv[threadIdx.x]) {
            sv[threadIdx.x] = sv[threadIdx.x + s];
            si[threadIdx.x] = si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        mxs[t] = sv[0];
        idxs[t] = si[0];
    }
}
// слияние пиков двух половин: индекс peer сдвигается на его диапазон
__global__ void merge_argmax(const float* __restrict__ om, const int32_t* __restrict__ oi,
                             const float* __restrict__ pm, const int32_t* __restrict__ pi, int v_half, int T,
                             int32_t* __restrict__ out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T)
        out[t] = pm[t] > om[t] ? pi[t] + v_half : oi[t];
}
// sampled: собрать половину peer в полные логиты (строка t, stride v)
__global__ void gather_half(float* __restrict__ full, const float* __restrict__ half, int v, int v_half, int vp,
                            int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * vp)
        return;
    const int t = i / vp, c = i % vp;
    full[(size_t) t * v + v_half + c] = half[(size_t) t * vp + c];
}
} // namespace

struct Qwen4TpHead {
    int owner = 0;
    int n_in = 0, v = 0, v_half = 0, t_cap = 0;
    float *own_logits = nullptr, *peer_logits = nullptr, *mx = nullptr;
    int32_t *ix = nullptr;
    uint8_t* peer_xq = nullptr;
    cudaStream_t helper{};
    cudaEvent_t fork{}, join{};
    ~Qwen4TpHead() {
        const int peer = 1 - owner;
        cudaSetDevice(peer);
        if (helper)
            cudaStreamSynchronize(helper);
        if (join)
            cudaEventDestroy(join);
        if (helper)
            cudaStreamDestroy(helper);
        cudaSetDevice(owner);
        if (fork)
            cudaEventDestroy(fork);
        // mx/ix: [0] owner, [1] peer
        cudaSetDevice(owner);
        if (own_logits) cudaFree(own_logits);
        if (mx) cudaFree(mx);
        if (ix) cudaFree(ix);
        cudaSetDevice(peer);
        if (peer_logits) cudaFree(peer_logits);
        if (peer_xq) cudaFree(peer_xq);
    }
};

Qwen4TpHead* make_qwen4_tp_head(int owner, int n_in, int64_t v, int t_cap) {
    RestoreDevice restore;
    int devices = 0;
    ck(cudaGetDeviceCount(&devices), "device count");
    if (devices != 2 || (owner != 0 && owner != 1) || n_in <= 0 || v < 2 || t_cap <= 0)
        throw std::runtime_error("TP head requires two GPUs and positive dimensions");
    const int peer = 1 - owner;
    auto p = std::make_unique<Qwen4TpHead>();
    p->owner = owner;
    p->n_in = n_in;
    p->v = (int) v;
    p->v_half = (int) (v / 2);
    p->t_cap = t_cap;
    ck(cudaSetDevice(owner), "select head owner");
    ck(cudaMalloc((void**) &p->own_logits, sizeof(float) * (size_t) t_cap * (v / 2)), "head own logits");
    ck(cudaMalloc((void**) &p->mx, sizeof(float) * (size_t) t_cap * 2), "head maxes");
    ck(cudaMalloc((void**) &p->ix, sizeof(int32_t) * (size_t) t_cap * 2), "head picks");
    ck(cudaEventCreateWithFlags(&p->fork, cudaEventDisableTiming), "head fork");
    ck(cudaSetDevice(peer), "select head peer");
    ck(cudaMalloc((void**) &p->peer_logits, sizeof(float) * (size_t) t_cap * (size_t) (v - v / 2)), "head peer logits");
    ck(cudaMalloc((void**) &p->peer_xq, (size_t) t_cap * (size_t) (n_in / 32) * 36), "head peer xq");
    ck(cudaStreamCreateWithFlags(&p->helper, cudaStreamNonBlocking), "head helper stream");
    ck(cudaEventCreateWithFlags(&p->join, cudaEventDisableTiming), "head join");
    std::fprintf(stderr, "dacan TPH: head split, owner=%d/%d vocab, halves on the peer\n", owner, p->v_half);
    return p.release();
}

bool run_qwen4_tp_head(Qwen4TpHead* p, int type, size_t row_bytes, const void* weights_owner, const void* weights_peer,
                       const void* xq, int T, int32_t* out, float* full_logits, void* stream, std::string* err) {
    if (T <= 0 || T > p->t_cap || row_bytes == 0) { *err = "TP head: window does not fit"; return false; }
    RestoreDevice restore;
    auto s = static_cast<cudaStream_t>(stream);
    const int peer = 1 - p->owner;
    const int vh = p->v_half, vp = p->v - vh;
    const size_t qb = (size_t) T * (size_t) (p->n_in / 32) * 36;
    // входной q8 - на peer (kernel-копия, годится в capture)
    ck(cudaEventRecord(p->fork, s), "head fork");
    ck(cudaSetDevice(peer), "head select peer");
    ck(cudaStreamWaitEvent(p->helper, p->fork, 0), "head peer waits");
    copy_bytes_dev<<<(qb + 255) / 256, 256, 0, p->helper>>>(p->peer_xq, (const uint8_t*) xq, qb);
    ck(cudaGetLastError(), "head send input");
    // peer: верхняя половина словаря
    native_mmvq(type, (const uint8_t*) weights_peer + (size_t) vh * row_bytes, p->peer_xq, p->peer_logits, p->n_in, vp, T,
                p->helper);
    if (ban_tokens_has())
        ban_tokens_range(p->peer_logits, T, vh, vp, p->helper);
    ck(cudaGetLastError(), "head peer mmvq");
    // owner: нижняя половина
    ck(cudaSetDevice(p->owner), "head select owner");
    native_mmvq(type, weights_owner, xq, p->own_logits, p->n_in, vh, T, s);
    if (ban_tokens_has())
        ban_tokens_range(p->own_logits, T, 0, vh, s);
    ck(cudaGetLastError(), "head owner mmvq");
    if (full_logits != nullptr) {
        // семплинг: половинки в общий буфер (хост-сэмплер читает его при temperature > 0)
        ck(cudaSetDevice(peer), "head gather select peer");
        gather_half<<<(T * vp + 255) / 256, 256, 0, p->helper>>>(full_logits, p->peer_logits, p->v, vh, vp, T);
        ck(cudaGetLastError(), "head gather peer");
        ck(cudaEventRecord(p->join, p->helper), "head gather done");
        ck(cudaSetDevice(p->owner), "head gather select owner");
        ck(cudaStreamWaitEvent(s, p->join, 0), "head gather join");
        gather_half<<<(T * vh + 255) / 256, 256, 0, s>>>(full_logits, p->own_logits, p->v, 0, vh, T);
        ck(cudaGetLastError(), "head gather own");
    }
    // greedy: пик каждой половины, слияние на owner
    half_argmax<<<T, 256, 0, s>>>(p->own_logits, vh, T, p->mx, p->ix);
    ck(cudaGetLastError(), "head own argmax");
    ck(cudaSetDevice(peer), "head argmax select peer");
    half_argmax<<<T, 256, 0, p->helper>>>(p->peer_logits, vp, T, p->mx + p->t_cap, p->ix + p->t_cap);
    ck(cudaGetLastError(), "head peer argmax");
    ck(cudaEventRecord(p->join, p->helper), "head picks done");
    ck(cudaSetDevice(p->owner), "head merge select owner");
    ck(cudaStreamWaitEvent(s, p->join, 0), "head merge join");
    merge_argmax<<<(T + 31) / 32, 32, 0, s>>>(p->mx, p->ix, p->mx + p->t_cap, p->ix + p->t_cap, vh, T, out);
    ck(cudaGetLastError(), "head merge");
    return true;
}

void free_qwen4_tp_head(Qwen4TpHead* p) noexcept { delete p; }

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
