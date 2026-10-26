// src/m3/minimax_m3.cpp - DACAN (25.10.2026): the minimax_m3 path of the engine - MiniMax-M3 (the `minimax_m3` GGUF of
// tools/m31_convert.py, MiniMax-M3.1-Flash) inside dacan, chosen by main() from the GGUF's general.architecture.
//
// The CPU path first, and the oracle the GPU path is checked against.  Every step is the reference's
// (tools/m31_etalon.py: torch float32 from the original safetensors, which answers the chat-format "capital of France"
// with 'Paris' at 1.0000) on the GGUF's own formats: Q8_0 attention, dense layers, shared expert and head (ggml-cpu's
// dots, the activations quantized to Q8_0 as llama.cpp's CPU backend does), NVFP4 routed experts (DACAN's AVX-512
// rows, nvfp4_avx512.cpp) times their per-expert `.scale` (1 / weight_global_scale), F32 norms and router.
//
//   * norms: y = x * rsqrt(mean(x^2) + eps) * w - every norm weight in the GGUF already holds Gemma's 1 + w;
//   * attention: GQA 64 query / 4 key-value heads of 128; per-head q/k norms; neox RoPE on the first 64 of the 128
//     dims (theta from the GGUF, 1e7); scale 1/sqrt(128); causal.  Dense: for a context of up to
//     (top_k_blocks + local_blocks) x block_size tokens (17 x 128) the model's sparse attention (MSA) picks every
//     block, so dense is exact there; the indexer path past it is the next step;
//   * layers 0 .. leading_dense_block_count-1: a dense MLP; the rest: 128 experts, top 4 by sigmoid(router) +
//     e_score_correction_bias, the chosen sigmoids (no bias) renormalised and times expert_weights_scale (2.0), plus
//     the shared expert (plain sum);
//   * activation swigluoai: clamp(g, max limit) * sigmoid(alpha * clamped g) * (clamp(u, -limit, limit) + 1).
//
// The command line is dacan's: --native <any shard of the GGUF> (or --model), --threads N (default: every physical
// core), --max-context N, --serve (the engine protocol of serve/server.py, see serve() below), and for checks
//   dacan --native <shard> --ids 1,2,3 [--n 16] [--chunk 64] [--dump file] [--verbose]
// which prints the prompt's next-token top-8 on stderr and greedy tokens on stdout; --dump writes the last prompt
// token's hidden state after every layer (n_layer x n_embd f32) and the logits (n_vocab f32) for tools/m3_compare.py.
// Options of the qwen4exp path that mean nothing here are reported and skipped.
#include "dacan/m3/minimax_m3.hpp"

#include "dacan/artifact/gguf_reader.hpp"
#include "dacan/artifact/gguf_split.hpp"
#include "dacan/kernels/cpu/nvfp4_avx512.hpp"
#include "dacan/kernels/cpu/pool.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(DACAN_M3_CUDA)
#include <cuda_runtime.h>

#include "dacan/kernels/elementwise.hpp"
#include "dacan/kernels/native_mmvq.hpp"
#include "dacan/kernels/native_rope.hpp"
#include "dacan/m3/minimax_m3_gpu.hpp"
#include "dacan/prefill/gemm.hpp"
#include "dacan/kernels/iq_kernels.hpp"
#endif
#ifndef DACAN_VERSION   // CMake defines it for the whole project; a lone compile of this file (a syntax check) has none
#define DACAN_VERSION "dev"
#endif

namespace {

using dacan::kernels::cpu::Nvfp4Act;

[[noreturn]] void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "dacan (minimax_m3): ");
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
    std::exit(1);
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeBF16 = 30, kTypeNvfp4 = 40;
size_t q8_row(int64_t n) { return (size_t) (n / 32) * 34; }      // block_q8_0: fp16 d + 32 int8
size_t nv_row(int64_t n) { return (size_t) (n / 64) * 36; }      // block_nvfp4: 4 UE4M3 + 32 bytes of codes

ggml_vec_dot_t g_q8_dot = nullptr;
ggml_from_float_t g_q8_quant = nullptr;
ggml_to_float_t g_q8_deq = nullptr;

/// The path's threads: the caller and n - 1 workers, each pinned to its own physical core (DACAN's topology), one
/// static range of the items each per call - a GEMV's rows stay contiguous per thread.  A worker spins for a while
/// after a call (decode makes ~10 calls a layer, microseconds apart) and then sleeps on a condition variable (between
/// requests).  No OpenMP: the engine binary keeps no extra runtime.
class ForPool {
public:
    explicit ForPool(int n) : n_(std::max(1, n)) {
        // the CPUs in the order the threads take them: one per physical core first (DACAN's topology), then, past the
        // core count, the cores' second hardware threads, the NUMA nodes alternating so both sockets get the same share.
        // 26.10.2026: Vadim's --threads 118 left the pool unpinned, every thread on "node 0" - the expert arena was not
        // built and the experts were read from the NVMe.
        std::vector<int> cores = dacan::kernels::cpu::physical_cores(false);
        const int n_phys = (int) cores.size();
        if (n_phys < n_) {
            const std::vector<std::vector<int>> per_node = dacan::kernels::cpu::numa_logical_cpus();
            std::vector<std::vector<int>> sib(per_node.size());
            for (size_t nd = 0; nd < per_node.size(); ++nd)
                for (int c : per_node[nd])
                    if (std::find(cores.begin(), cores.end(), c) == cores.end()) sib[nd].push_back(c);
            for (size_t i = 0;; ++i) {
                bool any = false;
                for (const auto& s : sib)
                    if (i < s.size()) {
                        cores.push_back(s[i]);
                        any = true;
                    }
                if (!any) break;
            }
        }
        const bool pin = (int) cores.size() >= n_;
        n_core_ = pin ? std::min(n_, n_phys) : n_;
        width_ = n_core_;
        node_.assign((size_t) n_, 0);                   // the NUMA node of each thread's CPU (0 unpinned)
        if (pin)
            for (int i = 0; i < n_; ++i) node_[(size_t) i] = std::max(0, dacan::kernels::cpu::numa_node_of_cpu(cores[(size_t) i]));
        if (pin) dacan::kernels::cpu::pin_current_thread(cores[0]);
        for (int i = 1; i < n_; ++i)
            th_.emplace_back([this, i, pin, core = pin ? cores[(size_t) i] : -1] {
                if (pin) dacan::kernels::cpu::pin_current_thread(core);
                worker(i);
            });
        if (!pin)
            std::fprintf(stderr, "dacan (minimax_m3): %d threads (not pinned: more than the CPUs)\n", n_);
        else if (n_ > n_phys)
            std::fprintf(stderr, "dacan (minimax_m3): %d threads: one per physical core (%d) and %d on the cores' second "
                         "hardware threads (those for the prompt's chunks only)\n", n_, n_phys, n_ - n_phys);
        else
            std::fprintf(stderr, "dacan (minimax_m3): %d threads, one per physical core\n", n_);
    }
    ~ForPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
            gen_.fetch_add(1, std::memory_order_release);
            gen_wide_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        cv_wide_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return n_; }
    /// the threads the calls use now: all of them (wide) or one per physical core (narrow, the default)
    int width() const { return width_; }
    /// 26.10.2026, Vadim's --threads 128 (the cores' second hardware threads too), measured on one text and seed: the
    /// prompt read 108.8 -> 118.6 t/s, the decode 15.4 -> 14.1 t/s (a token's work is small, a core's two threads share
    /// it, the router and the expert lists synchronize 128 threads).  So the calls of a prompt chunk are wide and a
    /// decode step's narrow: the second threads wait on their own counter and sleep through the decode.
    void set_wide(bool w) { width_ = w ? n_ : n_core_; }
    int node(int id) const { return node_[(size_t) id]; }
    int nodes() const { return 1 + *std::max_element(node_.begin(), node_.end()); }
    /// f(begin, end) over [0, n) split into one contiguous range per thread of the width; returns when every range is
    /// done.
    void for_range(int64_t n, const std::function<void(int64_t, int64_t)>& f) {
        if (n <= 0) return;
        const int w = width_;
        if (w == 1 || n == 1) {
            f(0, n);
            return;
        }
        job_ = &f;
        items_ = n;
        cur_w_ = w;
        pending_.store(w - 1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);   // a worker between its check and its wait cannot miss the call
            gen_.fetch_add(1, std::memory_order_release);
            if (w > n_core_) gen_wide_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        if (w > n_core_) cv_wide_.notify_all();
        part(0);
        while (pending_.load(std::memory_order_acquire) != 0) pause();
        job_ = nullptr;
    }

private:
    static void pause() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    void part(int id) {
        const int64_t b = items_ * id / cur_w_, e = items_ * (id + 1) / cur_w_;
        if (b < e) (*job_)(b, e);
    }
    void worker(int id) {
        // DACAN_M3_SPIN: the pauses a worker spins for before it sleeps (default 20000).  26.10.2026: a token's layer
        // waits ~0.6 ms for the card between two expert steps - longer than the spin, so every layer woke 63 sleeping
        // threads again (a check whether that is where the decode's experts lose their time).
        static const long spin_max = [] {
            const char* v = std::getenv("DACAN_M3_SPIN");
            return v && std::atol(v) > 0 ? std::atol(v) : 20000L;
        }();
        // a thread on a core's second hardware thread takes the wide calls only
        const bool second = id >= n_core_;
        std::atomic<uint64_t>& gen = second ? gen_wide_ : gen_;
        std::condition_variable& cv = second ? cv_wide_ : cv_;
        uint64_t seen = 0;
        for (;;) {
            for (long spin = 0;; ++spin) {
                if (gen.load(std::memory_order_acquire) != seen) break;
                if (spin < spin_max) {
                    pause();
                    continue;
                }
                std::unique_lock<std::mutex> lk(mu_);
                cv.wait(lk, [&] { return gen.load(std::memory_order_acquire) != seen; });
                break;
            }
            seen = gen.load(std::memory_order_acquire);
            if (quit_) return;
            part(id);
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }
    int n_;
    int n_core_ = 1;                                    // the threads on a core's first hardware thread (ids 0 ..)
    int width_ = 1;
    int cur_w_ = 1;                                     // the width of the call under way
    std::vector<int> node_;
    std::vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<uint64_t> gen_wide_{0};
    std::atomic<int> pending_{0};
    const std::function<void(int64_t, int64_t)>* job_ = nullptr;
    int64_t items_ = 0;
    std::atomic<bool> quit_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_wide_;
};

ForPool* g_pool = nullptr;
void par(int64_t n, const std::function<void(int64_t, int64_t)>& f) { g_pool->for_range(n, f); }

/// f(i) for i in [0, n), the items handed out one at a time to whichever thread is free - for uneven items.
/// 26.10.2026: a chunk's 2048 expert picks fall unevenly over 128 experts, and one static range per thread (par) left
/// three or four threads on the busiest experts while the rest slept - a prompt read kept 10 of 48 cores busy.
void par_dyn(int64_t n, const std::function<void(int64_t)>& f) {
    if (n <= 0) return;
    std::atomic<int64_t> next{0};
    par(std::min<int64_t>(n, g_pool->width()), [&](int64_t, int64_t) {
        for (int64_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) f(i);
    });
}

/// f(node, i) for the items of one list per NUMA node (n0 for node 0, n1 for node 1): a thread takes its own node's
/// items first, then the other node's, one at a time - the experts' halves live in their node's memory (the arena).
void par_numa(int64_t n0, int64_t n1, const std::function<void(int, int64_t)>& f) {
    if (n0 + n1 <= 0) return;
    std::atomic<int64_t> next[2];
    next[0].store(0, std::memory_order_relaxed);
    next[1].store(0, std::memory_order_relaxed);
    const int64_t n[2] = {n0, n1};
    par(g_pool->width(), [&](int64_t b, int64_t) {
        const int me = std::min(1, g_pool->node((int) b));
        for (int pass = 0; pass < 2; ++pass) {
            const int nd = pass ? 1 - me : me;
            for (int64_t i; (i = next[nd].fetch_add(1, std::memory_order_relaxed)) < n[nd];) f(nd, i);
        }
    });
}

#if defined(__linux__)
/// `bytes` of anonymous memory bound to NUMA node `node` (mbind MPOL_BIND before the first touch: with
/// vm.zone_reclaim_mode 0 a node full of file cache otherwise hands its first touches to the other node - the engine's
/// arena 08.10).  4 KiB pages: 2 MiB ones read slower on .105 (08.10).
uint8_t* numa_alloc(size_t bytes, int node) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) die("the expert arena: mmap of %zu bytes: %s", bytes, std::strerror(errno));
    madvise(p, bytes, MADV_NOHUGEPAGE);
    unsigned long mask = 1UL << node;
    if (syscall(SYS_mbind, p, bytes, 2 /* MPOL_BIND */, &mask, (unsigned long) (8 * sizeof mask), 0) != 0)
        std::fprintf(stderr, "dacan (minimax_m3): mbind to node %d: %s - the arena's pages go where they are touched\n", node,
                     std::strerror(errno));
    return (uint8_t*) p;
}

/// of `n` pages sampled evenly over [p, p + bytes): how many lie on NUMA node `node` (move_pages, query only)
int pages_on_node(const uint8_t* p, size_t bytes, int node, int n) {
    std::vector<void*> pg((size_t) n);
    std::vector<int> st((size_t) n, -1);
    for (int i = 0; i < n; ++i) pg[(size_t) i] = (void*) (((uintptr_t) p + bytes / (size_t) n * (size_t) i) & ~(uintptr_t) 4095);
    if (syscall(SYS_move_pages, 0, (unsigned long) n, pg.data(), nullptr, st.data(), 0) != 0) return -1;
    return (int) std::count(st.begin(), st.end(), node);
}

/// the page cache under a file-backed range out (MADV_PAGEOUT): what was copied into the arena is not kept twice
void pageout(const void* p, size_t n) {
#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif
    const uintptr_t a = ((uintptr_t) p + 4095) & ~(uintptr_t) 4095, e = ((uintptr_t) p + n) & ~(uintptr_t) 4095;
    if (e > a) madvise((void*) a, (size_t) (e - a), MADV_PAGEOUT);
}
#endif

/// a . b over n floats, summed in double: on an AVX-512 CPU four accumulators of 16 fp32 products and the 64 lanes in
/// double (the router of a chunk is T x 128 x 6144 products a layer - the scalar double loop took 12 ms of 48 cores a
/// layer, 0.7 s a chunk); elsewhere the double loop.  The file is built for the engine's baseline, so the AVX-512 body
/// carries its own target and is chosen at run time.
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,fma"))) double dot_f32_avx512(const float* a, const float* b, int64_t n, int64_t& i) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (; i + 64 <= n; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    alignas(64) float lane[64];
    _mm512_store_ps(lane, s0);
    _mm512_store_ps(lane + 16, s1);
    _mm512_store_ps(lane + 32, s2);
    _mm512_store_ps(lane + 48, s3);
    double d = 0.0;
    for (int j = 0; j < 64; ++j) d += (double) lane[j];
    return d;
}
const bool g_avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
#endif
inline float dot_f32(const float* a, const float* b, int64_t n) {
    double d = 0.0;
    int64_t i = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (g_avx512) d = dot_f32_avx512(a, b, n, i);
#endif
    for (; i < n; ++i) d += (double) a[i] * b[i];
    return (float) d;
}

/// madvise(MADV_WILLNEED) on a file-backed range: the kernel reads it ahead in big asynchronous requests instead of
/// one 4 KiB fault at a time (the model on NFS paged in at 60 MB/s by faults, 25.10).
void willneed(const void* p, size_t n) {
#if !defined(_WIN32)
    if (!n) return;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095;
    madvise((void*) a, (size_t) ((uintptr_t) p + n - a), MADV_WILLNEED);
#else
    (void) p;
    (void) n;
#endif
}

/// willneed() on its own thread, in order: a request for a whole layer of experts never stalls the compute.
class Prefetcher {
public:
    Prefetcher() : th_([this] { loop(); }) {}
    ~Prefetcher() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        th_.join();
    }
    void add(const void* p, size_t n) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.emplace_back(p, n);
        }
        cv_.notify_one();
    }

private:
    void loop() {
        for (;;) {
            std::pair<const void*, size_t> r;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
                if (q_.empty()) return;
                r = q_.front();
                q_.pop_front();
            }
            willneed(r.first, r.second);
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::pair<const void*, size_t>> q_;
    bool stop_ = false;
    std::thread th_;   // last: it starts once the members it uses exist
};

struct Geo {
    int64_t n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    int64_t n_ff = 0, n_ff_exp = 0, n_ff_shexp = 0, n_dense = 0, n_expert = 0, n_used = 0, n_vocab = 0;
    float eps = 1e-6f, rope_base = 1e7f, exp_scale = 1.0f, alpha = 1.702f, limit = 7.0f;
    int64_t idx_block = 128, idx_topk = 16, idx_local = 1;
    // MSA's index branch (minimax_m3.attention.indexer.*): one index query head per GQA group, one shared index key
    int64_t idx_heads = 0, idx_dim = 0;
    bool msa = false;                                   // the GGUF has the indexer's weights on every layer
    int64_t bos = -1, eos = -1;
};

struct Layer {
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const uint8_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    const uint8_t *idx_q = nullptr, *idx_k = nullptr;                 // BF16 [idx_heads * idx_dim][n_embd], [idx_dim][n_embd]
    const float *idx_q_norm = nullptr, *idx_k_norm = nullptr;         // [idx_dim], 1 + w baked in as for q / k
    bool moe = false;
    const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;   // dense MLP, or the shared expert (Q8_0)
    int64_t ff = 0;                                                   // their width
    const float *router = nullptr, *bias = nullptr;                   // [n_expert][n_embd], [n_expert]
    const uint8_t *gate_exps = nullptr, *up_exps = nullptr, *down_exps = nullptr;   // NVFP4 [n_expert][rows][...]
    const float *s_gate = nullptr, *s_up = nullptr, *s_down = nullptr;              // per expert
};

class Model {
public:
    explicit Model(const std::string& path) : gg_(dacan::GgufModel::open(path)) {
        const auto* arch = gg_.meta().get("general.architecture");
        if (!arch || arch->s != "minimax_m3")
            die("%s: general.architecture is '%s', this path runs 'minimax_m3'", path.c_str(), arch ? arch->s.c_str() : "?");
        Geo& g = geo;
        g.n_layer = num("block_count");
        g.n_embd = num("embedding_length");
        g.n_head = num("attention.head_count");
        g.n_head_kv = num("attention.head_count_kv");
        g.head_dim = num("attention.key_length");
        g.n_rot = num("rope.dimension_count");
        g.n_ff = num("feed_forward_length");
        g.n_ff_exp = num("expert_feed_forward_length");
        g.n_ff_shexp = num("expert_shared_feed_forward_length");
        g.n_dense = num("leading_dense_block_count");
        g.n_expert = num("expert_count");
        g.n_used = num("expert_used_count");
        g.eps = (float) num_f("attention.layer_norm_rms_epsilon");
        g.rope_base = (float) num_f("rope.freq_base");
        g.exp_scale = (float) num_f("expert_weights_scale");
        g.alpha = (float) num_f("swiglu_alpha");
        g.limit = (float) num_f("swiglu_limit");
        g.idx_block = num("attention.indexer.block_size");
        g.idx_topk = num("attention.indexer.top_k_blocks");
        g.idx_local = num("attention.indexer.local_blocks");
        if (gg_.meta().get("minimax_m3.attention.indexer.head_count") && gg_.find("blk.0.indexer.attn_q.weight")) {
            g.idx_heads = num("attention.indexer.head_count");
            g.idx_dim = num("attention.indexer.key_length");
            const auto* sc = gg_.meta().get("minimax_m3.attention.indexer.score");
            if (sc && sc->s != "max") die("indexer score '%s': this path pools a block by max", sc->s.c_str());
            if (num("attention.indexer.init_blocks") != 0 || g.idx_local != 1) die("indexer init/local blocks other than 0/1");
            g.msa = true;
        }
        if (const auto* v = gg_.meta().get("tokenizer.ggml.bos_token_id")) g.bos = (int64_t) v->num();
        if (const auto* v = gg_.meta().get("tokenizer.ggml.eos_token_id")) g.eos = (int64_t) v->num();
        if (num("expert_gating_func") != 2) die("expert_gating_func is not sigmoid (2)");
        if (g.msa && (g.idx_dim != g.head_dim || g.idx_heads <= 0 || g.n_head % g.idx_heads || g.idx_topk < 1 || g.idx_topk > 32))
            die("indexer: %lld heads of %lld, top %lld - this path takes heads of head_dim dividing the query heads, top <= 32",
                (long long) g.idx_heads, (long long) g.idx_dim, (long long) g.idx_topk);
        if (g.n_rot % 2 || g.n_rot > g.head_dim || g.head_dim > 512 || g.n_head % g.n_head_kv || g.n_embd % 64 || g.n_ff_exp % 64)
            die("unexpected geometry");
        if (g.n_embd > dacan::kernels::cpu::kNvfp4MaxN || g.n_ff_exp > dacan::kernels::cpu::kNvfp4MaxN)
            die("n_embd %lld / n_ff_exp %lld over kNvfp4MaxN %d", (long long) g.n_embd, (long long) g.n_ff_exp,
                dacan::kernels::cpu::kNvfp4MaxN);

        const int64_t E = g.n_embd, HD = g.head_dim, QD = g.n_head * HD, KD = g.n_head_kv * HD;
        token_embd = tensor("token_embd.weight", kTypeQ8_0, {E, -1});
        g.n_vocab = (int64_t) gg_.find("token_embd.weight")->shape[1];
        output = tensor("output.weight", kTypeQ8_0, {E, g.n_vocab});
        output_norm = (const float*) tensor("output_norm.weight", kTypeF32, {E});
        layers.resize((size_t) g.n_layer);
        for (int64_t l = 0; l < g.n_layer; ++l) {
            Layer& L = layers[(size_t) l];
            const std::string b = "blk." + std::to_string(l) + ".";
            L.attn_norm = (const float*) tensor(b + "attn_norm.weight", kTypeF32, {E});
            L.ffn_norm = (const float*) tensor(b + "ffn_norm.weight", kTypeF32, {E});
            L.q_norm = (const float*) tensor(b + "attn_q_norm.weight", kTypeF32, {HD});
            L.k_norm = (const float*) tensor(b + "attn_k_norm.weight", kTypeF32, {HD});
            L.wq = tensor(b + "attn_q.weight", kTypeQ8_0, {E, QD});
            L.wk = tensor(b + "attn_k.weight", kTypeQ8_0, {E, KD});
            L.wv = tensor(b + "attn_v.weight", kTypeQ8_0, {E, KD});
            L.wo = tensor(b + "attn_output.weight", kTypeQ8_0, {QD, E});
            if (g.msa) {
                L.idx_q = tensor(b + "indexer.attn_q.weight", kTypeBF16, {E, g.idx_heads * g.idx_dim});
                L.idx_k = tensor(b + "indexer.attn_k.weight", kTypeBF16, {E, g.idx_dim});
                L.idx_q_norm = (const float*) tensor(b + "indexer.q_norm.weight", kTypeF32, {g.idx_dim});
                L.idx_k_norm = (const float*) tensor(b + "indexer.k_norm.weight", kTypeF32, {g.idx_dim});
            }
            L.moe = l >= g.n_dense;
            if (!L.moe) {
                L.ff = g.n_ff;
                L.gate = tensor(b + "ffn_gate.weight", kTypeQ8_0, {E, L.ff});
                L.up = tensor(b + "ffn_up.weight", kTypeQ8_0, {E, L.ff});
                L.down = tensor(b + "ffn_down.weight", kTypeQ8_0, {L.ff, E});
                continue;
            }
            const int64_t X = g.n_expert, F = g.n_ff_exp;
            L.ff = g.n_ff_shexp;
            L.gate = tensor(b + "ffn_gate_shexp.weight", kTypeQ8_0, {E, L.ff});
            L.up = tensor(b + "ffn_up_shexp.weight", kTypeQ8_0, {E, L.ff});
            L.down = tensor(b + "ffn_down_shexp.weight", kTypeQ8_0, {L.ff, E});
            L.router = (const float*) tensor(b + "ffn_gate_inp.weight", kTypeF32, {E, X});
            L.bias = (const float*) tensor(b + "exp_probs_b.bias", kTypeF32, {X});
            L.gate_exps = tensor(b + "ffn_gate_exps.weight", kTypeNvfp4, {E, F, X});
            L.up_exps = tensor(b + "ffn_up_exps.weight", kTypeNvfp4, {E, F, X});
            L.down_exps = tensor(b + "ffn_down_exps.weight", kTypeNvfp4, {F, E, X});
            L.s_gate = (const float*) tensor(b + "ffn_gate_exps.scale", kTypeF32, {X});
            L.s_up = (const float*) tensor(b + "ffn_up_exps.scale", kTypeF32, {X});
            L.s_down = (const float*) tensor(b + "ffn_down_exps.scale", kTypeF32, {X});
        }
    }

    /// Reads every tensor but the routed experts once, so the first tokens do not page them in one 4 KiB fault at a
    /// time; the experts page in as they are routed to.
    void warm_dense() const {
        double t0 = now_s();
        std::vector<std::pair<const uint8_t*, uint64_t>> r;
        uint64_t bytes = 0;
        for (size_t s = 0; s < gg_.size(); ++s)
            for (const auto& t : gg_.shard(s).tensors()) {
                if (t.name.find("_exps.weight") != std::string::npos) continue;
                r.emplace_back(gg_.shard(s).tensor_data(t), dacan::tensor_payload_bytes(t));
                bytes += r.back().second;
            }
        // every range asked for first (the reads overlap), then touched by all threads in 4 MiB pieces
        for (const auto& x : r) willneed(x.first, (size_t) x.second);
        std::vector<std::pair<const uint8_t*, uint64_t>> piece;
        for (const auto& x : r)
            for (uint64_t o = 0; o < x.second; o += 4u << 20) piece.emplace_back(x.first + o, std::min<uint64_t>(4u << 20, x.second - o));
        par((int64_t) piece.size(), [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const volatile uint8_t* p = piece[(size_t) i].first;
                for (uint64_t o = 0; o < piece[(size_t) i].second; o += 4096) (void) p[o];
            }
        });
        std::fprintf(stderr, "dacan (minimax_m3): %.1f GB of non-expert weights read in %.1f s\n", bytes / 1e9, now_s() - t0);
    }

    /// The bytes of layer l's routed experts (gate, up, down): whole tensors (e < 0), or one expert's slices.
    void expert_ranges(int64_t l, int64_t e, std::vector<std::pair<const void*, size_t>>& out) const {
        const Layer& L = layers[(size_t) l];
        if (!L.moe) return;
        const size_t gu = (size_t) geo.n_ff_exp * nv_row(geo.n_embd), d = (size_t) geo.n_embd * nv_row(geo.n_ff_exp);
        if (e < 0) {
            out.emplace_back(L.gate_exps, gu * (size_t) geo.n_expert);
            out.emplace_back(L.up_exps, gu * (size_t) geo.n_expert);
            out.emplace_back(L.down_exps, d * (size_t) geo.n_expert);
        } else {
            out.emplace_back(L.gate_exps + gu * (size_t) e, gu);
            out.emplace_back(L.up_exps + gu * (size_t) e, gu);
            out.emplace_back(L.down_exps + d * (size_t) e, d);
        }
    }

    Geo geo;
    std::vector<Layer> layers;
    const uint8_t* token_embd = nullptr;
    const uint8_t* output = nullptr;
    const float* output_norm = nullptr;

private:
    int64_t num(const char* key) const {
        const auto* v = gg_.meta().get(std::string("minimax_m3.") + key);
        if (!v || !v->is_num()) die("metadata minimax_m3.%s missing", key);
        return (int64_t) v->num();
    }
    double num_f(const char* key) const {
        const auto* v = gg_.meta().get(std::string("minimax_m3.") + key);
        if (!v || !v->is_num()) die("metadata minimax_m3.%s missing", key);
        return v->num();
    }
    /// The tensor's bytes, after checking its type and GGUF-order shape (-1: any).
    const uint8_t* tensor(const std::string& name, int type, std::initializer_list<int64_t> ne) const {
        size_t s = 0;
        const dacan::TensorInfo* t = gg_.find(name, &s);
        if (!t) die("tensor %s missing", name.c_str());
        if ((int) t->type != type) die("tensor %s is %s, expected type %d", name.c_str(), t->type_name(), type);
        if (t->shape.size() != ne.size()) die("tensor %s has %zu dims, expected %zu", name.c_str(), t->shape.size(), ne.size());
        size_t i = 0;
        for (int64_t d : ne) {
            if (d >= 0 && (int64_t) t->shape[i] != d)
                die("tensor %s dim %zu is %llu, expected %lld", name.c_str(), i, (unsigned long long) t->shape[i], (long long) d);
            ++i;
        }
        if (!gg_.in_bounds(*t, s)) die("tensor %s runs past its file", name.c_str());
        return gg_.shard(s).tensor_data(*t);
    }

    dacan::GgufModel gg_;
};

// y[t][r] = W[r] . xq[t]: a Q8_0 matrix (n_out rows of n_in) against T Q8_0 activation rows
void gemv_q8(const uint8_t* W, int64_t n_in, int64_t n_out, const uint8_t* xq, int T, float* y) {
    const size_t rb = q8_row(n_in);
    par(n_out, [&](int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r) {
            const uint8_t* w = W + (size_t) r * rb;
            for (int t = 0; t < T; ++t) {
                float s = 0.0f;
                g_q8_dot((int) n_in, &s, 0, w, 0, xq + (size_t) t * rb, 0, 1);
                y[(size_t) t * n_out + r] = s;
            }
        }
    });
}

void quant_rows(const float* x, int64_t n, int T, uint8_t* xq) {
    par(T, [&](int64_t b, int64_t e) {
        for (int64_t t = b; t < e; ++t) g_q8_quant(x + (size_t) t * n, xq + (size_t) t * q8_row(n), n);
    });
}

inline void rms_norm(const float* x, const float* w, int64_t n, float eps, float* y) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    const float r = (float) (1.0 / std::sqrt(ss / (double) n + (double) eps));
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

inline float swigluoai(float g, float u, float alpha, float limit) {
    g = std::min(g, limit);
    u = std::max(-limit, std::min(u, limit));
    return g / (1.0f + std::exp(-alpha * g)) * (u + 1.0f);
}

class Engine {
public:
    Engine(const Model& m, int64_t ctx, int chunk) : m_(m), g_(m.geo), ctx_(ctx), chunk_(chunk) {
        // the K/V cache of the CPU path is allocated by its first forward (the GPU path keeps its own on the cards)
        // the rope table: cos/sin of pos * base^(-2i/n_rot), computed in double as the reference does
        const int64_t half = g_.n_rot / 2;
        rope_cos_.resize((size_t) (ctx_ * half));
        rope_sin_.resize((size_t) (ctx_ * half));
        for (int64_t p = 0; p < ctx_; ++p)
            for (int64_t i = 0; i < half; ++i) {
                const double inv = std::pow((double) g_.rope_base, -2.0 * (double) i / (double) g_.n_rot);
                const double a = (double) p * inv;
                rope_cos_[(size_t) (p * half + i)] = (float) std::cos(a);
                rope_sin_[(size_t) (p * half + i)] = (float) std::sin(a);
            }
    }

    void reset(int64_t n = 0) { n_past_ = n; }

    /// How many of a prompt's `left` tokens to hand to run() at once (serve's pieces): a layer-major run when that path
    /// is on and the rest is long enough - run()'s even split - else one chunk.
    size_t prompt_step(size_t left) const {
#if defined(DACAN_M3_CUDA)
        if (lm_ready_ && !gdev_.empty() && left >= (size_t) lm_min_t_) {
            const size_t n_runs = (left + (size_t) lm_tokens_ - 1) / (size_t) lm_tokens_;
            return std::min<size_t>((size_t) lm_tokens_, (left + n_runs - 1) / n_runs);
        }
#endif
        return std::min<size_t>((size_t) chunk_, left);
    }

    /// Runs `ids` (appended at n_past) through the model in chunks; logits of the last one into `logits`.
    /// `dump` (optional): the last token's hidden state after every layer.
    void run(const std::vector<int32_t>& ids, std::vector<float>& logits, std::vector<float>* dump) {
        // DACAN_M3_WIDE_MIN_T: a chunk of this many tokens and more runs on all the pool's threads, the cores' second
        // hardware threads too (ForPool::set_wide); a shorter one - a decode step - on one thread per physical core
        static const int wide_min_t = [] {
            const char* v = std::getenv("DACAN_M3_WIDE_MIN_T");
            return v && std::atoi(v) > 0 ? std::atoi(v) : kWholeLayerTokens;
        }();
        for (size_t s = 0; s < ids.size();) {
#if defined(DACAN_M3_CUDA)
            // the layer-major path for a long enough rest of the prompt: runs of up to lm_tokens_, split evenly (9000
            // tokens = two runs of 4500, not 8192 and a short tail on the CPU)
            if (lm_ready_ && !gdev_.empty() && ids.size() - s >= (size_t) lm_min_t_) {
                const size_t left = ids.size() - s, n_runs = (left + (size_t) lm_tokens_ - 1) / (size_t) lm_tokens_;
                const int T = (int) std::min<size_t>((size_t) lm_tokens_, (left + n_runs - 1) / n_runs);
                const bool last = s + (size_t) T == ids.size();
                g_pool->set_wide(false);
                forward_gpu_lm(ids.data() + s, T, last ? &logits : nullptr, last ? dump : nullptr);
                s += (size_t) T;
                continue;
            }
#endif
            const int T = (int) std::min<size_t>((size_t) chunk_, ids.size() - s);
            const bool last = s + (size_t) T == ids.size();
            const int32_t* at = ids.data() + s;
            s += (size_t) T;
            g_pool->set_wide(T >= wide_min_t);
#if defined(DACAN_M3_CUDA)
            if (!gdev_.empty()) {
                forward_gpu(at, T, last ? &logits : nullptr, last ? dump : nullptr);
                continue;
            }
#endif
            forward(at, T, last ? &logits : nullptr, last ? dump : nullptr);
        }
    }

    bool verbose = false;
    /// --vram-reserve-mib: the VRAM every card keeps free (the qwen4exp path's default, 700 MiB)
    size_t vram_reserve = (size_t) 700 << 20;
#if defined(DACAN_M3_CUDA)
    /// --kv: how the cards keep the K/V cache (26.10.2026, Vadim: «при 32-битном хранении 512K требует 120 ГБ, так пусть
    /// не хранит в этом формате»).  The engine's names: f32 | fp16 | int8 (the default) | k8v4 | q4_0; 512K tokens on
    /// two 22 GB cards: int8 ~33 GB (cut to what fits), k8v4 ~27 GB, q4_0 ~20 GB.  false for a name it does not know.
    dacan::m3::KvFmt kv_k = dacan::m3::KvFmt::I8, kv_v = dacan::m3::KvFmt::I8;
    static const char* kv_name_of(dacan::m3::KvFmt k, dacan::m3::KvFmt v) {
        using F = dacan::m3::KvFmt;
        if (k == F::F32) return "f32";
        if (k == F::F16) return "fp16";
        if (k == F::I8) return v == F::Q4 ? "k8v4" : "int8";
        return "q4_0";
    }
    bool set_kv(const std::string& name) {
        using F = dacan::m3::KvFmt;
        if (name == "f32") kv_k = kv_v = F::F32;
        else if (name == "fp16" || name == "f16") kv_k = kv_v = F::F16;
        else if (name == "int8" || name == "q8_0") kv_k = kv_v = F::I8;
        else if (name == "k8v4") { kv_k = F::I8; kv_v = F::Q4; }
        else if (name == "q4_0" || name == "q4") kv_k = kv_v = F::Q4;
        else return false;
        return true;
    }
#endif
    /// the K/V cache's name for INFO kv= (the web page's About: int8 "8-bit", q4_0 "4-bit", fp16 "16-bit")
    std::string kv_name() const {
#if defined(DACAN_M3_CUDA)
        if (on_gpu()) return kv_name_of(kv_k, kv_v);
#endif
        return "f32";                                    // the CPU path keeps F32 rows in RAM
    }
    /// the context the engine runs: the asked one, or on the GPU path the largest that fits the cards (init_gpu)
    int64_t context() const { return ctx_; }

    /// MiniMax Sparse Attention (26.10.2026): on when the GGUF has the indexer and --dense-attn is not given; a query
    /// that sees more than idx_topk blocks of idx_block tokens attends to its own block and the idx_topk - 1 best
    /// others (up to 2048 tokens) - below that it is the dense attention exactly.  --layers N runs the first N layers
    /// only (a check of the attention on the dense layers 0-2, no expert read; no logits then).
    bool dense_attn = false;
    int64_t layers_limit = 0;
    bool msa() const { return msa_; }
    /// the indexer's BF16 weights as Q8_0 rows, for both paths (call once, before init_gpu)
    void prepare_msa() {
        msa_ = g_.msa && !dense_attn;
        if (!msa_) return;
        const int64_t E = g_.n_embd, IH = g_.idx_heads, ID = g_.idx_dim;
        idxq8_.assign((size_t) g_.n_layer, {});
        idxk8_.assign((size_t) g_.n_layer, {});
        auto conv = [&](const uint8_t* bf, int64_t rows, std::vector<uint8_t>& out) {
            out.resize((size_t) rows * q8_row(E));
            par(rows, [&](int64_t b, int64_t e) {
                std::vector<float> f((size_t) E);
                for (int64_t r = b; r < e; ++r) {
                    const uint16_t* src = (const uint16_t*) bf + (size_t) r * E;
                    for (int64_t i = 0; i < E; ++i) {
                        const uint32_t u = (uint32_t) src[i] << 16;
                        std::memcpy(&f[(size_t) i], &u, 4);
                    }
                    g_q8_quant(f.data(), out.data() + (size_t) r * q8_row(E), E);
                }
            });
        };
        for (int64_t l = 0; l < g_.n_layer; ++l) {
            conv(m_.layers[(size_t) l].idx_q, IH * ID, idxq8_[(size_t) l]);
            conv(m_.layers[(size_t) l].idx_k, ID, idxk8_[(size_t) l]);
        }
    }
    /// 26.10.2026 (Vadim «Делай пока не получишь скорости как у 3.8 флеш»): the routed experts out of the file mapping
    /// into anonymous memory split over two NUMA nodes - the first half of every expert's gate / up rows and of its
    /// down rows on node 0, the second half on node 1 - so a node's threads read their half from their own memory
    /// (par_numa).  Read from the page cache, the experts' pages lay over both nodes and half of every read crossed
    /// the sockets: a token's 7.3 GB of experts streamed at 59 GB/s (123 ms of its 186).  Each layer's file pages
    /// are paged out once copied, so the container holds the experts once.  One node or DACAN_M3_ARENA=0: the mapping.
    void build_arena() {
#if defined(__linux__)
        const char* v = std::getenv("DACAN_M3_ARENA");
        if ((v && v[0] == '0') || g_pool->nodes() < 2) return;
        const Geo& g = g_;
        const int64_t E = g.n_embd, F = g.n_ff_exp, X = g.n_expert, Fh = F / 2, Eh = E / 2;
        const size_t gr = nv_row(E), dr = nv_row(F);
        const size_t gu_half = (size_t) X * (size_t) Fh * gr, d_half = (size_t) X * (size_t) Eh * dr;
        const double t0 = now_s();
        arena_.assign((size_t) g.n_layer, Arena{});
        double bytes[2] = {0.0, 0.0};
        for (int64_t l = 0; l < g.n_layer; ++l) {
            const Layer& L = m_.layers[(size_t) l];
            if (!L.moe) continue;
            Arena& A = arena_[(size_t) l];
            for (int nd = 0; nd < 2; ++nd) {
                A.g[nd] = numa_alloc(gu_half, nd);
                A.u[nd] = numa_alloc(gu_half, nd);
                A.d[nd] = numa_alloc(d_half, nd);
                bytes[nd] += (double) (2 * gu_half + d_half);
            }
            // an item = one expert's half of one of its three tensors, copied by that node's threads first
            par_numa(X * 3, X * 3, [&](int nd, int64_t i) {
                const int64_t e = i / 3, which = i % 3;
                if (which < 2)
                    std::memcpy((which ? A.u[nd] : A.g[nd]) + (size_t) e * (size_t) Fh * gr,
                                (which ? L.up_exps : L.gate_exps) + ((size_t) e * (size_t) F + (size_t) (nd * Fh)) * gr,
                                (size_t) Fh * gr);
                else
                    std::memcpy(A.d[nd] + (size_t) e * (size_t) Eh * dr,
                                L.down_exps + ((size_t) e * (size_t) E + (size_t) (nd * Eh)) * dr, (size_t) Eh * dr);
            });
            std::vector<std::pair<const void*, size_t>> r;
            m_.expert_ranges(l, -1, r);
            for (const auto& x : r) pageout(x.first, x.second);
        }
        arena_on_ = true;
        // where the pages really lie: 64 sampled pages of every half of every layer
        int ok[2] = {0, 0}, seen[2] = {0, 0};
        for (const Arena& A : arena_)
            for (int nd = 0; nd < 2; ++nd)
                for (const uint8_t* h : {A.g[nd], A.u[nd], A.d[nd]}) {
                    if (!h) continue;
                    const int c = pages_on_node(h, h == A.d[nd] ? d_half : gu_half, nd, 64);
                    if (c >= 0) {
                        ok[nd] += c;
                        seen[nd] += 64;
                    }
                }
        std::fprintf(stderr, "dacan (minimax_m3): the routed experts in the NUMA arena: %.1f GB on node 0, %.1f GB on node 1, "
                     "copied in %.1f s; sampled pages on their node: %d of %d, %d of %d\n", bytes[0] / 1e9, bytes[1] / 1e9,
                     now_s() - t0, ok[0], seen[0], ok[1], seen[1]);
#endif
    }

    /// 26.10.2026 (Vadim «экспертов важных в врам поместить»): the busiest routed experts of each layer copied into the
    /// free VRAM of the layer's card; a few tokens' picks of them run there (forward_gpu's hook, the engine's NVFP4 MMVQ)
    /// while the CPU runs the rest.  Which: the most often chosen in DACAN_M3_CACHE_PROFILE (the u64 [layer][expert]
    /// counts DACAN_M3_ROUTES writes); how many: the card's free VRAM less DACAN_M3_CACHE_KEEP_MIB (1024), at most
    /// DACAN_M3_CACHE_GB a card, split evenly over the card's MoE layers.  Off without a profile.
    void build_cache() {
#if defined(DACAN_M3_CUDA)
        const char* prof = std::getenv("DACAN_M3_CACHE_PROFILE");
        if (!prof || gdev_.empty()) return;
        const Geo& g = g_;
        const int64_t E = g.n_embd, F = g.n_ff_exp, X = g.n_expert;
        const size_t gr = nv_row(E), dr = nv_row(F);
        cache_blob_ = (size_t) F * gr * 2 + (size_t) E * dr;
        std::vector<uint64_t> cnt((size_t) (g.n_layer * X), 0);
        FILE* f = std::fopen(prof, "rb");
        const size_t got = f ? std::fread(cnt.data(), sizeof(uint64_t), cnt.size(), f) : 0;
        if (f) std::fclose(f);
        if (got != cnt.size()) {
            std::fprintf(stderr, "dacan (minimax_m3): the expert cache's profile %s: %zu of %zu counts - no cache\n", prof, got,
                         cnt.size());
            return;
        }
        const char* kv = std::getenv("DACAN_M3_CACHE_KEEP_MIB");
        const size_t keep0 = (size_t) (kv ? std::max(0L, std::atol(kv)) : 1024L) << 20;
        const char* cv = std::getenv("DACAN_M3_CACHE_GB");
        const double cap = cv ? std::atof(cv) * 1e9 : 1e15;
        cslot_.assign((size_t) (g.n_layer * X), -1);
        const double t0 = now_s();
        int64_t total = 0, per_min = -1;
        double hit = 0.0, all = 0.0;
        for (int64_t l = 0; l < g.n_layer; ++l)
            if (m_.layers[(size_t) l].moe)
                for (int64_t e = 0; e < X; ++e) all += (double) cnt[(size_t) (l * X + e)];
        for (GDev& D : gdev_) {
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            const int TS = kWholeLayerTokens;
            D.cg = dalloc<float>((size_t) F);
            D.cu = dalloc<float>((size_t) F);
            D.ch = dalloc<float>((size_t) F);
            D.cd = dalloc<float>((size_t) E);
            D.o3 = dalloc<float>((size_t) TS * E);
            D.cxq = dalloc<uint8_t>((size_t) TS * (E / 32) * 36);
            D.chq = dalloc<uint8_t>((size_t) (F / 32) * 36);
            size_t free_b = 0, tot_b = 0;
            gpu_check(cudaMemGetInfo(&free_b, &tot_b), "cudaMemGetInfo");
            std::vector<int64_t> layers;
            for (int64_t l = 0; l < g.n_layer; ++l)
                if (m_.layers[(size_t) l].moe && gl_[(size_t) l].dev == D.id) layers.push_back(l);
            if (layers.empty()) continue;
            auto per_for = [&](size_t keep) {
                const size_t budget = (size_t) std::min<double>(free_b > keep ? (double) (free_b - keep) : 0.0, cap);
                return std::min<int64_t>(X, (int64_t) (budget / cache_blob_) / (int64_t) layers.size());
            };
            // the layer-major path's buffers (lm_init): lent by the pool's tail - the card's least-used cached experts - while
            // a prompt is read (lm_borrow / lm_restore) when the pool is big enough for that, else kept free beside it.
            // 26.10.2026: kept beside it they cost 57 cached experts and the decode 15.6 -> 14.1 t/s.
            const size_t lm_b = lm_on_ ? lm_card_bytes(D.id) : 0;
            const int64_t band = lm_on_ ? (int64_t) ((lm_b + cache_blob_ - 1) / cache_blob_) : 0;
            int64_t per = per_for(keep0);
            const bool lend = band > 0 && per * (int64_t) layers.size() >= band + (int64_t) layers.size();
            if (lm_on_ && !lend) per = per_for(keep0 + lm_b);
            per_min = per_min < 0 ? per : std::min(per_min, per);
            if (per <= 0) continue;
            D.cpool = dalloc<uint8_t>((size_t) per * layers.size() * cache_blob_);
            // the card's experts: each layer's `per` busiest; with a lent tail ordered by their counts over the card, so the
            // least used fill the pool's last slots
            struct Pick {
                int64_t l;
                int e;
                uint64_t c;
            };
            std::vector<Pick> pk;
            for (int64_t l : layers) {
                std::vector<int> ord((size_t) X);
                std::iota(ord.begin(), ord.end(), 0);
                std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[(size_t) (l * X + a)] > cnt[(size_t) (l * X + b)]; });
                for (int64_t i = 0; i < per; ++i) pk.push_back({l, ord[(size_t) i], cnt[(size_t) (l * X + ord[(size_t) i])]});
            }
            if (lend) std::stable_sort(pk.begin(), pk.end(), [](const Pick& a, const Pick& b) { return a.c > b.c; });
            int64_t sl = 0;
            for (const Pick& p : pk) {
                blob_up(D.cpool + (size_t) sl * cache_blob_, p.l, p.e, nullptr);
                cslot_[(size_t) (p.l * X + p.e)] = (int32_t) sl;
                hit += (double) p.c;
                ++sl;
            }
            gpu_check(cudaDeviceSynchronize(), "cache");
            D.n_cslots = sl;
            if (lend) {
                D.band0 = sl - band;
                D.band_n = band;
                D.band_keys.clear();
                for (int64_t i = D.band0; i < sl; ++i) D.band_keys.push_back(pk[(size_t) i].l * X + pk[(size_t) i].e);
            }
            total += sl;
        }
        cache_on_ = total > 0;
        std::fprintf(stderr, "dacan (minimax_m3): the routed experts cached on the cards: %lld (%.1f GB, %lld a layer at least) "
                     "in %.1f s; they took %.1f%% of the profile's picks\n", (long long) total, total * (double) cache_blob_ / 1e9,
                     (long long) std::max<int64_t>(per_min, 0), now_s() - t0, all > 0 ? 100.0 * hit / all : 0.0);
#endif
    }

#if defined(DACAN_M3_CUDA)
    /// Expert `e` of layer `l` as one blob [gate F rows | up F rows | down E rows] in NVFP4 at `dst` on the card, copied on
    /// `s` (asynchronous from the pinned arena): from the arena's two halves of every tensor, or from the file mapping.
    void blob_up(uint8_t* dst, int64_t l, int e, cudaStream_t s) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, F = g.n_ff_exp, Fh = F / 2, Eh = E / 2;
        const size_t gr = nv_row(E), dr = nv_row(F);
        auto cp = [&](uint8_t* d, const uint8_t* src, size_t n) {
            gpu_check(cudaMemcpyAsync(d, src, n, cudaMemcpyHostToDevice, s), "expert up");
        };
        if (arena_on_) {
            const Arena& A = arena_[(size_t) l];
            for (int nd = 0; nd < 2; ++nd) {
                cp(dst + (size_t) nd * Fh * gr, A.g[nd] + (size_t) e * Fh * gr, (size_t) Fh * gr);
                cp(dst + (size_t) F * gr + (size_t) nd * Fh * gr, A.u[nd] + (size_t) e * Fh * gr, (size_t) Fh * gr);
                cp(dst + (size_t) 2 * F * gr + (size_t) nd * Eh * dr, A.d[nd] + (size_t) e * Eh * dr, (size_t) Eh * dr);
            }
        } else {
            const Layer& L = m_.layers[(size_t) l];
            cp(dst, L.gate_exps + (size_t) e * F * gr, (size_t) F * gr);
            cp(dst + (size_t) F * gr, L.up_exps + (size_t) e * F * gr, (size_t) F * gr);
            cp(dst + (size_t) 2 * F * gr, L.down_exps + (size_t) e * E * dr, (size_t) E * dr);
        }
    }

    /// A layer-major run takes the cards' lent pool tails (build_cache): their experts leave the cache (cslot_ -1: the run
    /// streams them), the routers go up into the tails.  Until lm_restore.
    void lm_borrow() {
        if (lm_borrowed_) return;
        const Geo& g = g_;
        const int64_t E = g.n_embd, X = g.n_expert;
        bool any = false;
        for (GDev& D : gdev_) {
            if (D.band_n <= 0) continue;
            for (int64_t key : D.band_keys) cslot_[(size_t) key] = -1;
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            for (int64_t l = 0; l < g.n_layer; ++l) {
                const Layer& L = m_.layers[(size_t) l];
                const GLayer& W = gl_[(size_t) l];
                if (!L.moe || W.dev != D.id) continue;
                gpu_check(cudaMemcpyAsync(W.rw, L.router, (size_t) (X * E) * 4, cudaMemcpyHostToDevice, D.s), "router up");
                gpu_check(cudaMemcpyAsync(W.rb, L.bias, (size_t) X * 4, cudaMemcpyHostToDevice, D.s), "router up");
            }
            any = true;
        }
        lm_borrowed_ = any;
    }

    /// The lent pool tails back to the cache before a forward that is not a layer-major run (the decode after a prompt):
    /// their experts copied up again from the pinned arena (~0.9 GB a card, the two cards at once), cslot_ restored.
    void lm_restore() {
        if (!lm_borrowed_) return;
        const int64_t X = g_.n_expert;
        const double t0 = now_s();
        int64_t n = 0;
        for (GDev& D : gdev_) {
            if (D.band_n <= 0) continue;
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            gpu_check(cudaStreamSynchronize(D.s), "sync");
            for (int64_t i = 0; i < D.band_n; ++i) {
                const int64_t key = D.band_keys[(size_t) i];
                blob_up(D.cpool + (size_t) (D.band0 + i) * cache_blob_, key / X, (int) (key % X), D.cs);
            }
        }
        for (GDev& D : gdev_) {
            if (D.band_n <= 0) continue;
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            gpu_check(cudaStreamSynchronize(D.cs), "sync");
            for (int64_t i = 0; i < D.band_n; ++i) cslot_[(size_t) D.band_keys[(size_t) i]] = (int32_t) (D.band0 + i);
            n += D.band_n;
        }
        lm_borrowed_ = false;
        std::fprintf(stderr, "dacan (minimax_m3): the expert cache's lent tail back: %lld experts in %.2f s\n", (long long) n,
                     now_s() - t0);
    }

    /// The layer-major prompt path's VRAM on card `dev`: its buffers for a run of lm_tokens_ and its MoE layers' routers
    /// (what build_cache leaves free for lm_init).
    size_t lm_card_bytes(int dev) const {
        const Geo& g = g_;
        const size_t E = (size_t) g.n_embd, F = (size_t) g.n_ff_exp, X = (size_t) g.n_expert, K = (size_t) g.n_used;
        const size_t LM = (size_t) lm_tokens_, RB = kLmRows, blob = F * nv_row((int64_t) E) * 2 + E * nv_row((int64_t) F);
        size_t b = LM * E * 4 + LM * E * 2 + (size_t) chunk_ * X * 4 + 4 * LM * K * 4 + (size_t) kLmRing * blob + 3 * F * E * 2 +
                   RB * (E * 2 + 2 * F * 4 + F * 2 + E * 4) + ((size_t) 64 << 20);
        for (int64_t l = 0; l < g.n_layer; ++l)
            if (m_.layers[(size_t) l].moe && gl_[(size_t) l].dev == dev) b += X * E * 4 + 4 * X * 4;
        return b;
    }
#endif

    /// The layer-major prompt path (DACAN_M3_LM=1): the arena pinned for the cards' copy engines (13 GB/s a card from
    /// either node, 26 GB/s for both at once - measured 26.10 on .105, pageable 8.4-11.5), every MoE layer's router and
    /// expert scales on its card, each card's buffers.  After build_cache, whose budget left lm_card_bytes free.
    void lm_init() {
#if defined(DACAN_M3_CUDA)
        if (!lm_on_ || gdev_.empty()) return;
        const Geo& g = g_;
        const int64_t E = g.n_embd, F = g.n_ff_exp, X = g.n_expert, K = g.n_used, Fh = F / 2, Eh = E / 2;
        const size_t gr = nv_row(E), dr = nv_row(F), blob = (size_t) F * gr * 2 + (size_t) E * dr;
        if (X > 128 || K > 8 || E % 64 || F % 64) {
            std::fprintf(stderr, "dacan (minimax_m3): the layer-major prompt path takes up to 128 experts, top 8 - off\n");
            return;
        }
        for (const GDev& D : gdev_)
            if (!D.gemm) {
                std::fprintf(stderr, "dacan (minimax_m3): the layer-major prompt path needs the batched product (--chunk 64+) - off\n");
                return;
            }
        const double t0 = now_s();
        double pinned = 0.0;
        if (arena_on_) {
            const size_t gu_half = (size_t) X * (size_t) Fh * gr, d_half = (size_t) X * (size_t) Eh * dr;
            arena_pinned_ = true;
            for (Arena& A : arena_)
                for (int nd = 0; nd < 2; ++nd)
                    for (int w = 0; w < 3; ++w) {
                        uint8_t* p = w == 0 ? A.g[nd] : w == 1 ? A.u[nd] : A.d[nd];
                        if (!p) continue;
                        const size_t n = w == 2 ? d_half : gu_half;
                        if (cudaHostRegister(p, n, cudaHostRegisterPortable) == cudaSuccess) {
                            pinned += (double) n;
                        } else {
                            cudaGetLastError();
                            arena_pinned_ = false;
                        }
                    }
        }
        const double t_pin = now_s() - t0;
        // the experts' global scales of every MoE layer on both cards (either card may run a layer's expert: lm_ep)
        std::vector<float> sc((size_t) (g.n_layer * 3 * X), 1.0f);
        for (int64_t l = 0; l < g.n_layer; ++l) {
            const Layer& L = m_.layers[(size_t) l];
            if (!L.moe) continue;
            for (int64_t e = 0; e < X; ++e) {
                sc[(size_t) ((l * 3 + 0) * X + e)] = L.s_gate[e];
                sc[(size_t) ((l * 3 + 1) * X + e)] = L.s_up[e];
                sc[(size_t) ((l * 3 + 2) * X + e)] = L.s_down[e];
            }
        }
        size_t up = 0;
        for (int64_t l = 0; l < g.n_layer; ++l) {
            GLayer& W = gl_[(size_t) l];
            gpu_check(cudaSetDevice(W.dev), "cudaSetDevice");
            for (cudaEvent_t& e : W.lev) gpu_check(cudaEventCreate(&e), "cudaEventCreate");
        }
        // each card's buffers and its layers' routers: carved out of the pool's lent tail (lm_borrow fills the routers
        // then), or out of their own allocation (the routers up now)
        const size_t LM = (size_t) lm_tokens_, RB = kLmRows;
        int lent = 0;
        for (GDev& D : gdev_) {
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            const size_t need = lm_card_bytes(D.id);
            uint8_t* base = nullptr;
            if (D.band_n > 0 && (size_t) D.band_n * cache_blob_ >= need) {
                base = D.cpool + (size_t) D.band0 * cache_blob_;
                ++lent;
            } else {
                D.band_n = 0;
                D.band_keys.clear();
                base = dalloc<uint8_t>(need);
            }
            size_t at = 0;
            auto take = [&](size_t bytes) {
                uint8_t* p = base + at;
                at += (bytes + 255) & ~(size_t) 255;
                if (at > need) die("the layer-major path's buffers outgrew their %zu bytes", need);
                return p;
            };
            D.lx = (float*) take(LM * (size_t) E * 4);
            D.lxn = (uint16_t*) take(LM * (size_t) E * 2);
            D.llg = (float*) take((size_t) chunk_ * (size_t) X * 4);
            D.lsel = (int*) take(LM * (size_t) K * 4);
            D.lwt = (float*) take(LM * (size_t) K * 4);
            D.lrows = (int*) take(LM * (size_t) K * 4);
            D.lrw = (float*) take(LM * (size_t) K * 4);
            D.ring = take((size_t) kLmRing * blob);
            D.w16 = (uint16_t*) take((size_t) (3 * F * E) * 2);
            D.bx = (uint16_t*) take(RB * (size_t) E * 2);
            D.bgu = (float*) take(RB * (size_t) (2 * F) * 4);
            D.bh = (uint16_t*) take(RB * (size_t) F * 2);
            D.bd = (float*) take(RB * (size_t) E * 4);
            for (int64_t l = 0; l < g.n_layer; ++l) {
                const Layer& L = m_.layers[(size_t) l];
                GLayer& W = gl_[(size_t) l];
                if (!L.moe || W.dev != D.id) continue;
                W.rw = (float*) take((size_t) (X * E) * 4);
                W.rb = (float*) take((size_t) X * 4);
                if (D.band_n == 0) {
                    gpu_check(cudaMemcpy(W.rw, L.router, (size_t) (X * E) * 4, cudaMemcpyHostToDevice), "router up");
                    gpu_check(cudaMemcpy(W.rb, L.bias, (size_t) X * 4, cudaMemcpyHostToDevice), "router up");
                    up += (size_t) (X * E + X) * 4;
                }
            }
            D.lsc = dalloc<float>(sc.size());
            gpu_check(cudaMemcpy(D.lsc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "scales up");
            gpu_check(cudaStreamCreateWithFlags(&D.cs, cudaStreamNonBlocking), "cudaStreamCreate");
            for (int i = 0; i < kLmRing; ++i) {
                gpu_check(cudaEventCreateWithFlags(&D.rready[i], cudaEventDisableTiming), "cudaEventCreate");
                gpu_check(cudaEventCreateWithFlags(&D.rfree[i], cudaEventDisableTiming), "cudaEventCreate");
            }
            gpu_check(cudaEventCreateWithFlags(&D.ev_ep, cudaEventDisableTiming), "cudaEventCreate");
        }
        // NVLink (Vadim «не забывай про нвлинк»): both cards on every layer's experts - x of the layer to the other card and
        // its partial sum back as peer accesses over the bridge (DACAN_M3_LM_EP=0: the layer's card alone)
        lm_peer_ = false;
        const char* ep = std::getenv("DACAN_M3_LM_EP");
        if (gdev_.size() == 2 && !(ep && ep[0] == '0')) {
            int a = 0, b = 0;
            cudaDeviceCanAccessPeer(&a, gdev_[0].id, gdev_[1].id);
            cudaDeviceCanAccessPeer(&b, gdev_[1].id, gdev_[0].id);
            if (a && b) {
                bool ok = true;
                for (int i = 0; i < 2; ++i) {
                    gpu_check(cudaSetDevice(gdev_[(size_t) i].id), "cudaSetDevice");
                    const cudaError_t e = cudaDeviceEnablePeerAccess(gdev_[(size_t) (1 - i)].id, 0);
                    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) ok = false;
                    cudaGetLastError();
                }
                lm_peer_ = ok;
            }
        }
        lm_sel_h_.resize(LM * (size_t) K);
        lm_wt_h_.resize(LM * (size_t) K);
        lm_rows_h_.resize(LM * (size_t) K);
        lm_rw_h_.resize(LM * (size_t) K);
        lm_ready_ = true;
        std::fprintf(stderr, "dacan (minimax_m3): the layer-major prompt path: runs of %d to %d tokens, the routed experts on %s, "
                     "streamed from %s (%.1f GB pinned in %.1f s); its buffers %s\n", lm_min_t_, lm_tokens_,
                     lm_peer_ ? "both cards (NVLink peer access)" : "the layer's card",
                     arena_pinned_ ? "the pinned arena" : arena_on_ ? "the arena (not all of it pinned)" : "the file mapping",
                     pinned / 1e9, t_pin, lent == (int) gdev_.size() ? "lent by the expert caches' tails while a prompt is read"
                                                                  : "beside the expert caches");
        (void) up;
#endif
    }

    /// --serve: a long forward (a cold model paging in, a long chunk) prints `INFO busy layer=<l>` at most every
    /// 10 s, so serve/server.py's silence watchdog (any line resets it) sees the engine alive - not "said nothing
    /// for 300 s" (25.10: the first cold prompt ended that way).
    bool heartbeat = false;

    /// --serve: the prompt being read (its tokens), 0 while it writes - the heartbeat carries where the read is, so the
    /// web page can show it (26.10.2026, Vadim: «вообще не понятно работает ли»: a chunk of a cold model takes minutes)
    int64_t req_total = 0;

    void beat(int64_t l) {
        if (!heartbeat) return;
        const double t = now_s();
        if (t - last_beat_ < 10.0) return;
        last_beat_ = t;
        std::printf("INFO busy layer=%lld layers=%lld pos=%lld chunk=%d total=%lld\n", (long long) l, (long long) g_.n_layer,
                    (long long) n_past_, cur_T_, (long long) req_total);
        std::fflush(stdout);
    }

#if defined(DACAN_M3_CUDA)
    /// The GPU path: every weight but the routed experts on the cards (layers split by bytes, the head on the last
    /// card), the K/V cache there too; the routed experts stay on the CPU and run while the card does the shared
    /// expert.  The engine's own kernels (native_q8_0_mmvq, rms_norm_weighted, native_qsa_rms_norm_rope,
    /// add_inplace) and the path's two (minimax_m3_gpu.cu).  false: no CUDA device (the CPU path runs).
    bool init_gpu() {
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
            cudaGetLastError();
            return false;
        }
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, QD = g.n_head * HD, KD = g.n_head_kv * HD;
        const int64_t FMAX = std::max(g.n_ff, g.n_ff_shexp);
        auto q8b = [](int64_t n_in, int64_t n_out) { return (size_t) n_out * q8_row(n_in); };
        const int TM = chunk_;
        // the weights of each layer on the card, and what every card holds besides its layers: the chunk's buffers;
        // the last card also the head and its logits
        // MSA (prepare_msa ran): the index keys cached in the K cache's family - F32 / F16 as K, int8 for int8 and 4-bit
        const int64_t IH = msa_ ? g.idx_heads : 0, ID = msa_ ? g.idx_dim : 0;
        if (msa_ && (ID != 128 || g.idx_block != 128 || IH > 4))
            die("the GPU MSA takes index heads of 128, blocks of 128, up to 4 index heads (%lld x %lld, block %lld)",
                (long long) IH, (long long) ID, (long long) g.idx_block);
        kv_i = kv_k == dacan::m3::KvFmt::Q4 ? dacan::m3::KvFmt::I8 : kv_k;
        std::vector<size_t> wl((size_t) g.n_layer);
        for (int64_t l = 0; l < g.n_layer; ++l) {
            const Layer& L = m_.layers[(size_t) l];
            wl[(size_t) l] = q8b(E, QD) * 2 + q8b(E, KD) * 2 + q8b(E, L.ff) * 2 + q8b(L.ff, E) + (size_t) (2 * E + 2 * HD) * 4 +
                             (msa_ ? q8b(E, IH * ID) + q8b(E, ID) + (size_t) 2 * ID * 4 : 0);
        }
        const size_t head = q8b(E, g.n_vocab) + (size_t) (g.n_vocab + E) * 4;
        // the batched product of a chunk (proj, chunks of kWholeLayerTokens and more): its FP16 weight scratch, cuBLAS's
        // workspace (Gemm::init: 32 MiB) and the chunk's FP16 activations
        const int64_t XMAX = std::max(QD, std::max(E, FMAX));
        const bool batched = TM >= kWholeLayerTokens;
        const size_t gemm_bytes = batched ? (size_t) kGemmScratch * 2 + ((size_t) 32 << 20) + (size_t) TM * XMAX * 2 : 0;
        const size_t bufs_base = (size_t) TM * (size_t) (4 * E + 2 * QD + 2 * KD + 2 * FMAX + g.n_head + g.n_head_kv) * 4 +
                                 dacan::kernels::native_q8_1_bytes((int) std::max(QD, std::max(E, FMAX)), 8) +
                                 2 * (size_t) TM * E * 4 + gemm_bytes +
                                 (msa_ ? (size_t) TM * (size_t) (IH * ID + ID + IH * g.idx_topk + IH + 1) * 4 : 0);
        // the block scores of a chunk: TM x IH x the blocks of the context
        const auto bufs = [&](int64_t ctx) {
            return bufs_base + (msa_ ? (size_t) TM * (size_t) IH * (size_t) ((ctx + g.idx_block - 1) / g.idx_block) * 4 : 0);
        };
        // the K/V cache of one position in one layer, in its format (--kv): the rows' values and scales; with MSA the
        // index key as well
        const auto row = [](dacan::m3::KvFmt f) { return dacan::m3::kv_row_bytes(f) + dacan::m3::kv_row_scales(f) * 4; };
        const size_t kv_tok = (size_t) g.n_head_kv * (row(kv_k) + row(kv_v)) + (msa_ ? row(kv_i) : 0);
        // the split for a context: the layers in order by bytes (weights and K/V), the head on the last card; each
        // card's need
        auto plan = [&](int64_t ctx, std::vector<int>& dev_of, std::vector<size_t>& need) {
            std::vector<size_t> lb(wl);
            size_t total = head;
            for (size_t& b : lb) {
                b += (size_t) ctx * kv_tok;
                total += b;
            }
            dev_of.assign((size_t) g.n_layer, 0);
            need.assign((size_t) n_dev, bufs(ctx));
            need[(size_t) n_dev - 1] += head;
            size_t acc = 0;
            for (int64_t l = 0; l < g.n_layer; ++l) {
                const int d = (int) std::min<size_t>((size_t) n_dev - 1, acc * (size_t) n_dev / total);
                dev_of[(size_t) l] = d;
                need[(size_t) d] += lb[(size_t) l];
                acc += lb[(size_t) l];
            }
        };
        // DACAN 26.10.2026: the context the cards hold.  A run config's context whose K/V cache does not fit the cards
        // in the --kv format (the web chat's Context list goes to 512K: ~120 GB in F32, ~33 GB in int8) is cut to the
        // largest multiple of 1024 that does, said on stderr and in READY / INFO context.  Before, 524288 failed in
        // cudaMalloc (the cache was F32 only) and the service restarted the engine in a loop.
        std::vector<size_t> avail((size_t) n_dev, 0);
        for (int d = 0; d < n_dev; ++d) {
            size_t free_b = 0, total_b = 0;
            if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
                avail[(size_t) d] = free_b > vram_reserve ? free_b - vram_reserve : 0;
        }
        auto fits = [&](int64_t ctx) {
            std::vector<int> dev_of;
            std::vector<size_t> need;
            plan(ctx, dev_of, need);
            for (int d = 0; d < n_dev; ++d)
                if (need[(size_t) d] > avail[(size_t) d]) return false;
            return true;
        };
        if (!fits(ctx_)) {
            const int64_t asked = ctx_;
            int64_t lo = 0, hi = asked / 1024;           // the largest k with k * 1024 fitting
            while (lo < hi) {
                const int64_t mid = (lo + hi + 1) / 2;
                if (fits(mid * 1024)) lo = mid;
                else hi = mid - 1;
            }
            if (lo == 0) die("the weights do not fit the cards' VRAM even with a 1024-token context");
            ctx_ = lo * 1024;
            std::fprintf(stderr, "dacan (minimax_m3): a context of %lld tokens does not fit the cards' VRAM (the K/V cache "
                         "is %s, %.0f KB a token): %lld\n", (long long) asked, kv_name_of(kv_k, kv_v),
                         (double) kv_tok * (double) g.n_layer / 1024.0, (long long) ctx_);
        }
        std::fprintf(stderr, "dacan (minimax_m3): K/V cache %s, %.1f GB for %lld tokens\n", kv_name_of(kv_k, kv_v),
                     (double) kv_tok * (double) g.n_layer * (double) ctx_ / 1e9, (long long) ctx_);
        std::vector<int> dev_of;
        std::vector<size_t> need;
        plan(ctx_, dev_of, need);
        gdev_.resize((size_t) n_dev);
        gl_.resize((size_t) g.n_layer);
        for (int64_t l = 0; l < g.n_layer; ++l) gl_[(size_t) l].dev = dev_of[(size_t) l];
        for (int d = 0; d < n_dev; ++d) {
            GDev& D = gdev_[(size_t) d];
            D.id = d;
            gpu_check(cudaSetDevice(d), "cudaSetDevice");
            gpu_check(cudaStreamCreateWithFlags(&D.s, cudaStreamNonBlocking), "cudaStreamCreate");
            gpu_check(cudaEventCreateWithFlags(&D.ev, cudaEventDisableTiming), "cudaEventCreate");
            gpu_check(cudaEventCreate(&D.ta), "cudaEventCreate");
            gpu_check(cudaEventCreate(&D.tb), "cudaEventCreate");
            gpu_check(cudaEventCreate(&D.t1), "cudaEventCreate");
            gpu_check(cudaEventCreate(&D.t2), "cudaEventCreate");
            gpu_check(cudaEventCreate(&D.t3), "cudaEventCreate");
            D.x = dalloc<float>((size_t) TM * E);
            D.xn = dalloc<float>((size_t) TM * E);
            D.o = dalloc<float>((size_t) TM * E);
            D.o2 = dalloc<float>((size_t) TM * E);
            D.q = dalloc<float>((size_t) TM * QD);
            D.k = dalloc<float>((size_t) TM * KD);
            D.v = dalloc<float>((size_t) TM * KD);
            D.att = dalloc<float>((size_t) TM * QD);
            D.gt = dalloc<float>((size_t) TM * FMAX);
            D.ut = dalloc<float>((size_t) TM * FMAX);
            // Q8_1 scratch for one group of 8 columns: the engine's quantizer and MMVQ take 1..8 columns a call
            D.q81 = dalloc<uint8_t>(dacan::kernels::native_q8_1_bytes((int) std::max(QD, std::max(E, FMAX)), 8));
            D.posq = dalloc<int>((size_t) TM * g.n_head);
            D.posk = dalloc<int>((size_t) TM * g.n_head_kv);
            if (msa_) {
                max_blocks_ = (ctx_ + g.idx_block - 1) / g.idx_block;
                D.iqo = dalloc<float>((size_t) TM * IH * ID);
                D.iko = dalloc<float>((size_t) TM * ID);
                D.bsc = dalloc<float>((size_t) TM * IH * max_blocks_);
                D.bsel = dalloc<int>((size_t) TM * IH * g.idx_topk);
                D.posi = dalloc<int>((size_t) TM * IH);
                D.pos1 = dalloc<int>((size_t) TM);
            }
            gpu_check(cudaHostAlloc((void**) &D.h_xn, (size_t) TM * E * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc");
            gpu_check(cudaHostAlloc((void**) &D.h_o, (size_t) TM * E * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc");
            if (batched) {
                D.gemm = new dacan::prefill::Gemm();
                std::string err;
                if (!D.gemm->init(D.s, kGemmScratch, err)) die("card %d: %s", d, err.c_str());
                D.xh = dalloc<uint16_t>((size_t) TM * XMAX);
            }
            D.part = dalloc<float>(dacan::m3::split_scratch_floats(dacan::m3::split_max_t(), (int) g.n_head_kv));
        }
        const double t0 = now_s();
        size_t up = 0;
        for (int64_t l = 0; l < g.n_layer; ++l) {
            const Layer& L = m_.layers[(size_t) l];
            GLayer& W = gl_[(size_t) l];
            gpu_check(cudaSetDevice(W.dev), "cudaSetDevice");
            W.wq = upload(L.wq, q8b(E, QD), up);
            W.wk = upload(L.wk, q8b(E, KD), up);
            W.wv = upload(L.wv, q8b(E, KD), up);
            W.wo = upload(L.wo, q8b(QD, E), up);
            W.gate = upload(L.gate, q8b(E, L.ff), up);
            W.up = upload(L.up, q8b(E, L.ff), up);
            W.down = upload(L.down, q8b(L.ff, E), up);
            W.attn_norm = (float*) upload(L.attn_norm, (size_t) E * 4, up);
            W.ffn_norm = (float*) upload(L.ffn_norm, (size_t) E * 4, up);
            W.q_norm = (float*) upload(L.q_norm, (size_t) HD * 4, up);
            W.k_norm = (float*) upload(L.k_norm, (size_t) HD * 4, up);
            const size_t rows = (size_t) ctx_ * (size_t) g.n_head_kv;   // the K/V cache in its format (--kv)
            W.kd = dalloc<uint8_t>(rows * dacan::m3::kv_row_bytes(kv_k));
            W.vd = dalloc<uint8_t>(rows * dacan::m3::kv_row_bytes(kv_v));
            if (dacan::m3::kv_row_scales(kv_k)) W.ks = dalloc<float>(rows * dacan::m3::kv_row_scales(kv_k));
            if (dacan::m3::kv_row_scales(kv_v)) W.vs = dalloc<float>(rows * dacan::m3::kv_row_scales(kv_v));
            if (msa_) {                                    // the indexer (Q8_0 from prepare_msa) and its key cache
                W.iq = upload(idxq8_[(size_t) l].data(), idxq8_[(size_t) l].size(), up);
                W.ik = upload(idxk8_[(size_t) l].data(), idxk8_[(size_t) l].size(), up);
                W.iqn = (float*) upload(L.idx_q_norm, (size_t) ID * 4, up);
                W.ikn = (float*) upload(L.idx_k_norm, (size_t) ID * 4, up);
                W.ikd = dalloc<uint8_t>((size_t) ctx_ * dacan::m3::kv_row_bytes(kv_i));
                if (dacan::m3::kv_row_scales(kv_i)) W.iks = dalloc<float>((size_t) ctx_ * dacan::m3::kv_row_scales(kv_i));
            }
        }
        GDev& last = gdev_.back();
        gpu_check(cudaSetDevice(last.id), "cudaSetDevice");
        out_w_ = upload(m_.output, q8b(E, g.n_vocab), up);
        out_norm_ = (float*) upload(m_.output_norm, (size_t) E * 4, up);
        d_logits_ = dalloc<float>((size_t) g.n_vocab);
        scaling_.freq_base = g.rope_base;
        int per[16] = {0};
        for (const GLayer& W : gl_) ++per[std::min(W.dev, 15)];
        std::string split;
        for (int d = 0; d < n_dev; ++d) split += (d ? " / " : "") + std::to_string(per[d]);
        std::fprintf(stderr, "dacan (minimax_m3): GPU path on %d card(s), layers %s, %.1f GB of weights uploaded in %.1f s; "
                     "the routed experts on the CPU\n", n_dev, split.c_str(), up / 1e9, now_s() - t0);
        return true;
    }
#endif

    /// The free VRAM of the fullest card in MiB once the weights are up (INFO vram_free_mib), -1 on the CPU path.
    int64_t vram_free_mib() const {
#if defined(DACAN_M3_CUDA)
        int64_t least = -1;
        for (const GDev& D : gdev_) {
            size_t free_b = 0, total_b = 0;
            if (cudaSetDevice(D.id) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) continue;
            const int64_t mib = (int64_t) (free_b >> 20);
            least = least < 0 ? mib : std::min(least, mib);
        }
        return least;
#else
        return -1;
#endif
    }
    bool on_gpu() const {
#if defined(DACAN_M3_CUDA)
        return !gdev_.empty();
#else
        return false;
#endif
    }

private:
    static constexpr int kWholeLayerTokens = 64;
    /// the layer-major prompt path: the streamed experts' ring (slots on a card) and the rows of a product's block
    static constexpr int kLmRing = 4;
    static constexpr int kLmRows = 2048;
    /// the batched product's FP16 weight scratch (elements), 48 MB: a weight wider than it goes in slices of
    /// scratch / K rows - 4096, 3072 and 2048 rows for the inputs of 6144, 8192 and 12288, multiples of 8 so every
    /// slice stays on the tensor-core kernels and its output aligned
    static constexpr int64_t kGemmScratch = (int64_t) 4096 * 6144;

#if defined(DACAN_M3_CUDA)
    struct GDev {
        int id = 0;
        cudaStream_t s = nullptr;
        cudaEvent_t ev = nullptr;
        cudaEvent_t ta = nullptr, tb = nullptr;          // the profile: the attention part's own time on the card
        cudaEvent_t t1 = nullptr, t2 = nullptr, t3 = nullptr;   // ... and its parts: q/k/v, keys ready, attention
        float *x = nullptr, *xn = nullptr, *o = nullptr, *o2 = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
        float *att = nullptr, *gt = nullptr, *ut = nullptr;
        uint8_t* q81 = nullptr;
        int *posq = nullptr, *posk = nullptr;
        float *h_xn = nullptr, *h_o = nullptr;   // pinned: the normalised x to the CPU's experts, their sum back
        // MSA: the chunk's index q [TM][IH][ID] and k [TM][ID], their positions, the block scores [TM][IH][max
        // blocks] and the selected blocks [TM][IH][K]
        float *iqo = nullptr, *iko = nullptr, *bsc = nullptr;
        int *bsel = nullptr, *posi = nullptr, *pos1 = nullptr;
        // a chunk's projections (proj): the engine's prompt-path product - the Q8_0 blocks dequantized to FP16 in its
        // scratch, cuBLAS on the tensor cores - and the chunk's activations rounded to FP16 for it [TM][the widest input]
        dacan::prefill::Gemm* gemm = nullptr;
        uint16_t* xh = nullptr;
        float* part = nullptr;                           // the split attention's partials (a few tokens: decode)
        // the routed experts cached on this card (build_cache): slots of [gate F rows | up F rows | down E rows] in NVFP4
        // as the GGUF has them, and one cached pick's scratch (a few tokens: decode)
        uint8_t* cpool = nullptr;
        int64_t n_cslots = 0;
        float *cg = nullptr, *cu = nullptr, *ch = nullptr, *cd = nullptr, *o3 = nullptr;
        void *cxq = nullptr, *chq = nullptr;             // q8_1 of the tokens' x (gate / up input) and of h (down input)
        // the layer-major prompt path (lm_init): the run's residual [LM][E] and its normalised x in FP16, a sub-chunk's
        // router logits, the run's picks and weights [LM][K], the picks sorted by expert (token rows, weights), the
        // ring of streamed experts with its copy stream, an expert's weights in FP16 ([2F][E] gate|up, [E][F] down)
        // and a row block's buffers (its x, gate|up products, h, down products)
        float* lx = nullptr;
        uint16_t* lxn = nullptr;
        float* llg = nullptr;
        int* lsel = nullptr;
        float* lwt = nullptr;
        int* lrows = nullptr;
        float* lrw = nullptr;
        cudaStream_t cs = nullptr;
        uint8_t* ring = nullptr;
        cudaEvent_t rready[kLmRing] = {}, rfree[kLmRing] = {};
        uint16_t* w16 = nullptr;
        uint16_t *bx = nullptr, *bh = nullptr;
        float *bgu = nullptr, *bd = nullptr;
        float* lsc = nullptr;                            // every MoE layer's experts' global scales [layer][3][X] (gate, up, down)
        cudaEvent_t ev_ep = nullptr;                     // this card's share of a layer's experts done (the other card waits)
        // the pool's lent tail (build_cache, lm_borrow / lm_restore): slots band0 .. band0 + band_n - 1 hold the card's
        // least-used cached experts (band_keys: layer * X + expert) and carry the layer-major path's buffers while a
        // prompt is read
        int64_t band0 = 0, band_n = 0;
        std::vector<int64_t> band_keys;
    };
    struct GLayer {
        int dev = 0;
        void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *gate = nullptr, *up = nullptr, *down = nullptr;
        float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        void *kd = nullptr, *vd = nullptr;      // the K / V cache: [ctx][n_kv] rows of head_dim in kv_k / kv_v
        float *ks = nullptr, *vs = nullptr;     // their scales (int8: one a row, 4-bit: one per 32 values)
        void *iq = nullptr, *ik = nullptr;      // MSA: the indexer's Q8_0 weights
        float *iqn = nullptr, *ikn = nullptr;   // its norms
        void* ikd = nullptr;                    // the index keys [ctx] rows of idx_dim in kv_i
        float* iks = nullptr;
        // the layer-major prompt path: the router's weights [X][E] and bias [X] on the layer's card; the run's events
        // (the layer's start, its sub-chunks done, its experts done)
        float *rw = nullptr, *rb = nullptr;
        cudaEvent_t lev[3] = {nullptr, nullptr, nullptr};
    };
    static void gpu_check(cudaError_t e, const char* what) {
        if (e != cudaSuccess) die("%s: %s", what, cudaGetErrorString(e));
    }
    template <class T> static T* dalloc(size_t n) {
        void* p = nullptr;
        gpu_check(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), "cudaMalloc");
        return (T*) p;
    }
    static void* upload(const void* host, size_t bytes, size_t& total) {
        void* p = nullptr;
        gpu_check(cudaMalloc(&p, bytes), "cudaMalloc");
        gpu_check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "cudaMemcpy (weights)");
        total += bytes;
        return p;
    }
    /// y = W x on the card for T columns, 8 at a time (the engine's quantizer and MMVQ take 1..8 columns a call):
    /// each group quantized to Q8_1 into the scratch, then multiplied - in stream order, so one scratch serves all.
    static void mmvq(const void* W, const float* x, float* y, int64_t n_in, int64_t n_out, int T, uint8_t* q81, cudaStream_t s) {
        for (int c = 0; c < T; c += 8) {
            const int nc = std::min(8, T - c);
            dacan::kernels::native_quantize_q8_1(x + (size_t) c * n_in, q81, (int) n_in, nc, s);
            dacan::kernels::native_q8_0_mmvq(W, q81, y + (size_t) c * n_out, (int) n_in, (int) n_out, nc, s);
        }
    }
    /// y = W x on the card for T columns: a chunk of kWholeLayerTokens and more through the engine's prompt-path product
    /// (x rounded to FP16, W's Q8_0 blocks dequantized to FP16 in the card's scratch, cuBLAS on the tensor cores, in the
    /// stream's order); fewer (decode) through MMVQ.  26.10.2026: MMVQ in groups of 8 read every weight 64 times for a
    /// chunk of 512 - the cards stood at 15-24 % while a prompt was read.
    static void proj(GDev& D, const void* W, const float* x, float* y, int64_t n_in, int64_t n_out, int T, cudaStream_t s) {
        // DACAN_M3_GEMM_MIN_T: from how many columns the batched product runs (a check of it on a short prompt)
        static const int min_t = [] {
            const char* v = std::getenv("DACAN_M3_GEMM_MIN_T");
            return v && std::atoi(v) > 0 ? std::atoi(v) : kWholeLayerTokens;
        }();
        if (!D.gemm || T < min_t) {
            mmvq(W, x, y, n_in, n_out, T, D.q81, s);
            return;
        }
        dacan::kernels::f32_to_f16_bulk(x, D.xh, (int64_t) T * n_in, s);
        D.gemm->native(D.xh, kTypeQ8_0, W, y, T, n_out, n_in);
    }

    void forward_gpu(const int32_t* ids, int T, std::vector<float>* logits, std::vector<float>* dump) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv;
        const int64_t QD = NH * HD, KD = NKV * HD;
        if (n_past_ + T > ctx_) die("context full: %lld + %d > %lld", (long long) n_past_, T, (long long) ctx_);
        lm_restore();                                    // after a prompt's layer-major runs: the cache whole again
        cur_T_ = T;
        const double t_fwd = now_s();
        prof_ = Prof{};
        x_.assign((size_t) T * E, 0.0f);
        for (int t = 0; t < T; ++t) {
            const int32_t id = ids[t];
            if (id < 0 || id >= g.n_vocab) die("token id %d outside the vocabulary", id);
            g_q8_deq(m_.token_embd + (size_t) id * q8_row(E), x_.data() + (size_t) t * E, E);
        }
        const int64_t IH = g.idx_heads, ID = g.idx_dim, BS = g.idx_block, K = g.idx_topk;
        std::vector<int> posq((size_t) (T * NH)), posk((size_t) (T * NKV)), posi((size_t) (T * IH)), pos1((size_t) T);
        for (int64_t r = 0; r < T * NH; ++r) posq[(size_t) r] = (int) (n_past_ + r / NH);
        for (int64_t r = 0; r < T * NKV; ++r) posk[(size_t) r] = (int) (n_past_ + r / NKV);
        for (int64_t r = 0; r < T * IH; ++r) posi[(size_t) r] = (int) (n_past_ + r / IH);
        for (int64_t r = 0; r < T; ++r) pos1[(size_t) r] = (int) (n_past_ + r);
        for (GDev& D : gdev_) {
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            gpu_check(cudaMemcpyAsync(D.posq, posq.data(), posq.size() * sizeof(int), cudaMemcpyHostToDevice, D.s), "pos");
            gpu_check(cudaMemcpyAsync(D.posk, posk.data(), posk.size() * sizeof(int), cudaMemcpyHostToDevice, D.s), "pos");
            if (msa_) {
                gpu_check(cudaMemcpyAsync(D.posi, posi.data(), posi.size() * sizeof(int), cudaMemcpyHostToDevice, D.s), "pos");
                gpu_check(cudaMemcpyAsync(D.pos1, pos1.data(), pos1.size() * sizeof(int), cudaMemcpyHostToDevice, D.s), "pos");
            }
        }
        int cur = gl_[0].dev;
        gpu_check(cudaSetDevice(gdev_[(size_t) cur].id), "cudaSetDevice");
        gpu_check(cudaMemcpyAsync(gdev_[(size_t) cur].x, x_.data(), (size_t) T * E * 4, cudaMemcpyHostToDevice, gdev_[(size_t) cur].s), "x");
        const bool fused = dacan::kernels::native_norm_rope_usable((int) HD, (int) g.n_rot);
        const float scale = 1.0f / std::sqrt((float) HD);
        // MSA: a query that sees more than K blocks attends to the selected ones; up to K blocks it is dense exactly
        const bool sparse = msa_ && n_past_ + T > BS * K;
        double t_layer = now_s();
        const int64_t n_run = layers_limit > 0 ? std::min(layers_limit, g.n_layer) : g.n_layer;
        for (int64_t l = 0; l < n_run; ++l) {
            beat(l);
            const Layer& L = m_.layers[(size_t) l];
            GLayer& W = gl_[(size_t) l];
            if (W.dev != cur) {                           // the next card: x through the host (T x 24 KB)
                GDev& P = gdev_[(size_t) cur];
                gpu_check(cudaSetDevice(P.id), "cudaSetDevice");
                gpu_check(cudaMemcpyAsync(x_.data(), P.x, (size_t) T * E * 4, cudaMemcpyDeviceToHost, P.s), "x down");
                gpu_check(cudaStreamSynchronize(P.s), "sync");
                cur = W.dev;
                gpu_check(cudaSetDevice(gdev_[(size_t) cur].id), "cudaSetDevice");
                gpu_check(cudaMemcpyAsync(gdev_[(size_t) cur].x, x_.data(), (size_t) T * E * 4, cudaMemcpyHostToDevice,
                                          gdev_[(size_t) cur].s), "x up");
            }
            GDev& D = gdev_[(size_t) cur];
            cudaStream_t s = D.s;
            // ---- attention
            const double t_enq = now_s();
            if (prof_on_ && L.moe) gpu_check(cudaEventRecord(D.ta, s), "event");
            gpu_check(cudaMemcpyAsync(D.xn, D.x, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
            dacan::kernels::rms_norm_weighted(D.xn, W.attn_norm, T, E, g.eps, s);
            proj(D, W.wq, D.xn, D.q, E, QD, T, s);
            proj(D, W.wk, D.xn, D.k, E, KD, T, s);
            proj(D, W.wv, D.xn, D.v, E, KD, T, s);
            if (prof_on_ && L.moe) gpu_check(cudaEventRecord(D.t1, s), "event");
            if (fused) {
                dacan::kernels::native_qsa_rms_norm_rope(D.q, (int) HD, W.q_norm, D.q, (int) (T * NH), (int) HD, (int) g.n_rot,
                                                         g.eps, scaling_, D.posq, s);
                dacan::kernels::native_qsa_rms_norm_rope(D.k, (int) HD, W.k_norm, D.k, (int) (T * NKV), (int) HD, (int) g.n_rot,
                                                         g.eps, scaling_, D.posk, s);
            } else {
                dacan::kernels::rms_norm_weighted(D.q, W.q_norm, T * NH, HD, g.eps, s);
                dacan::kernels::rms_norm_weighted(D.k, W.k_norm, T * NKV, HD, g.eps, s);
                dacan::kernels::native_rope_apply(D.q, D.q, (int) (T * NH), (int) HD, (int) g.n_rot, scaling_, D.posq, s);
                dacan::kernels::native_rope_apply(D.k, D.k, (int) (T * NKV), (int) HD, (int) g.n_rot, scaling_, D.posk, s);
            }
            // the new tokens' K/V into the cache in its format (--kv), then attention over it
            if (!dacan::m3::gpu_kv_store(D.k, T, (int) NKV, (int) HD, kv_k, W.kd, W.ks, n_past_, s) ||
                !dacan::m3::gpu_kv_store(D.v, T, (int) NKV, (int) HD, kv_v, W.vd, W.vs, n_past_, s))
                die("the K/V cache takes head_dim 128");
            if (msa_) {                                  // the index branch from the same x: q_idx, k_idx, normed and roped
                proj(D, W.iq, D.xn, D.iqo, E, IH * ID, T, s);
                proj(D, W.ik, D.xn, D.iko, E, ID, T, s);
                if (fused) {
                    dacan::kernels::native_qsa_rms_norm_rope(D.iqo, (int) ID, W.iqn, D.iqo, (int) (T * IH), (int) ID, (int) g.n_rot,
                                                             g.eps, scaling_, D.posi, s);
                    dacan::kernels::native_qsa_rms_norm_rope(D.iko, (int) ID, W.ikn, D.iko, T, (int) ID, (int) g.n_rot,
                                                             g.eps, scaling_, D.pos1, s);
                } else {
                    dacan::kernels::rms_norm_weighted(D.iqo, W.iqn, T * IH, ID, g.eps, s);
                    dacan::kernels::rms_norm_weighted(D.iko, W.ikn, T, ID, g.eps, s);
                    dacan::kernels::native_rope_apply(D.iqo, D.iqo, (int) (T * IH), (int) ID, (int) g.n_rot, scaling_, D.posi, s);
                    dacan::kernels::native_rope_apply(D.iko, D.iko, T, (int) ID, (int) g.n_rot, scaling_, D.pos1, s);
                }
                if (!dacan::m3::gpu_kv_store(D.iko, T, 1, (int) ID, kv_i, W.ikd, W.iks, n_past_, s)) die("the index keys take 128");
            }
            if (prof_on_ && L.moe) gpu_check(cudaEventRecord(D.t2, s), "event");
            // a few tokens (decode): the split attention (the group's heads together, 16 blocks side by side); a chunk:
            // the grouped (MSA) / dense kernels
            if (sparse) {
                if (!dacan::m3::gpu_index_scores(D.iqo, W.ikd, W.iks, kv_i, D.bsc, T, (int) IH, (int) ID, (int) BS, n_past_,
                                                 max_blocks_, 1.0f / std::sqrt((float) ID), s) ||
                    !dacan::m3::gpu_index_topk(D.bsc, D.bsel, T, (int) IH, (int) BS, n_past_, max_blocks_, (int) K, s) ||
                    (!dacan::m3::gpu_attention_split(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, (int) IH, (int) K, D.part,
                                                     D.att, T, (int) NH, (int) NKV, (int) HD, n_past_, scale, s) &&
                     !dacan::m3::gpu_sparse_attention(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, D.att, T, (int) NH,
                                                      (int) NKV, (int) IH, (int) K, (int) HD, (int) BS, n_past_, scale, s)))
                    die("the GPU MSA could not run (heads / blocks of 128, up to 4 index heads, top <= 32)");
            } else if (!dacan::m3::gpu_attention_split(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, nullptr, 0, 0, D.part, D.att, T,
                                                       (int) NH, (int) NKV, (int) HD, n_past_, scale, s) &&
                       !dacan::m3::gpu_attention(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.att, T, (int) NH, (int) NKV, (int) HD,
                                                 n_past_, scale, s)) {
                die("the GPU attention takes head_dim 128 and the K/V caches f32, fp16, int8, k8v4, q4_0");
            }
            if (prof_on_ && L.moe) gpu_check(cudaEventRecord(D.t3, s), "event");
            proj(D, W.wo, D.att, D.o, QD, E, T, s);
            dacan::kernels::add_inplace(D.x, D.o, T * E, s);
            // ---- feed-forward: the routed experts on the CPU while the card runs the shared expert / dense MLP
            gpu_check(cudaMemcpyAsync(D.xn, D.x, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
            dacan::kernels::rms_norm_weighted(D.xn, W.ffn_norm, T, E, g.eps, s);
            if (L.moe) {
                gpu_check(cudaMemcpyAsync(D.h_xn, D.xn, (size_t) T * E * 4, cudaMemcpyDeviceToHost, s), "xn down");
                gpu_check(cudaEventRecord(D.ev, s), "event");
                if (prof_on_) {
                    gpu_check(cudaEventRecord(D.tb, s), "event");
                    prof_.enq += now_s() - t_enq;
                }
            }
            proj(D, W.gate, D.xn, D.gt, E, L.ff, T, s);
            proj(D, W.up, D.xn, D.ut, E, L.ff, T, s);
            dacan::m3::gpu_swigluoai(D.gt, D.ut, D.gt, (int64_t) T * L.ff, g.alpha, g.limit, s);
            proj(D, W.down, D.gt, D.o, L.ff, E, T, s);
            dacan::kernels::add_inplace(D.x, D.o, T * E, s);
            if (L.moe) {
                double tw = now_s();
                gpu_check(cudaEventSynchronize(D.ev), "event sync");
                const double tc = now_s();
                prof_.wait += tc - tw;
                if (prof_on_) {
                    float ms = 0.0f;
                    if (cudaEventSynchronize(D.tb) == cudaSuccess && cudaEventElapsedTime(&ms, D.ta, D.tb) == cudaSuccess)
                        prof_.gpu += ms * 1e-3;
                    if (cudaEventElapsedTime(&ms, D.ta, D.t1) == cudaSuccess) prof_.g_qkv += ms * 1e-3;
                    if (cudaEventElapsedTime(&ms, D.t1, D.t2) == cudaSuccess) prof_.g_keys += ms * 1e-3;
                    if (cudaEventElapsedTime(&ms, D.t2, D.t3) == cudaSuccess) prof_.g_att += ms * 1e-3;
                }
                xn_.assign(D.h_xn, D.h_xn + (size_t) T * E);
                xq_.resize((size_t) T * q8_row(E));
                quant_rows(xn_.data(), E, T, xq_.data());
                o_.assign((size_t) T * E, 0.0f);
                prof_.copy += now_s() - tc;
                if (cache_on_ && T < kWholeLayerTokens) {
                    gpu_check(cudaMemsetAsync(D.o3, 0, (size_t) T * E * 4, s), "o3");
                    gpu_hook_ = [&, l](const std::vector<CachedPick>& picks) {
                        const int64_t F = g.n_ff_exp;
                        const size_t gr = nv_row(E), q81 = (size_t) (E / 32) * 36;   // a q8_1 block: 2 halves + 32 int8
                        dacan::kernels::quantize_q8_1_rows(D.xn, T, E, D.cxq, s);
                        for (const CachedPick& p : picks) {
                            const uint8_t* b = D.cpool + (size_t) p.slot * cache_blob_;
                            const void* xq = (const uint8_t*) D.cxq + (size_t) p.t * q81;
                            dacan::kernels::iq_mmvq(kTypeNvfp4, b, xq, D.cg, (int) E, (int) F, 1, s);
                            dacan::kernels::iq_mmvq(kTypeNvfp4, b + (size_t) F * gr, xq, D.cu, (int) E, (int) F, 1, s);
                            dacan::m3::gpu_swigluoai_scaled(D.cg, D.cu, D.ch, F, L.s_gate[p.e], L.s_up[p.e], g.alpha, g.limit, s);
                            dacan::kernels::quantize_q8_1_rows(D.ch, 1, F, D.chq, s);
                            dacan::kernels::iq_mmvq(kTypeNvfp4, b + (size_t) 2 * F * gr, D.chq, D.cd, (int) F, (int) E, 1, s);
                            dacan::m3::gpu_axpy(D.o3 + (size_t) p.t * E, D.cd, L.s_down[p.e] * p.w, E, s);
                        }
                        dacan::kernels::add_inplace(D.x, D.o3, T * E, s);
                        prof_.cached += (double) picks.size();
                    };
                }
                moe(L, l, T);
                gpu_hook_ = nullptr;
                tw = now_s();
                std::memcpy(D.h_o, o_.data(), (size_t) T * E * 4);
                prof_.copy += now_s() - tw;
                gpu_check(cudaMemcpyAsync(D.o2, D.h_o, (size_t) T * E * 4, cudaMemcpyHostToDevice, s), "experts up");
                dacan::kernels::add_inplace(D.x, D.o2, T * E, s);
            }
            if (dump || verbose) {
                gpu_check(cudaMemcpyAsync(x_.data(), D.x, (size_t) T * E * 4, cudaMemcpyDeviceToHost, s), "x dump");
                gpu_check(cudaStreamSynchronize(s), "sync");
                if (dump) std::copy(&x_[(size_t) (T - 1) * E], &x_[(size_t) T * E], dump->begin() + (size_t) (l * E));
                if (verbose) {
                    double d2 = 0.0;
                    for (int64_t i = 0; i < E; ++i) d2 += (double) x_[(size_t) ((T - 1) * E + i)] * x_[(size_t) ((T - 1) * E + i)];
                    std::fprintf(stderr, "dacan (minimax_m3): layer %2lld (card %d) |h| %.4g, %.3f s\n", (long long) l, D.id,
                                 std::sqrt(d2), now_s() - t_layer);
                    t_layer = now_s();
                }
            }
        }
        n_past_ += T;
        GDev& D = gdev_[(size_t) cur];
        if (!logits || n_run < g.n_layer) {              // --layers: no head after a part of the stack
            gpu_check(cudaStreamSynchronize(D.s), "sync");
            if (logits) logits->assign((size_t) g.n_vocab, 0.0f);
            prof_line(T, t_fwd);
            return;
        }
        if (&D != &gdev_.back()) die("the head is on the last card, the last layer is not");
        gpu_check(cudaMemcpyAsync(D.xn, D.x + (size_t) (T - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, D.s), "x last");
        dacan::kernels::rms_norm_weighted(D.xn, out_norm_, 1, E, g.eps, D.s);
        mmvq(out_w_, D.xn, d_logits_, E, g.n_vocab, 1, D.q81, D.s);
        logits->resize((size_t) g.n_vocab);
        gpu_check(cudaMemcpyAsync(logits->data(), d_logits_, (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost, D.s), "logits");
        gpu_check(cudaStreamSynchronize(D.s), "sync");
        prof_line(T, t_fwd);
    }

    /// The layer-major prompt path (lm_init): a run of T prompt tokens (T <= lm_tokens_) layer by layer.  A layer: the
    /// attention and the shared expert / dense MLP in sub-chunks of chunk_ (forward_gpu's kernels, the sub-chunk's own
    /// positions; a sub-chunk sees the K/V the run's earlier sub-chunks stored in this layer), the router of each
    /// sub-chunk on the card, then the routed experts of the whole run (moe_gpu).  The run's residual crosses to the next
    /// card once (a peer copy).
    void forward_gpu_lm(const int32_t* ids, int T, std::vector<float>* logits, std::vector<float>* dump) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv;
        const int64_t QD = NH * HD, KD = NKV * HD, X = g.n_expert, KU = g.n_used;
        if (n_past_ + T > ctx_) die("context full: %lld + %d > %lld", (long long) n_past_, T, (long long) ctx_);
        if (T > lm_tokens_) die("a layer-major run of %d tokens, its buffers hold %d", T, lm_tokens_);
        cur_T_ = T;
        const double t_fwd = now_s();
        lprof_ = LmProf{};
        lm_borrow();                                     // the expert caches' lent tails carry the run's buffers
        x_.assign((size_t) T * E, 0.0f);
        for (int t = 0; t < T; ++t) {
            const int32_t id = ids[t];
            if (id < 0 || id >= g.n_vocab) die("token id %d outside the vocabulary", id);
            g_q8_deq(m_.token_embd + (size_t) id * q8_row(E), x_.data() + (size_t) t * E, E);
        }
        const int64_t IH = g.idx_heads, ID = g.idx_dim, BS = g.idx_block, K = g.idx_topk;
        lm_posq_.resize((size_t) (T * NH));
        lm_posk_.resize((size_t) (T * NKV));
        lm_posi_.resize((size_t) (T * std::max<int64_t>(IH, 1)));
        lm_pos1_.resize((size_t) T);
        for (int64_t r = 0; r < T * NH; ++r) lm_posq_[(size_t) r] = (int) (n_past_ + r / NH);
        for (int64_t r = 0; r < T * NKV; ++r) lm_posk_[(size_t) r] = (int) (n_past_ + r / NKV);
        for (int64_t r = 0; r < T * IH; ++r) lm_posi_[(size_t) r] = (int) (n_past_ + r / IH);
        for (int64_t r = 0; r < T; ++r) lm_pos1_[(size_t) r] = (int) (n_past_ + r);
        int cur = gl_[0].dev;
        gpu_check(cudaSetDevice(gdev_[(size_t) cur].id), "cudaSetDevice");
        gpu_check(cudaMemcpyAsync(gdev_[(size_t) cur].lx, x_.data(), (size_t) T * E * 4, cudaMemcpyHostToDevice,
                                  gdev_[(size_t) cur].s), "x");
        const bool fused = dacan::kernels::native_norm_rope_usable((int) HD, (int) g.n_rot);
        const float scale = 1.0f / std::sqrt((float) HD);
        const int64_t n_run = layers_limit > 0 ? std::min(layers_limit, g.n_layer) : g.n_layer;
        for (int64_t l = 0; l < n_run; ++l) {
            beat(l);
            const Layer& L = m_.layers[(size_t) l];
            GLayer& W = gl_[(size_t) l];
            if (W.dev != cur) {                           // the run's residual to the next card, after the last one's work
                GDev& P = gdev_[(size_t) cur];
                GDev& N = gdev_[(size_t) W.dev];
                gpu_check(cudaSetDevice(P.id), "cudaSetDevice");
                gpu_check(cudaEventRecord(P.ev, P.s), "event");
                gpu_check(cudaSetDevice(N.id), "cudaSetDevice");
                gpu_check(cudaStreamWaitEvent(N.s, P.ev, 0), "event wait");
                gpu_check(cudaMemcpyPeerAsync(N.lx, N.id, P.lx, P.id, (size_t) T * E * 4, N.s), "x to the next card");
                cur = W.dev;
            }
            GDev& D = gdev_[(size_t) cur];
            cudaStream_t s = D.s;
            gpu_check(cudaEventRecord(W.lev[0], s), "event");
            // DACAN_M3_LM_PROF=1: each part waited for and timed on the host
            double tq = 0.0;
            if (lm_detail_) {
                gpu_check(cudaStreamSynchronize(s), "sync");
                tq = now_s();
            }
            auto tick = [&](double& acc) {
                if (!lm_detail_) return;
                gpu_check(cudaStreamSynchronize(s), "sync");
                const double t = now_s();
                acc += t - tq;
                tq = t;
            };
            for (int s0 = 0; s0 < T; s0 += chunk_) {
                const int Ts = std::min(chunk_, T - s0);
                const int64_t np = n_past_ + s0;
                float* xr = D.lx + (size_t) s0 * E;
                gpu_check(cudaMemcpyAsync(D.posq, lm_posq_.data() + (size_t) s0 * NH, (size_t) Ts * NH * sizeof(int),
                                          cudaMemcpyHostToDevice, s), "pos");
                gpu_check(cudaMemcpyAsync(D.posk, lm_posk_.data() + (size_t) s0 * NKV, (size_t) Ts * NKV * sizeof(int),
                                          cudaMemcpyHostToDevice, s), "pos");
                if (msa_) {
                    gpu_check(cudaMemcpyAsync(D.posi, lm_posi_.data() + (size_t) s0 * IH, (size_t) Ts * IH * sizeof(int),
                                              cudaMemcpyHostToDevice, s), "pos");
                    gpu_check(cudaMemcpyAsync(D.pos1, lm_pos1_.data() + (size_t) s0, (size_t) Ts * sizeof(int),
                                              cudaMemcpyHostToDevice, s), "pos");
                }
                const bool sparse = msa_ && np + Ts > BS * K;
                // ---- attention (forward_gpu's, on the sub-chunk's rows of the run)
                gpu_check(cudaMemcpyAsync(D.xn, xr, (size_t) Ts * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
                dacan::kernels::rms_norm_weighted(D.xn, W.attn_norm, Ts, E, g.eps, s);
                proj(D, W.wq, D.xn, D.q, E, QD, Ts, s);
                proj(D, W.wk, D.xn, D.k, E, KD, Ts, s);
                proj(D, W.wv, D.xn, D.v, E, KD, Ts, s);
                tick(lprof_.qkv);
                if (fused) {
                    dacan::kernels::native_qsa_rms_norm_rope(D.q, (int) HD, W.q_norm, D.q, (int) (Ts * NH), (int) HD, (int) g.n_rot,
                                                             g.eps, scaling_, D.posq, s);
                    dacan::kernels::native_qsa_rms_norm_rope(D.k, (int) HD, W.k_norm, D.k, (int) (Ts * NKV), (int) HD, (int) g.n_rot,
                                                             g.eps, scaling_, D.posk, s);
                } else {
                    dacan::kernels::rms_norm_weighted(D.q, W.q_norm, Ts * NH, HD, g.eps, s);
                    dacan::kernels::rms_norm_weighted(D.k, W.k_norm, Ts * NKV, HD, g.eps, s);
                    dacan::kernels::native_rope_apply(D.q, D.q, (int) (Ts * NH), (int) HD, (int) g.n_rot, scaling_, D.posq, s);
                    dacan::kernels::native_rope_apply(D.k, D.k, (int) (Ts * NKV), (int) HD, (int) g.n_rot, scaling_, D.posk, s);
                }
                if (!dacan::m3::gpu_kv_store(D.k, Ts, (int) NKV, (int) HD, kv_k, W.kd, W.ks, np, s) ||
                    !dacan::m3::gpu_kv_store(D.v, Ts, (int) NKV, (int) HD, kv_v, W.vd, W.vs, np, s))
                    die("the K/V cache takes head_dim 128");
                if (msa_) {
                    proj(D, W.iq, D.xn, D.iqo, E, IH * ID, Ts, s);
                    proj(D, W.ik, D.xn, D.iko, E, ID, Ts, s);
                    if (fused) {
                        dacan::kernels::native_qsa_rms_norm_rope(D.iqo, (int) ID, W.iqn, D.iqo, (int) (Ts * IH), (int) ID,
                                                                 (int) g.n_rot, g.eps, scaling_, D.posi, s);
                        dacan::kernels::native_qsa_rms_norm_rope(D.iko, (int) ID, W.ikn, D.iko, Ts, (int) ID, (int) g.n_rot, g.eps,
                                                                 scaling_, D.pos1, s);
                    } else {
                        dacan::kernels::rms_norm_weighted(D.iqo, W.iqn, Ts * IH, ID, g.eps, s);
                        dacan::kernels::rms_norm_weighted(D.iko, W.ikn, Ts, ID, g.eps, s);
                        dacan::kernels::native_rope_apply(D.iqo, D.iqo, (int) (Ts * IH), (int) ID, (int) g.n_rot, scaling_, D.posi, s);
                        dacan::kernels::native_rope_apply(D.iko, D.iko, Ts, (int) ID, (int) g.n_rot, scaling_, D.pos1, s);
                    }
                    if (!dacan::m3::gpu_kv_store(D.iko, Ts, 1, (int) ID, kv_i, W.ikd, W.iks, np, s)) die("the index keys take 128");
                }
                tick(lprof_.keys);
                if (sparse) {
                    if (!dacan::m3::gpu_index_scores(D.iqo, W.ikd, W.iks, kv_i, D.bsc, Ts, (int) IH, (int) ID, (int) BS, np,
                                                     max_blocks_, 1.0f / std::sqrt((float) ID), s) ||
                        !dacan::m3::gpu_index_topk(D.bsc, D.bsel, Ts, (int) IH, (int) BS, np, max_blocks_, (int) K, s) ||
                        (!dacan::m3::gpu_attention_split(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, (int) IH, (int) K, D.part,
                                                         D.att, Ts, (int) NH, (int) NKV, (int) HD, np, scale, s) &&
                         !dacan::m3::gpu_sparse_attention(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, D.att, Ts, (int) NH,
                                                          (int) NKV, (int) IH, (int) K, (int) HD, (int) BS, np, scale, s)))
                        die("the GPU MSA could not run (heads / blocks of 128, up to 4 index heads, top <= 32)");
                } else if (!dacan::m3::gpu_attention_split(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, nullptr, 0, 0, D.part, D.att, Ts,
                                                           (int) NH, (int) NKV, (int) HD, np, scale, s) &&
                           !dacan::m3::gpu_attention(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.att, Ts, (int) NH, (int) NKV,
                                                     (int) HD, np, scale, s)) {
                    die("the GPU attention takes head_dim 128 and the K/V caches f32, fp16, int8, k8v4, q4_0");
                }
                tick(lprof_.att);
                proj(D, W.wo, D.att, D.o, QD, E, Ts, s);
                dacan::kernels::add_inplace(xr, D.o, Ts * E, s);
                tick(lprof_.out);
                // ---- feed-forward: the router of the sub-chunk and its normalised x for the run's experts, then the shared
                // expert / dense MLP into the rows
                gpu_check(cudaMemcpyAsync(D.xn, xr, (size_t) Ts * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
                dacan::kernels::rms_norm_weighted(D.xn, W.ffn_norm, Ts, E, g.eps, s);
                if (L.moe) {
                    if (!dacan::m3::gpu_router(D.xn, W.rw, W.rb, D.llg, Ts, (int) X, (int) E, (int) KU, g.exp_scale,
                                               D.lsel + (size_t) s0 * KU, D.lwt + (size_t) s0 * KU, s))
                        die("the GPU router takes up to 128 experts, top 8");
                    dacan::kernels::f32_to_f16_bulk(D.xn, D.lxn + (size_t) s0 * E, (int64_t) Ts * E, s);
                }
                proj(D, W.gate, D.xn, D.gt, E, L.ff, Ts, s);
                proj(D, W.up, D.xn, D.ut, E, L.ff, Ts, s);
                dacan::m3::gpu_swigluoai(D.gt, D.ut, D.gt, (int64_t) Ts * L.ff, g.alpha, g.limit, s);
                proj(D, W.down, D.gt, D.o, L.ff, E, Ts, s);
                dacan::kernels::add_inplace(xr, D.o, Ts * E, s);
                tick(lprof_.ffn);
            }
            gpu_check(cudaEventRecord(W.lev[1], s), "event");
            if (L.moe) moe_gpu(D, W, l, T);
            gpu_check(cudaEventRecord(W.lev[2], s), "event");
            if (dump) {
                gpu_check(cudaMemcpyAsync(dump->data() + (size_t) (l * E), D.lx + (size_t) (T - 1) * E, (size_t) E * 4,
                                          cudaMemcpyDeviceToHost, s), "x dump");
                gpu_check(cudaStreamSynchronize(s), "sync");
            }
        }
        n_past_ += T;
        GDev& D = gdev_[(size_t) cur];
        if (logits && n_run == g.n_layer) {
            if (&D != &gdev_.back()) die("the head is on the last card, the last layer is not");
            gpu_check(cudaMemcpyAsync(D.xn, D.lx + (size_t) (T - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, D.s), "x last");
            dacan::kernels::rms_norm_weighted(D.xn, out_norm_, 1, E, g.eps, D.s);
            mmvq(out_w_, D.xn, d_logits_, E, g.n_vocab, 1, D.q81, D.s);
            logits->resize((size_t) g.n_vocab);
            gpu_check(cudaMemcpyAsync(logits->data(), d_logits_, (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost, D.s), "logits");
        } else if (logits) {
            logits->assign((size_t) g.n_vocab, 0.0f);
        }
        for (GDev& Dv : gdev_) {
            gpu_check(cudaSetDevice(Dv.id), "cudaSetDevice");
            gpu_check(cudaStreamSynchronize(Dv.s), "sync");
        }
        lm_prof_line(T, t_fwd, n_run);
    }

    /// The routed experts of a layer-major run on the layer's card: the run's picks to the host and sorted by expert there
    /// (by token inside an expert), back as the experts' rows; the experts cached on the card first, the rest streamed into
    /// the ring on the copy stream (kLmRing ahead) while the card multiplies the previous ones (expert_gpu).  Added into the
    /// run's residual.
    void moe_gpu(GDev& D, GLayer& W, int64_t l, int T) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, X = g.n_expert, KU = g.n_used;
        cudaStream_t s = D.s;
        const double t0 = now_s();
        const size_t np = (size_t) T * (size_t) KU;
        gpu_check(cudaMemcpyAsync(lm_sel_h_.data(), D.lsel, np * sizeof(int), cudaMemcpyDeviceToHost, s), "picks down");
        gpu_check(cudaMemcpyAsync(lm_wt_h_.data(), D.lwt, np * sizeof(float), cudaMemcpyDeviceToHost, s), "weights down");
        gpu_check(cudaStreamSynchronize(s), "sync");
        const double t1 = now_s();
        lprof_.wait += t1 - t0;
        std::vector<int> cnt((size_t) X, 0), off((size_t) X + 1, 0), fill((size_t) X, 0);
        for (size_t i = 0; i < np; ++i) {
            const int e = lm_sel_h_[i];
            if (e < 0 || e >= X) die("the GPU router picked expert %d", e);
            ++cnt[(size_t) e];
        }
        for (int64_t e = 0; e < X; ++e) off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
        for (int t = 0; t < T; ++t)
            for (int64_t k = 0; k < KU; ++k) {
                const size_t i = (size_t) t * KU + (size_t) k;
                const int e = lm_sel_h_[i];
                const int p = off[(size_t) e] + fill[(size_t) e]++;
                lm_rows_h_[(size_t) p] = t;
                lm_rw_h_[(size_t) p] = lm_wt_h_[i];
            }
        if (routes_path_) {
            if (routes_.empty()) routes_.assign((size_t) (g.n_layer * X), 0);
            for (int64_t e = 0; e < X; ++e) routes_[(size_t) (l * X + e)] += (uint64_t) cnt[(size_t) e];
        }
        gpu_check(cudaMemcpyAsync(D.lrows, lm_rows_h_.data(), np * sizeof(int), cudaMemcpyHostToDevice, s), "rows up");
        gpu_check(cudaMemcpyAsync(D.lrw, lm_rw_h_.data(), np * sizeof(float), cudaMemcpyHostToDevice, s), "row weights up");
        // the experts: the ones cached on this card here; the streamed ones split with the other card when the two are
        // peers over NVLink (every other one: each card's own PCIe link carries its half) - the other card gets the run's
        // x (lxn) and the rows over the bridge, sums its share into its own lx, and this card adds that over the bridge
        GDev* O = lm_peer_ && gdev_.size() == 2 ? &gdev_[(size_t) (&D == &gdev_[0] ? 1 : 0)] : nullptr;
        std::vector<int> cached, mine, theirs;
        int k = 0;
        for (int64_t e = 0; e < X; ++e) {
            if (!cnt[(size_t) e]) continue;
            if (cache_on_ && cslot_[(size_t) (l * X + e)] >= 0) cached.push_back((int) e);
            else ((O && (k++ & 1)) ? theirs : mine).push_back((int) e);
        }
        if (O && !theirs.empty()) {
            gpu_check(cudaSetDevice(O->id), "cudaSetDevice");
            gpu_check(cudaStreamWaitEvent(O->s, W.lev[1], 0), "event wait");
            gpu_check(cudaMemcpyAsync(O->lrows, lm_rows_h_.data(), np * sizeof(int), cudaMemcpyHostToDevice, O->s), "rows up");
            gpu_check(cudaMemcpyAsync(O->lrw, lm_rw_h_.data(), np * sizeof(float), cudaMemcpyHostToDevice, O->s), "row weights up");
            gpu_check(cudaMemcpyPeerAsync(O->lxn, O->id, D.lxn, D.id, (size_t) T * E * 2, O->s), "x to the other card");
            gpu_check(cudaMemsetAsync(O->lx, 0, (size_t) T * E * 4, O->s), "partial sum");
            lm_stream_experts(*O, l, theirs, off, cnt);
            gpu_check(cudaEventRecord(O->ev_ep, O->s), "event");
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
        }
        for (int e : cached)
            expert_gpu(D, l, e, D.cpool + (size_t) cslot_[(size_t) (l * X + e)] * cache_blob_, off[(size_t) e], cnt[(size_t) e]);
        lm_stream_experts(D, l, mine, off, cnt);
        if (O && !theirs.empty()) {
            gpu_check(cudaStreamWaitEvent(s, O->ev_ep, 0), "event wait");
            dacan::kernels::add_inplace(D.lx, O->lx, (int64_t) T * E, s);   // the other card's partial sum, read over NVLink
        }
        lprof_.streamed += (int64_t) (mine.size() + theirs.size());
        lprof_.theirs += (int64_t) theirs.size();
        lprof_.cached += (int64_t) cached.size();
        lprof_.enq += now_s() - t1;
    }

    /// The streamed experts `list` of layer `l` on card Dx: each copied from the pinned arena into the card's ring on its
    /// copy stream (kLmRing ahead), multiplied on its compute stream when it has arrived.
    void lm_stream_experts(GDev& Dx, int64_t l, const std::vector<int>& list, const std::vector<int>& off, const std::vector<int>& cnt) {
        const Geo& g = g_;
        const size_t blob = (size_t) g.n_ff_exp * nv_row(g.n_embd) * 2 + (size_t) g.n_embd * nv_row(g.n_ff_exp);
        auto copy_in = [&](int slot, int e) {
            gpu_check(cudaStreamWaitEvent(Dx.cs, Dx.rfree[slot], 0), "event wait");
            blob_up(Dx.ring + (size_t) slot * blob, l, e, Dx.cs);
            gpu_check(cudaEventRecord(Dx.rready[slot], Dx.cs), "event");
        };
        const int ns = (int) list.size();
        for (int i = 0; i < std::min(kLmRing, ns); ++i) copy_in(i, list[(size_t) i]);
        for (int i = 0; i < ns; ++i) {
            const int slot = i % kLmRing, e = list[(size_t) i];
            gpu_check(cudaStreamWaitEvent(Dx.s, Dx.rready[slot], 0), "event wait");
            expert_gpu(Dx, l, e, Dx.ring + (size_t) slot * blob, off[(size_t) e], cnt[(size_t) e]);
            gpu_check(cudaEventRecord(Dx.rfree[slot], Dx.s), "event");
            if (i + kLmRing < ns) copy_in(slot, list[(size_t) (i + kLmRing)]);
        }
    }

    /// One routed expert of a layer-major run on card D: its NVFP4 blob ([gate F rows | up F rows | down E rows], on the
    /// card) dequantized to FP16 with its global scales folded in, then its M rows (lrows / lrw from `off`) in blocks of
    /// kLmRows: their x gathered, gate|up on the tensor cores, swigluoai, down, added into D's lx times the weight.
    void expert_gpu(GDev& D, int64_t l, int e, const uint8_t* blob, int off, int M) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, F = g.n_ff_exp, X = g.n_expert;
        const size_t gr = nv_row(E);
        cudaStream_t s = D.s;
        uint16_t* wgu = D.w16;
        uint16_t* wd = D.w16 + (size_t) (2 * F * E);
        const float* sc = D.lsc + (size_t) (l * 3 * X);
        dacan::kernels::iq_dequant_f16_scaled(kTypeNvfp4, blob, F * E, wgu, sc + e, s);
        dacan::kernels::iq_dequant_f16_scaled(kTypeNvfp4, blob + (size_t) F * gr, F * E, wgu + (size_t) (F * E), sc + X + e, s);
        dacan::kernels::iq_dequant_f16_scaled(kTypeNvfp4, blob + (size_t) 2 * F * gr, E * F, wd, sc + 2 * X + e, s);
        for (int r0 = 0; r0 < M; r0 += kLmRows) {
            const int mb = std::min(kLmRows, M - r0);
            const int* rows = D.lrows + off + r0;
            dacan::m3::gpu_gather_rows_f16(D.lxn, rows, mb, (int) E, D.bx, s);
            D.gemm->f16(D.bx, wgu, D.bgu, mb, 2 * F, E);
            dacan::m3::gpu_swigluoai_rows_f16(D.bgu, mb, (int) F, g.alpha, g.limit, D.bh, s);
            D.gemm->f16(D.bh, wd, D.bd, mb, E, F);
            dacan::m3::gpu_scatter_add_rows(D.bd, rows, D.lrw + off + r0, mb, (int) E, D.lx, s);
        }
    }

    /// a layer-major run's profile on stderr: the cards' time in the attention + shared expert part and in the routed
    /// experts' part (from the layers' events), the experts streamed and cached, the host's waits and enqueueing
    void lm_prof_line(int T, double t_fwd, int64_t n_run) {
        if (!prof_on_) return;
        const Geo& g = g_;
        double att = 0.0, ex = 0.0;
        for (int64_t l = 0; l < n_run; ++l) {
            const GLayer& W = gl_[(size_t) l];
            gpu_check(cudaSetDevice(W.dev), "cudaSetDevice");
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, W.lev[0], W.lev[1]) == cudaSuccess) att += ms * 1e-3;
            if (cudaEventElapsedTime(&ms, W.lev[1], W.lev[2]) == cudaSuccess) ex += ms * 1e-3;
        }
        cudaGetLastError();
        const size_t blob = (size_t) g.n_ff_exp * nv_row(g.n_embd) * 2 + (size_t) g.n_embd * nv_row(g.n_ff_exp);
        const double gb = (double) lprof_.streamed * (double) blob / 1e9, all = now_s() - t_fwd;
        char parts[200] = "";
        if (lm_detail_)
            std::snprintf(parts, sizeof parts, " (q/k/v %.2f, keys %.2f, attention %.2f, out %.2f, router + shared expert %.2f)",
                          lprof_.qkv, lprof_.keys, lprof_.att, lprof_.out, lprof_.ffn);
        std::fprintf(stderr, "dacan (minimax_m3): layer-major run %d at %lld: %.2f s, %.0f t/s = the cards' attention and shared "
                     "expert %.2f%s + their routed experts %.2f (%lld streamed = %.1f GB, %.1f GB/s, %lld of them by the other card "
                     "over NVLink; %lld cached) | host: waits for the picks %.2f, enqueueing %.2f\n",
                     T, (long long) (n_past_ - T), all, T / all, att, parts, ex, (long long) lprof_.streamed, gb, ex > 0 ? gb / ex : 0.0,
                     (long long) lprof_.theirs, (long long) lprof_.cached, lprof_.wait, lprof_.enq);
    }

    /// the profile of a prompt chunk (Prof) on stderr: where its time went, the rest = the cards' tail and the layer
    /// boundaries' copies between the cards
    void prof_line(int T, double t_fwd) {
        if (!prof_on_) return;
        if (T < kWholeLayerTokens) {                     // decode: the sum of 64 forwards, one line for them
            const double all = now_s() - t_fwd;
            dec_.wait += prof_.wait;
            dec_.copy += prof_.copy;
            dec_.router += prof_.router;
            dec_.gu += prof_.gu;
            dec_.down += prof_.down;
            dec_.comb += prof_.comb;
            dec_.gu_work += prof_.gu_work;
            dec_.down_work += prof_.down_work;
            dec_.gpu += prof_.gpu;
            dec_.cached += prof_.cached;
            dec_.g_qkv += prof_.g_qkv;
            dec_.g_keys += prof_.g_keys;
            dec_.g_att += prof_.g_att;
            dec_.enq += prof_.enq;
            dec_all_ += all;
            dec_n_ += T;
            if (dec_n_ >= 64) {
                const Prof& p = dec_;
                const double ex = p.router + p.gu + p.down + p.comb, nt = (double) g_pool->width();
                std::fprintf(stderr, "dacan (minimax_m3): decode %d at %lld: %.2f s, %.1f t/s = waiting for the cards %.2f "
                             "(their attention part %.2f: q/k/v %.2f, keys %.2f, attention %.2f, out %.2f; enqueued in %.2f) + "
                             "experts %.2f (router %.2f, gate/up %.2f in work %.0f%%, down %.2f in work %.0f%%, sum %.2f; the cards ran %.0f of the picks) + "
                             "copies %.2f + the rest %.2f\n",
                             dec_n_, (long long) n_past_, dec_all_, dec_n_ / dec_all_, p.wait, p.gpu, p.g_qkv, p.g_keys, p.g_att,
                             p.gpu - p.g_qkv - p.g_keys - p.g_att, p.enq, ex, p.router, p.gu,
                             100.0 * p.gu_work / (p.gu * nt + 1e-12), p.down, 100.0 * p.down_work / (p.down * nt + 1e-12),
                             p.comb, p.cached, p.copy, dec_all_ - p.wait - ex - p.copy);
                dec_ = Prof{};
                dec_all_ = 0.0;
                dec_n_ = 0;
            }
            return;
        }
        const Prof& p = prof_;
        const double all = now_s() - t_fwd, ex = p.router + p.gu + p.down + p.comb, nt = (double) g_pool->width();
        std::fprintf(stderr, "dacan (minimax_m3): chunk %d at %lld: %.2f s, %.0f t/s = waiting for the cards %.2f (their attention "
                     "part %.2f: q/k/v %.2f, keys %.2f, attention %.2f, out %.2f) + experts %.2f (router %.2f, gate/up %.2f in work "
                     "%.0f%%, down %.2f in work %.0f%%, sum %.2f) + copies %.2f + the rest %.2f\n",
                     T, (long long) (n_past_ - T), all, T / all, p.wait, p.gpu, p.g_qkv, p.g_keys, p.g_att,
                     p.gpu - p.g_qkv - p.g_keys - p.g_att, ex, p.router, p.gu, 100.0 * p.gu_work / (p.gu * nt + 1e-12), p.down,
                     100.0 * p.down_work / (p.down * nt + 1e-12), p.comb, p.copy, all - p.wait - ex - p.copy);
    }

    std::vector<GDev> gdev_;
    std::vector<GLayer> gl_;
    dacan::m3::KvFmt kv_i = dacan::m3::KvFmt::I8;   // MSA's index-key cache (init_gpu: F32 / F16 as K, else int8)
    int64_t max_blocks_ = 0;                          // the context's blocks of idx_block (the score buffer's width)
    void* out_w_ = nullptr;
    float* out_norm_ = nullptr;
    float* d_logits_ = nullptr;
    dacan::kernels::RopeScaling scaling_;
#endif

    void forward(const int32_t* ids, int T, std::vector<float>* logits, std::vector<float>* dump) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv;
        const int64_t QD = NH * HD, KD = NKV * HD;
        if (n_past_ + T > ctx_) die("context full: %lld + %d > %lld", (long long) n_past_, T, (long long) ctx_);
        cur_T_ = T;
        if (kc_.empty()) {
            kc_.assign((size_t) (g.n_layer * ctx_ * KD), 0.0f);
            vc_.assign((size_t) (g.n_layer * ctx_ * KD), 0.0f);
        }
        x_.assign((size_t) T * E, 0.0f);
        xn_.resize((size_t) T * E);
        xq_.resize((size_t) T * q8_row(std::max(QD, std::max(E, std::max(g.n_ff, g.n_ff_shexp)))));
        q_.resize((size_t) T * QD);
        k_.resize((size_t) T * KD);
        v_.resize((size_t) T * KD);
        att_.resize((size_t) T * QD);
        o_.resize((size_t) T * E);
        for (int t = 0; t < T; ++t) {
            const int32_t id = ids[t];
            if (id < 0 || id >= g.n_vocab) die("token id %d outside the vocabulary", id);
            g_q8_deq(m_.token_embd + (size_t) id * q8_row(E), x_.data() + (size_t) t * E, E);
        }
        double t_layer = now_s();
        const int64_t n_run = layers_limit > 0 ? std::min(layers_limit, g.n_layer) : g.n_layer;
        for (int64_t l = 0; l < n_run; ++l) {
            beat(l);
            const Layer& L = m_.layers[(size_t) l];
            // a long chunk routes to nearly every expert: read the next layers' whole expert tensors ahead (the mapping)
            if (T >= kWholeLayerTokens && !arena_on_)
                for (int64_t a = l == 0 ? 1 : l + 2; a <= l + 2 && a < g.n_layer; ++a) {
                    std::vector<std::pair<const void*, size_t>> r;
                    m_.expert_ranges(a, -1, r);
                    for (const auto& x : r) pf_.add(x.first, x.second);
                }
            // ---- attention
            par(T, [&](int64_t b, int64_t e) {
                for (int64_t t = b; t < e; ++t) rms_norm(&x_[(size_t) (t * E)], L.attn_norm, E, g.eps, &xn_[(size_t) (t * E)]);
            });
            quant_rows(xn_.data(), E, T, xq_.data());
            gemv_q8(L.wq, E, QD, xq_.data(), T, q_.data());
            gemv_q8(L.wk, E, KD, xq_.data(), T, k_.data());
            gemv_q8(L.wv, E, KD, xq_.data(), T, v_.data());
            const int64_t IH = g.idx_heads, ID = g.idx_dim, BS = g.idx_block, K = g.idx_topk;
            if (msa_) {                                 // MSA's index branch from the same x: q_idx [T][IH][ID], k_idx [T][ID]
                iq_.resize((size_t) (T * IH * ID));
                ik_.resize((size_t) (T * ID));
                gemv_q8(idxq8_[(size_t) l].data(), E, IH * ID, xq_.data(), T, iq_.data());
                gemv_q8(idxk8_[(size_t) l].data(), E, ID, xq_.data(), T, ik_.data());
            }
            const int64_t half = g.n_rot / 2;
            // a head's RMS norm (its weight carries the 1 + w) and the partial neox RoPE at position p - q, k, and with
            // MSA the index q / k as the reference ropes them too
            auto norm_rope = [&](float* vec, const float* w, int64_t p) {
                float tmp[512];
                rms_norm(vec, w, HD, g.eps, tmp);
                const float* c = &rope_cos_[(size_t) (p * half)];
                const float* s = &rope_sin_[(size_t) (p * half)];
                for (int64_t j = 0; j < half; ++j) {
                    const float x1 = tmp[j], x2 = tmp[j + half];
                    vec[j] = x1 * c[j] - x2 * s[j];
                    vec[j + half] = x2 * c[j] + x1 * s[j];
                }
                for (int64_t j = g.n_rot; j < HD; ++j) vec[j] = tmp[j];
            };
            const int64_t nrow = NH + NKV + (msa_ ? IH + 1 : 0);
            par((int64_t) T * nrow, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    const int64_t t = i / nrow, h = i % nrow, p = n_past_ + t;
                    if (h < NH) norm_rope(&q_[(size_t) (t * QD + h * HD)], L.q_norm, p);
                    else if (h < NH + NKV) norm_rope(&k_[(size_t) (t * KD + (h - NH) * HD)], L.k_norm, p);
                    else if (h < NH + NKV + IH) norm_rope(&iq_[(size_t) ((t * IH + (h - NH - NKV)) * ID)], L.idx_q_norm, p);
                    else norm_rope(&ik_[(size_t) (t * ID)], L.idx_k_norm, p);
                }
            });
            float* kc = &kc_[(size_t) (l * ctx_ * KD)];
            float* vc = &vc_[(size_t) (l * ctx_ * KD)];
            for (int t = 0; t < T; ++t) {
                std::memcpy(kc + (size_t) ((n_past_ + t) * KD), &k_[(size_t) (t * KD)], (size_t) KD * sizeof(float));
                std::memcpy(vc + (size_t) ((n_past_ + t) * KD), &v_[(size_t) (t * KD)], (size_t) KD * sizeof(float));
            }
            // MSA: once a query sees more than K blocks, per group its own block and the K - 1 best others by
            // block score = max over the block of q_idx . k_idx / sqrt(ID) (ties: the lower block), ascending
            const bool sparse = msa_ && n_past_ + T > BS * K;
            if (msa_) {
                if (ikc_.empty()) ikc_.assign((size_t) (g.n_layer * ctx_ * ID), 0.0f);
                float* ikc = &ikc_[(size_t) (l * ctx_ * ID)];
                for (int t = 0; t < T; ++t)
                    std::memcpy(ikc + (size_t) ((n_past_ + t) * ID), &ik_[(size_t) (t * ID)], (size_t) ID * sizeof(float));
            }
            if (sparse) {
                sel_.assign((size_t) (T * IH * K), -1);
                const float* ikc = &ikc_[(size_t) (l * ctx_ * ID)];
                const float iscale = 1.0f / std::sqrt((float) ID);
                par((int64_t) T * IH, [&](int64_t b, int64_t e) {
                    std::vector<float> bs;
                    std::vector<int32_t> order;
                    for (int64_t w = b; w < e; ++w) {
                        const int64_t t = w / IH, r = w % IH, p = n_past_ + t, nb = p / BS + 1;
                        int32_t* out = &sel_[(size_t) (w * K)];
                        if (nb <= K) {
                            for (int64_t x = 0; x < nb; ++x) out[x] = (int32_t) x;
                            continue;
                        }
                        const float* qi = &iq_[(size_t) ((t * IH + r) * ID)];
                        bs.assign((size_t) (nb - 1), -INFINITY);    // the blocks before its own: every key visible
                        for (int64_t blk = 0; blk < nb - 1; ++blk)
                            for (int64_t j = blk * BS; j < (blk + 1) * BS; ++j) {
                                const float* kj = ikc + (size_t) (j * ID);
                                float d = 0.0f;
                                for (int64_t c = 0; c < ID; ++c) d += qi[c] * kj[c];
                                bs[(size_t) blk] = std::max(bs[(size_t) blk], d * iscale);
                            }
                        order.resize((size_t) (nb - 1));
                        std::iota(order.begin(), order.end(), 0);
                        std::partial_sort(order.begin(), order.begin() + (K - 1), order.end(), [&](int32_t a, int32_t c) {
                            return bs[(size_t) a] > bs[(size_t) c] || (bs[(size_t) a] == bs[(size_t) c] && a < c);
                        });
                        std::vector<int32_t> ch(order.begin(), order.begin() + (K - 1));
                        ch.push_back((int32_t) (nb - 1));
                        std::sort(ch.begin(), ch.end());
                        std::copy(ch.begin(), ch.end(), out);
                    }
                });
            }
            const float scale = 1.0f / std::sqrt((float) HD);
            const int64_t grp = NH / NKV;
            par((int64_t) T * NH, [&](int64_t b, int64_t e) {
                std::vector<float> sc((size_t) (n_past_ + T));
                std::vector<int64_t> keys;
                for (int64_t i = b; i < e; ++i) {
                    const int64_t t = i / NH, h = i % NH, kvh = h / grp;
                    const int64_t p = n_past_ + t;
                    // the keys it attends to: 0 .. p, or with MSA the selected blocks of its group (causal in its own)
                    keys.clear();
                    if (sparse) {
                        const int32_t* my = &sel_[(size_t) ((t * IH + h / (NH / IH)) * K)];
                        for (int64_t x = 0; x < K && my[x] >= 0; ++x)
                            for (int64_t j = (int64_t) my[x] * BS; j <= std::min((int64_t) my[x] * BS + BS - 1, p); ++j) keys.push_back(j);
                    }
                    const int64_t nk = sparse ? (int64_t) keys.size() : p + 1;
                    const float* qv = &q_[(size_t) (t * QD + h * HD)];
                    float mx = -INFINITY;
                    for (int64_t a = 0; a < nk; ++a) {
                        const int64_t j = sparse ? keys[(size_t) a] : a;
                        const float* kv = kc + (size_t) (j * KD + kvh * HD);
                        float d = 0.0f;
                        for (int64_t c = 0; c < HD; ++c) d += qv[c] * kv[c];
                        sc[(size_t) a] = d * scale;
                        mx = std::max(mx, sc[(size_t) a]);
                    }
                    double sum = 0.0;
                    for (int64_t a = 0; a < nk; ++a) {
                        sc[(size_t) a] = std::exp(sc[(size_t) a] - mx);
                        sum += sc[(size_t) a];
                    }
                    float* out = &att_[(size_t) (t * QD + h * HD)];
                    std::fill(out, out + HD, 0.0f);
                    const float inv = (float) (1.0 / sum);
                    for (int64_t a = 0; a < nk; ++a) {
                        const int64_t j = sparse ? keys[(size_t) a] : a;
                        const float w = sc[(size_t) a] * inv;
                        const float* vv = vc + (size_t) (j * KD + kvh * HD);
                        for (int64_t c = 0; c < HD; ++c) out[c] += w * vv[c];
                    }
                }
            });
            quant_rows(att_.data(), QD, T, xq_.data());
            gemv_q8(L.wo, QD, E, xq_.data(), T, o_.data());
            par((int64_t) T * E, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x_[(size_t) i] += o_[(size_t) i];
            });
            // ---- feed-forward
            par(T, [&](int64_t b, int64_t e) {
                for (int64_t t = b; t < e; ++t) rms_norm(&x_[(size_t) (t * E)], L.ffn_norm, E, g.eps, &xn_[(size_t) (t * E)]);
            });
            quant_rows(xn_.data(), E, T, xq_.data());
            mlp_q8(L, T);                                   // o_ = dense MLP / shared expert
            if (L.moe) moe(L, l, T);                        // o_ += routed experts
            par((int64_t) T * E, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x_[(size_t) i] += o_[(size_t) i];
            });
            if (dump) std::copy(&x_[(size_t) (T - 1) * E], &x_[(size_t) T * E], dump->begin() + (size_t) (l * E));
            if (verbose) {
                double d = 0.0;
                for (int64_t i = 0; i < E; ++i) d += (double) x_[(size_t) ((T - 1) * E + i)] * x_[(size_t) ((T - 1) * E + i)];
                std::fprintf(stderr, "dacan (minimax_m3): layer %2lld |h| %.4g, %.2f s\n", (long long) l, std::sqrt(d), now_s() - t_layer);
                t_layer = now_s();
            }
        }
        n_past_ += T;
        if (!logits) return;
        if (n_run < g.n_layer) {                        // --layers: no head after a part of the stack
            logits->assign((size_t) g.n_vocab, 0.0f);
            return;
        }
        rms_norm(&x_[(size_t) (T - 1) * E], m_.output_norm, E, g.eps, xn_.data());
        quant_rows(xn_.data(), E, 1, xq_.data());
        logits->resize((size_t) g.n_vocab);
        gemv_q8(m_.output, E, g.n_vocab, xq_.data(), 1, logits->data());
    }

    /// o_ = down(swigluoai(gate . x, up . x)) with Q8_0 weights - the dense MLP or the shared expert; xq_ holds x.
    void mlp_q8(const Layer& L, int T) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, F = L.ff;
        gt_.resize((size_t) T * F);
        ut_.resize((size_t) T * F);
        gemv_q8(L.gate, E, F, xq_.data(), T, gt_.data());
        gemv_q8(L.up, E, F, xq_.data(), T, ut_.data());
        par((int64_t) T * F, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) gt_[(size_t) i] = swigluoai(gt_[(size_t) i], ut_[(size_t) i], g.alpha, g.limit);
        });
        hq_.resize((size_t) T * q8_row(F));
        quant_rows(gt_.data(), F, T, hq_.data());
        gemv_q8(L.down, F, E, hq_.data(), T, o_.data());
    }

    /// o_ += sum over the chosen experts of weight * expert(x): NVFP4 rows on AVX-512, two rows a call (a gate row
    /// with its up row; two down rows), up to 8 tokens a call.  xq_ holds x as Q8_0, xn_ as floats.
    void moe(const Layer& L, int64_t l, int T) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, F = g.n_ff_exp, X = g.n_expert, K = g.n_used;
        double tp = now_s();
        // router: sigmoid(W x); the top K of sigmoid + bias; weights = the chosen sigmoids renormalised x scale
        std::vector<float> logit((size_t) (T * X));
        par((int64_t) T * X, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const int64_t t = i / X, x = i % X;
                logit[(size_t) i] = dot_f32(L.router + (size_t) (x * E), &xn_[(size_t) (t * E)], E);
            }
        });
        std::vector<int32_t> sel((size_t) (T * K));
        std::vector<float> wt((size_t) (T * K));
        par(T, [&](int64_t tb, int64_t te) {               // each token's top K on its own (one thread did all 512)
            std::vector<float> sg((size_t) X), key((size_t) X);
            std::vector<int> order((size_t) X);
            for (int64_t t = tb; t < te; ++t) {
                for (int64_t e = 0; e < X; ++e) {
                    sg[(size_t) e] = 1.0f / (1.0f + std::exp(-logit[(size_t) (t * X + e)]));
                    key[(size_t) e] = sg[(size_t) e] + L.bias[e];
                }
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
                    return key[(size_t) a] > key[(size_t) b] || (key[(size_t) a] == key[(size_t) b] && a < b);
                });
                double s = 0.0;
                for (int64_t k = 0; k < K; ++k) s += sg[(size_t) order[(size_t) k]];
                for (int64_t k = 0; k < K; ++k) {
                    sel[(size_t) (t * K + k)] = order[(size_t) k];
                    wt[(size_t) (t * K + k)] = (float) (sg[(size_t) order[(size_t) k]] / s) * g.exp_scale;
                }
            }
        });
        // the tokens of every chosen expert; pair p = (expert, slot) owns act/down buffers
        std::vector<std::vector<int>> etok((size_t) X);
        std::vector<int> pair_of((size_t) (T * K));
        if (routes_path_) {                                 // DACAN_M3_ROUTES: how often each expert was chosen
            if (routes_.empty()) routes_.assign((size_t) (g.n_layer * X), 0);
            for (int64_t i = 0; i < T * K; ++i) ++routes_[(size_t) (l * X + sel[(size_t) i])];
        }
        // the picks of experts cached on the card go there first (the hook launches them now, so the card runs them while
        // the CPU does the rest); the CPU leaves them out
        std::vector<char> on_card((size_t) (T * K), 0);
        if (gpu_hook_ && cache_on_) {
            std::vector<CachedPick> picks;
            for (int t = 0; t < T; ++t)
                for (int64_t k = 0; k < K; ++k) {
                    const int e = sel[(size_t) (t * K + k)];
                    const int slot = cslot_[(size_t) (l * X + e)];
                    if (slot < 0) continue;
                    picks.push_back({t, slot, e, wt[(size_t) (t * K + k)]});
                    on_card[(size_t) (t * K + k)] = 1;
                }
            if (!picks.empty()) gpu_hook_(picks);
        }
        for (int t = 0; t < T; ++t)
            for (int64_t k = 0; k < K; ++k)
                if (!on_card[(size_t) (t * K + k)]) etok[(size_t) sel[(size_t) (t * K + k)]].push_back(t);
        std::vector<int> used, base((size_t) X, -1);
        int np = 0;
        for (int64_t e = 0; e < X; ++e)
            if (!etok[(size_t) e].empty()) {
                used.push_back((int) e);
                base[(size_t) e] = np;
                np += (int) etok[(size_t) e].size();
            }
        if (T < kWholeLayerTokens && !arena_on_) {   // the chosen experts' bytes asked for at once (from the mapping)
            std::vector<std::pair<const void*, size_t>> r;
            for (int e : used) m_.expert_ranges(l, e, r);
            for (const auto& x : r) willneed(x.first, x.second);
        }
        {
            std::vector<int> fill((size_t) X, 0);
            for (int t = 0; t < T; ++t)
                for (int64_t k = 0; k < K; ++k) {
                    const int e = sel[(size_t) (t * K + k)];
                    pair_of[(size_t) (t * K + k)] = on_card[(size_t) (t * K + k)] ? -1 : base[(size_t) e] + fill[(size_t) e]++;
                }
        }
        // the activations, prepared once per token for the gate/up rows
        if ((int) actx_.size() < T) actx_.resize((size_t) T);
        par(T, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; ++t)
                dacan::kernels::cpu::nvfp4_prepare(xq_.data() + (size_t) t * q8_row(E), (int) E, &actx_[(size_t) t]);
        });
        double t1 = now_s();
        prof_.router += t1 - tp;
        tp = t1;
        // the experts' rows in blocks of 64, handed out one block at a time, the busiest experts' blocks first: a
        // block's work is its expert's tokens times its rows, and the chunk's picks fall unevenly over the experts.
        // Each half of an expert's rows is a NUMA node's list: the arena keeps the half in that node's memory, and a
        // node's threads take its blocks first.
        std::vector<int> busy(used);
        std::stable_sort(busy.begin(), busy.end(),
                         [&](int a, int b) { return etok[(size_t) a].size() > etok[(size_t) b].size(); });
        constexpr int64_t kRows = 64;
        hf_.resize((size_t) np * F);
        const size_t gr = nv_row(E), dr = nv_row(F);
        const int64_t Fh = F / 2, Eh = E / 2;               // the halves (F and E are multiples of 64)
        const Arena* A = arena_on_ ? &arena_[(size_t) l] : nullptr;
        const int64_t nb_gu = (Fh + kRows - 1) / kRows, n_gu = (int64_t) busy.size() * nb_gu;
        std::atomic<int64_t> in_work{0};                    // the threads' nanoseconds inside their items
        par_numa(n_gu, n_gu, [&](int nd, int64_t i) {
            const auto ti = std::chrono::steady_clock::now();
            const int e = busy[(size_t) (i / nb_gu)];
            const int64_t r0 = nd * Fh + (i % nb_gu) * kRows, r1 = std::min((nd + 1) * Fh, r0 + kRows);
            const size_t o = A ? ((size_t) e * Fh + (size_t) (r0 - nd * Fh)) * gr : ((size_t) e * F + (size_t) r0) * gr;
            const uint8_t* g0 = (A ? A->g[nd] : L.gate_exps) + o;   // the block's first gate and up rows
            const uint8_t* u0 = (A ? A->u[nd] : L.up_exps) + o;
            const std::vector<int>& tk = etok[(size_t) e];
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t* grow = g0 + (size_t) (r - r0) * gr;
                const uint8_t* urow = u0 + (size_t) (r - r0) * gr;
                for (size_t c = 0; c < tk.size(); c += 8) {
                    const int nt = (int) std::min<size_t>(8, tk.size() - c);
                    const Nvfp4Act* a[8];
                    for (int j = 0; j < nt; ++j) a[j] = &actx_[(size_t) tk[c + (size_t) j]];
                    float go[8], uo[8];
                    dacan::kernels::cpu::nvfp4_dots2(grow, urow, (int) E, a, nt, go, uo);
                    for (int j = 0; j < nt; ++j)
                        hf_[(size_t) (base[(size_t) e] + (int) c + j) * F + r] =
                            swigluoai(go[j] * L.s_gate[e], uo[j] * L.s_up[e], g.alpha, g.limit);
                }
            }
            in_work.fetch_add((int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ti).count(),
                              std::memory_order_relaxed);
        });
        t1 = now_s();
        prof_.gu += t1 - tp;
        prof_.gu_work += in_work.exchange(0) * 1e-9;
        tp = t1;
        // the down activations
        hq_.resize((size_t) np * q8_row(F));
        if ((int) acth_.size() < np) acth_.resize((size_t) np);
        par(np, [&](int64_t b, int64_t e) {
            for (int64_t p = b; p < e; ++p) {
                g_q8_quant(&hf_[(size_t) p * F], hq_.data() + (size_t) p * q8_row(F), F);
                dacan::kernels::cpu::nvfp4_prepare(hq_.data() + (size_t) p * q8_row(F), (int) F, &acth_[(size_t) p]);
            }
        });
        yd_.resize((size_t) np * E);
        const int64_t ph = Eh / 2;                          // row pairs of a half
        const int64_t nb_d = (ph + kRows / 2 - 1) / (kRows / 2), n_d = (int64_t) busy.size() * nb_d;   // blocks of 32 pairs
        par_numa(n_d, n_d, [&](int nd, int64_t i) {
            const auto ti = std::chrono::steady_clock::now();
            const int e = busy[(size_t) (i / nb_d)];
            const int64_t p0 = nd * ph + (i % nb_d) * (kRows / 2), p1 = std::min((nd + 1) * ph, p0 + kRows / 2);
            const uint8_t* d0 = A ? A->d[nd] + ((size_t) e * Eh + (size_t) (2 * p0 - nd * Eh)) * dr
                                  : L.down_exps + ((size_t) e * E + (size_t) (2 * p0)) * dr;
            const size_t cnt = etok[(size_t) e].size();
            for (int64_t pr = p0; pr < p1; ++pr) {
                const int64_t r = 2 * pr;
                const uint8_t* r0 = d0 + (size_t) (r - 2 * p0) * dr;
                const uint8_t* r1 = r0 + dr;
                for (size_t c = 0; c < cnt; c += 8) {
                    const int nt = (int) std::min<size_t>(8, cnt - c);
                    const Nvfp4Act* a[8];
                    for (int j = 0; j < nt; ++j) a[j] = &acth_[(size_t) (base[(size_t) e] + (int) c + j)];
                    float o0[8], o1[8];
                    dacan::kernels::cpu::nvfp4_dots2(r0, r1, (int) F, a, nt, o0, o1);
                    for (int j = 0; j < nt; ++j) {
                        float* y = &yd_[(size_t) (base[(size_t) e] + (int) c + j) * E];
                        y[r] = o0[j] * L.s_down[e];
                        y[r + 1] = o1[j] * L.s_down[e];
                    }
                }
            }
            in_work.fetch_add((int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ti).count(),
                              std::memory_order_relaxed);
        });
        t1 = now_s();
        prof_.down += t1 - tp;
        prof_.down_work += in_work.exchange(0) * 1e-9;
        tp = t1;
        par((int64_t) T * E, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const int64_t t = i / E, r = i % E;
                float s = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    const int pr = pair_of[(size_t) (t * K + k)];
                    if (pr >= 0) s += wt[(size_t) (t * K + k)] * yd_[(size_t) pr * E + r];
                }
                o_[(size_t) i] += s;
            }
        });
        prof_.comb += now_s() - tp;
    }

    /// Where a forward's time went (26.10.2026, Vadim «я не вижу во что там что упирается»): waiting for the card
    /// (attention and the copy of x down), the host's copies, the router (with its top K and the activations), the
    /// experts' gate/up and down, their sum.  A line per prompt chunk on stderr (DACAN_M3_PROF=0: none).
    struct Prof {
        double wait = 0, copy = 0, router = 0, gu = 0, down = 0, comb = 0;
        double gu_work = 0, down_work = 0;               // the threads' seconds inside gate/up and down items
        double gpu = 0, enq = 0;                         // the attention part's own time on the card, its enqueueing
        double cached = 0;                               // the picks the cards ran (the expert cache)
        double g_qkv = 0, g_keys = 0, g_att = 0;         // its parts: q/k/v projections, the keys stored (rope, index), attention
    } prof_, dec_;
    double dec_all_ = 0.0;
    int dec_n_ = 0;
    const bool prof_on_ = [] {
        const char* v = std::getenv("DACAN_M3_PROF");
        return !(v && v[0] == '0');
    }();
    /// the NUMA arena of one MoE layer (build_arena): [node] the halves of every expert's gate / up rows (X x F/2 rows)
    /// and down rows (X x E/2 rows), each half in its node's memory
    struct Arena {
        uint8_t* g[2] = {nullptr, nullptr};
        uint8_t* u[2] = {nullptr, nullptr};
        uint8_t* d[2] = {nullptr, nullptr};
    };
    std::vector<Arena> arena_;
    bool arena_on_ = false;
    /// the routed experts cached on the cards (build_cache): [layer][expert] the slot in its card's pool, -1 not cached
    std::vector<int32_t> cslot_;
    bool cache_on_ = false;
    size_t cache_blob_ = 0;
    /// set by forward_gpu around moe() for a few tokens: a layer's picks of cached experts, handed to its card
    struct CachedPick {
        int t, slot, e;
        float w;
    };
    std::function<void(const std::vector<CachedPick>&)> gpu_hook_;

    /// the layer-major prompt path (26.10.2026, Vadim «Ищи узкие места почему нет нагрузки», «дожимай движок»): a run
    /// of up to lm_tokens_ prompt tokens goes layer by layer - the attention and the shared expert in sub-chunks of
    /// chunk_, then the routed experts of the whole run on the layer's card, each expert's NVFP4 blob streamed once from
    /// the pinned arena over PCIe (or read from the card's expert cache), dequantized to FP16 and multiplied on the
    /// tensor cores.  The 512-token chunks of the CPU path read every expert of a layer for 512 tokens and kept the cards
    /// at 18 %.  DACAN_M3_LM=1 on, DACAN_M3_LM_TOKENS (8192) the run, DACAN_M3_LM_MIN_T (2048) the shortest one.
    const bool lm_on_ = [] {
        const char* v = std::getenv("DACAN_M3_LM");
        return v && v[0] == '1';
    }();
    const int lm_tokens_ = [] {
        const char* v = std::getenv("DACAN_M3_LM_TOKENS");
        return v && std::atoi(v) >= 64 ? std::atoi(v) : 8192;
    }();
    const int lm_min_t_ = [] {
        const char* v = std::getenv("DACAN_M3_LM_MIN_T");
        return v && std::atoi(v) > 0 ? std::atoi(v) : 2048;
    }();
    bool lm_ready_ = false;
    bool arena_pinned_ = false;
    std::vector<int32_t> lm_sel_h_, lm_rows_h_;          // the run's picks on the host, and the rows sorted by expert
    std::vector<float> lm_wt_h_, lm_rw_h_;
    std::vector<int> lm_posq_, lm_posk_, lm_posi_, lm_pos1_;
    /// where a run's time went: the host waiting for a layer's picks, its enqueueing; the experts streamed / cached
    struct LmProf {
        double wait = 0, enq = 0;
        int64_t streamed = 0, theirs = 0, cached = 0;   // theirs: of the streamed, the other card's (NVLink)
        // DACAN_M3_LM_PROF=1: the sub-chunks' parts on the card, each waited for (slower, a look at where the time goes)
        double qkv = 0, keys = 0, att = 0, out = 0, ffn = 0;
    } lprof_;
    bool lm_peer_ = false;
    bool lm_borrowed_ = false;
    const bool lm_detail_ = [] {
        const char* v = std::getenv("DACAN_M3_LM_PROF");
        return v && v[0] == '1';
    }();

public:
    /// DACAN_M3_ROUTES=<file>: the times each layer's experts were chosen, u64 [n_layer][n_expert], rewritten after every
    /// request (26.10.2026: how unevenly the model picks its experts - what a VRAM cache of the busiest ones would hold)
    void save_routes() const {
        if (!routes_path_ || routes_.empty()) return;
        if (FILE* f = std::fopen(routes_path_, "wb")) {
            std::fwrite(routes_.data(), sizeof(uint64_t), routes_.size(), f);
            std::fclose(f);
        }
    }

private:
    const char* routes_path_ = std::getenv("DACAN_M3_ROUTES");
    std::vector<uint64_t> routes_;

    const Model& m_;
    const Geo& g_;
    int64_t ctx_;
    int chunk_;
    int64_t n_past_ = 0;
    double last_beat_ = 0.0;
    int cur_T_ = 0;                                      // the tokens of the forward running now (the heartbeat's chunk)
    Prefetcher pf_;
    std::vector<float> kc_, vc_, rope_cos_, rope_sin_;
    bool msa_ = false;                                   // MSA on (prepare_msa)
    std::vector<std::vector<uint8_t>> idxq8_, idxk8_;    // the indexer's weights as Q8_0 rows, a layer each
    std::vector<float> ikc_, iq_, ik_;                   // the CPU path's index keys [layer][ctx][idx_dim]; a chunk's q / k
    std::vector<int32_t> sel_;                           // the CPU path's selected blocks [T][idx_heads][idx_topk]
    std::vector<float> x_, xn_, q_, k_, v_, att_, o_, gt_, ut_, hf_, yd_;
    std::vector<uint8_t> xq_, hq_;
    std::vector<Nvfp4Act> actx_, acth_;
};

/// One request's sampling: the keys serve/server.py's sampling_keys() writes after `GEN <max_new>`.  No temperature =
/// greedy.  The sampled path keeps at most 64 candidates (top_k 0 or above 64 = 64), as the qwen4exp path does.
struct Sampling {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
    int penalty_last_n = 64;
    uint64_t seed = 0;
    bool set(const std::string& k, const std::string& v) {
        try {
            if (k == "temperature") temperature = std::stof(v);
            else if (k == "top_p") top_p = std::stof(v);
            else if (k == "top_k") top_k = std::stoi(v);
            else if (k == "min_p") min_p = std::stof(v);
            else if (k == "penalty_repeat") penalty_repeat = std::stof(v);
            else if (k == "penalty_freq") penalty_freq = std::stof(v);
            else if (k == "penalty_present") penalty_present = std::stof(v);
            else if (k == "penalty_last_n") penalty_last_n = std::stoi(v);
            else if (k == "seed") seed = std::stoull(v);
            // pcie_frac / spec_min_p (setup's calibration) mean nothing on this path: accepted, ignored
        } catch (...) {
            return false;
        }
        return true;
    }
};

/// The next token from `logits` (modified in place by the penalties) given the recent tokens.
int32_t sample(std::vector<float>& logits, const Sampling& s, const std::vector<int32_t>& recent, std::mt19937_64& rng) {
    if (s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f) {
        std::vector<std::pair<int32_t, int>> cnt;
        const size_t from = recent.size() > (size_t) std::max(0, s.penalty_last_n) ? recent.size() - (size_t) s.penalty_last_n : 0;
        for (size_t i = from; i < recent.size(); ++i) {
            auto it = std::find_if(cnt.begin(), cnt.end(), [&](const auto& c) { return c.first == recent[i]; });
            if (it == cnt.end()) cnt.emplace_back(recent[i], 1);
            else ++it->second;
        }
        for (const auto& c : cnt) {   // llama.cpp's order: repeat (divide / multiply by sign), then frequency and presence
            float& l = logits[(size_t) c.first];
            l = l > 0 ? l / s.penalty_repeat : l * s.penalty_repeat;
            l -= (float) c.second * s.penalty_freq + s.penalty_present;
        }
    }
    if (s.temperature <= 0.0f) return (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
    const int k = s.top_k >= 1 && s.top_k <= 64 ? s.top_k : 64;
    std::vector<int32_t> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) { return logits[(size_t) a] > logits[(size_t) b]; });
    idx.resize((size_t) k);
    std::vector<double> p((size_t) k);
    const double mx = logits[(size_t) idx[0]];
    double z = 0.0;
    for (int i = 0; i < k; ++i) z += p[(size_t) i] = std::exp(((double) logits[(size_t) idx[(size_t) i]] - mx) / s.temperature);
    for (auto& v : p) v /= z;
    int n = k;
    if (s.min_p > 0.0f)
        while (n > 1 && p[(size_t) (n - 1)] < s.min_p * p[0]) --n;
    if (s.top_p < 1.0f) {
        double c = 0.0;
        for (int i = 0; i < n; ++i)
            if ((c += p[(size_t) i]) >= s.top_p) {
                n = i + 1;
                break;
            }
    }
    double tot = 0.0;
    for (int i = 0; i < n; ++i) tot += p[(size_t) i];
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (int i = 0; i < n; ++i)
        if ((r -= p[(size_t) i]) <= 0.0) return idx[(size_t) i];
    return idx[(size_t) (n - 1)];
}

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back((int32_t) std::stol(s.substr(i, j - i)));
        i = j + 1;
    }
    return out;
}

struct Inbox {   // shared with the detached stdin reader, which may outlive serve() by a moment at exit
    std::atomic<bool> stop{false};
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
};

/// --serve: the engine protocol, as serve/server.py speaks it (DacanEngine).  After loading: `READY <ctx> stop`.
/// Then one request per stdin line, `GEN <max_new> [key=value ...] <id,id,...>`, answered with `RESUME <n>` (that many
/// prompt tokens kept from the previous request's K/V: the longest common start, at least one token read again), a
/// `PP <position> <prompt tokens> <ms> <tok/s>` per prompt chunk, `T <id>` per generated token and
/// `DONE <generated> <prompt tokens> <prompt ms> <decode ms> <stop|length|cancel> 0 0 <reused>`; `ERR <why>` instead
/// when it cannot run.  `STOP` ends the running request at its next chunk or token; `QUIT` (or the end of stdin) ends
/// the process.  stdin is read on its own thread with read(2), so STOP arrives mid-request (and, as generate.cpp
/// notes, a getline on std::cin would hold stdin's lock and hang glibc's exit).
int serve(Engine& eng, const Geo& g, int64_t ctx, int chunk) {
    auto in = std::make_shared<Inbox>();
    std::atomic<bool>& stop_req = in->stop;
    std::thread([in] {
        std::string buf, l;
        char part[4096];
        for (;;) {
            size_t nl;
            while ((nl = buf.find('\n')) != std::string::npos) {
                l.assign(buf, 0, nl);
                buf.erase(0, nl + 1);
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") {
                    in->stop.store(true);
                    continue;
                }
                std::lock_guard<std::mutex> lk(in->mu);
                in->lines.push_back(l);
                in->cv.notify_one();
            }
#if defined(_WIN32)
            const int n = _read(0, part, (unsigned) sizeof part);
#else
            const ssize_t n = ::read(0, part, sizeof part);
            if (n < 0 && errno == EINTR) continue;
#endif
            if (n <= 0) break;
            buf.append(part, (size_t) n);
        }
        std::lock_guard<std::mutex> lk(in->mu);
        in->eof = true;
        in->cv.notify_one();
    }).detach();
    auto next_line = [&](std::string& out) {
        std::unique_lock<std::mutex> lk(in->mu);
        in->cv.wait(lk, [&] { return !in->lines.empty() || in->eof; });
        if (in->lines.empty()) return false;
        out = std::move(in->lines.front());
        in->lines.pop_front();
        return true;
    };
    // the facts the server keeps from the engine (DacanEngine.info: /metrics "engine", the web page's Monitor and
    // About) in the qwen4exp path's names: the version, the context, the K/V cache (F32, all on the cards or in RAM on
    // the CPU path), no experts in VRAM (they stay on the CPU), no drafts, the pool.  26.10.2026: without them the
    // page lost its engine facts when the service moved to MiniMax (Vadim 01:4x «Где мой весь интерфейс то»).
    std::printf("INFO arch=minimax_m3 layers=%lld experts=%lld context=%lld kv=%s kv_resident=0 expert_slots=0 "
                "expert_cache_mib=0 spec=0 mtp_max=0 lookup=0 vram_free_mib=%lld cvec=0 pool_workers=%d chunk=%d "
                "experts_on=cpu msa=%d engine=" DACAN_VERSION "\n",
                (long long) g.n_layer, (long long) g.n_expert, (long long) ctx, eng.kv_name().c_str(),
                (long long) eng.vram_free_mib(), g_pool ? g_pool->size() : 1, chunk, eng.msa() ? 1 : 0);
    std::printf("READY %lld stop\n", (long long) ctx);
    std::fflush(stdout);
    std::vector<int32_t> session;                     // the tokens whose K/V the engine holds, positions 0 ..
    std::vector<float> logits;
    std::string line;
    while (next_line(line)) {
        if (line == "QUIT") break;
        if (line.rfind("VRAM", 0) == 0) {
            std::printf("ERR VRAM: the minimax_m3 path keeps no expert cache in VRAM yet\n");
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        stop_req.store(false);
        std::vector<std::string> f;
        for (size_t i = 0; i < line.size();) {
            const size_t j = std::min(line.find(' ', i), line.size());
            if (j > i) f.push_back(line.substr(i, j - i));
            i = j + 1;
        }
        Sampling s;
        bool bad = f.size() < 3;
        long long max_new = 0;
        if (!bad) {
            try {
                max_new = std::stoll(f[1]);
            } catch (...) {
                bad = true;
            }
        }
        for (size_t i = 2; !bad && i + 1 < f.size(); ++i) {
            const size_t eq = f[i].find('=');
            bad = eq == std::string::npos || !s.set(f[i].substr(0, eq), f[i].substr(eq + 1));
        }
        std::vector<int32_t> ids;
        if (!bad) {
            try {
                ids = parse_ids(f.back());
            } catch (...) {
                bad = true;
            }
        }
        if (bad || max_new < 1 || ids.empty()) {
            std::printf("ERR bad request\n");
            std::fflush(stdout);
            continue;
        }
        if (std::any_of(ids.begin(), ids.end(), [&](int32_t t) { return t < 0 || t >= g.n_vocab; })) {
            std::printf("ERR a token id is outside the vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        if ((long long) ids.size() + max_new + 8 > ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%lld)\n", ids.size(), max_new, (long long) ctx);
            std::fflush(stdout);
            continue;
        }
        size_t keep = 0;                               // the longest common start, one token short of the prompt
        while (keep < session.size() && keep + 1 < ids.size() && session[keep] == ids[keep]) ++keep;
        session.resize(keep);
        eng.reset((int64_t) keep);
        if (keep) std::printf("RESUME %zu\n", keep);
        const double t0 = now_s();
        const char* finish = "length";
        eng.req_total = (int64_t) ids.size();           // the heartbeat says how far the prompt read is (INFO busy)
        // the prompt in the pieces the engine takes at once: a chunk, or a whole layer-major run on the cards (26.10.2026:
        // pieces of a chunk never let a run start - the prompt stayed on the CPU's experts)
        for (size_t at = keep; at < ids.size();) {
            const size_t n = eng.prompt_step(ids.size() - at);
            const double c0 = now_s();
            eng.run(std::vector<int32_t>(ids.begin() + (long) at, ids.begin() + (long) (at + n)), logits, nullptr);
            session.insert(session.end(), ids.begin() + (long) at, ids.begin() + (long) (at + n));
            at += n;
            std::printf("PP %zu %zu %.1f %.1f\n", at, ids.size(), (now_s() - c0) * 1e3, (at - keep) / (now_s() - t0));
            std::fflush(stdout);
            if (stop_req.load()) {
                finish = "cancel";
                break;
            }
        }
        eng.req_total = 0;
        const double prompt_ms = (now_s() - t0) * 1e3;
        const double t1 = now_s();
        long long gen = 0;
        std::mt19937_64 rng(s.seed ? s.seed : (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count());
        if (std::strcmp(finish, "cancel") != 0) {
            for (;;) {
                const int32_t next = sample(logits, s, session, rng);
                std::printf("T %d\n", next);
                std::fflush(stdout);
                ++gen;
                if (next == g.eos) {
                    finish = "stop";
                    break;
                }
                if (gen >= max_new) break;
                if (stop_req.load()) {
                    finish = "cancel";
                    break;
                }
                eng.run({next}, logits, nullptr);
                session.push_back(next);
            }
        }
        std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu\n", gen, ids.size(), prompt_ms, (now_s() - t1) * 1e3, finish, keep);
        std::fflush(stdout);
        std::fprintf(stderr, "dacan (minimax_m3): request: prompt %zu (kept %zu) in %.1f s, %lld generated in %.1f s, %s\n",
                     ids.size(), keep, prompt_ms / 1e3, gen, now_s() - t1, finish);
        eng.save_routes();
    }
    return 0;
}

void print_top(const std::vector<float>& logits, int n) {
    std::vector<int> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(), [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
    const float mx = logits[(size_t) idx[0]];
    double z = 0.0;
    for (float v : logits) z += std::exp((double) v - mx);
    for (int i = 0; i < n; ++i)
        std::fprintf(stderr, "   %6d %.4f (logit %.3f)\n", idx[(size_t) i],
                     std::exp((double) logits[(size_t) idx[(size_t) i]] - mx) / z, logits[(size_t) idx[(size_t) i]]);
}

}  // namespace

std::string dacan::m3::gguf_architecture(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "";
    char magic[4] = {0, 0, 0, 0};
    const size_t got = std::fread(magic, 1, 4, f);
    std::fclose(f);
    if (got != 4 || std::memcmp(magic, "GGUF", 4) != 0) return "";
    try {
        dacan::GgufFile g(path);
        const auto* a = g.get("general.architecture");
        return a ? a->s : "";
    } catch (...) {
        return "";
    }
}

int dacan::m3::run(int argc, char** argv) {
    std::string model_path, ids_s, dump_path, kv;
    int n_gen = 1, threads = 0, chunk = 64, top = 8;
    int64_t ctx = 4096, vram_reserve_mib = 700, layers = 0;
    bool verbose = false, serve_mode = false, cpu_only = false, dense_attn = false, ignore_eos = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) die("%s needs a value", a.c_str());
            return argv[++i];
        };
        if (a == "--native" || a == "--model") model_path = val();
        else if (a == "--serve") serve_mode = true;
        else if (a == "--threads") threads = std::stoi(val());
        else if (a == "--max-context" || a == "--ctx") ctx = std::stoll(val());
        else if (a == "--chunk") chunk = std::max(1, std::stoi(val()));
        else if (a == "--vram-reserve-mib") vram_reserve_mib = std::max<int64_t>(0, std::stoll(val()));
        else if (a == "--kv") kv = val();   // the K/V cache on the cards: f32 | fp16 | int8 | k8v4 | q4_0
        else if (a == "--dense-attn") dense_attn = true;   // MSA off: every query attends to all its keys (a check)
        else if (a == "--layers") layers = std::max<int64_t>(0, std::stoll(val()));   // the first N layers only (a check)
        else if (a == "--ids") ids_s = val();
        else if (a == "--n") n_gen = std::stoi(val());
        else if (a == "--dump") dump_path = val();
        else if (a == "--top") top = std::stoi(val());
        else if (a == "--verbose") verbose = true;
        else if (a == "--cpu") cpu_only = true;   // the CPU path even with a CUDA card (the oracle of the GPU path)
        else if (a == "--ignore-eos") ignore_eos = true;   // --n tokens even past the end of the answer (a speed check)
        else {   // an option of the qwen4exp path (the web chat's --kv, --threads-smt, a config's tuning): said, skipped
            const bool takes_value = i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0;
            std::fprintf(stderr, "dacan (minimax_m3): %s%s%s means nothing on this path, skipped\n", a.c_str(),
                         takes_value ? " " : "", takes_value ? argv[i + 1] : "");
            if (takes_value) ++i;
        }
    }
    if (model_path.empty() || (ids_s.empty() && !serve_mode))
        die("usage: dacan --native <shard of a minimax_m3 GGUF> (--serve | --ids 1,2,3 [--n N] [--dump f]) [--max-context C] "
            "[--threads T] [--chunk N]");
    if (!dacan::kernels::cpu::nvfp4_avx512_ok()) die("this path needs AVX-512 VNNI (the NVFP4 expert rows)");
    ggml_cpu_init();
    g_q8_dot = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot;
    g_q8_quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    g_q8_deq = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
    ForPool pool(threads > 0 ? threads : (int) std::max<size_t>(1, dacan::kernels::cpu::physical_cores(false).size()));
    g_pool = &pool;

    double t0 = now_s();
    Model m(model_path);
    const Geo& g = m.geo;
    std::fprintf(stderr, "dacan (minimax_m3): %lld layers, embd %lld, heads %lld/%lld x %lld (rope %lld, base %g), dense %lld x %lld, "
                 "experts %lld top %lld x %lld (scale %g), shared %lld, vocab %lld, eps %g, swiglu %g/%g, context %lld\n",
                 (long long) g.n_layer, (long long) g.n_embd, (long long) g.n_head, (long long) g.n_head_kv,
                 (long long) g.head_dim, (long long) g.n_rot, g.rope_base, (long long) g.n_dense, (long long) g.n_ff,
                 (long long) g.n_expert, (long long) g.n_used, (long long) g.n_ff_exp, g.exp_scale, (long long) g.n_ff_shexp,
                 (long long) g.n_vocab, g.eps, g.alpha, g.limit, (long long) ctx);
    m.warm_dense();
    Engine eng(m, ctx, chunk);
    eng.verbose = verbose;
    eng.heartbeat = serve_mode;
    eng.vram_reserve = (size_t) vram_reserve_mib << 20;
    eng.dense_attn = dense_attn;
    eng.layers_limit = layers;
    eng.prepare_msa();
    std::fprintf(stderr, "dacan (minimax_m3): attention %s\n", eng.msa() ? "MSA (blocks of 128, 16 a query: the model's own sparse attention)"
                                                                         : g.msa ? "dense (--dense-attn)" : "dense (no indexer in the GGUF)");
#if defined(DACAN_M3_CUDA)
    if (!kv.empty() && !eng.set_kv(kv))
        std::fprintf(stderr, "dacan (minimax_m3): --kv %s is not one of f32, fp16, int8, k8v4, q4_0 - int8\n", kv.c_str());
#endif
#if defined(DACAN_M3_CUDA)
    if (!cpu_only && !eng.init_gpu()) std::fprintf(stderr, "dacan (minimax_m3): no CUDA card - the CPU path\n");
#else
    (void) cpu_only;
#endif
    if (layers == 0) eng.build_arena();                  // the experts in their NUMA nodes' memory (--layers: none read)
    if (layers == 0) eng.build_cache();                  // the busiest experts on the cards (DACAN_M3_CACHE_PROFILE)
    eng.lm_init();                                       // the layer-major prompt path (DACAN_M3_LM=1)
    if (serve_mode) return serve(eng, g, eng.context(), chunk);   // the context the cards hold (READY, INFO)

    std::vector<int32_t> ids = parse_ids(ids_s);
    std::vector<float> logits, dump;
    if (!dump_path.empty()) dump.assign((size_t) (g.n_layer * g.n_embd), 0.0f);
    double t1 = now_s();
    eng.run(ids, logits, dump_path.empty() ? nullptr : &dump);
    double t2 = now_s();
    std::fprintf(stderr, "dacan (minimax_m3): prompt %zu tokens in %.2f s (%.2f t/s); next token:\n", ids.size(), t2 - t1,
                 ids.size() / (t2 - t1));
    print_top(logits, top);
    if (!dump_path.empty()) {
        FILE* f = std::fopen(dump_path.c_str(), "wb");
        if (!f) die("cannot write %s", dump_path.c_str());
        std::fwrite(dump.data(), sizeof(float), dump.size(), f);
        std::fwrite(logits.data(), sizeof(float), logits.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "dacan (minimax_m3): dump %s (%lld x %lld hidden + %lld logits)\n", dump_path.c_str(),
                     (long long) g.n_layer, (long long) g.n_embd, (long long) g.n_vocab);
    }
    std::printf("T");
    double tg = now_s();
    int produced = 0;
    for (int i = 0; i < n_gen; ++i) {
        const int32_t next = (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
        std::printf(" %d", next);
        std::fflush(stdout);
        ++produced;
        if ((next == g.eos && !ignore_eos) || i + 1 == n_gen) break;
        eng.run({next}, logits, nullptr);
    }
    std::printf("\n");
    const double te = now_s();
    std::fprintf(stderr, "dacan (minimax_m3): %d generated in %.2f s (%.2f t/s); total %.1f s\n", produced, te - tg,
                 produced > 1 ? (produced - 1) / (te - tg) : 0.0, te - t0);
    return 0;
}
