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

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeNvfp4 = 40;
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
        const std::vector<int> cores = dacan::kernels::cpu::physical_cores(false);
        const bool pin = (int) cores.size() >= n_;
        if (pin) dacan::kernels::cpu::pin_current_thread(cores[0]);
        for (int i = 1; i < n_; ++i)
            th_.emplace_back([this, i, pin, core = pin ? cores[(size_t) i] : -1] {
                if (pin) dacan::kernels::cpu::pin_current_thread(core);
                worker(i);
            });
        std::fprintf(stderr, "dacan (minimax_m3): %d threads%s\n", n_, pin ? ", one per physical core" : " (not pinned: more than the physical cores)");
    }
    ~ForPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return n_; }
    /// f(begin, end) over [0, n) split into one contiguous range per thread; returns when every range is done.
    void for_range(int64_t n, const std::function<void(int64_t, int64_t)>& f) {
        if (n <= 0) return;
        if (n_ == 1 || n == 1) {
            f(0, n);
            return;
        }
        job_ = &f;
        items_ = n;
        pending_.store(n_ - 1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);   // a worker between its check and its wait cannot miss the call
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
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
        const int64_t b = items_ * id / n_, e = items_ * (id + 1) / n_;
        if (b < e) (*job_)(b, e);
    }
    void worker(int id) {
        uint64_t seen = 0;
        for (;;) {
            for (int spin = 0;; ++spin) {
                if (gen_.load(std::memory_order_acquire) != seen) break;
                if (spin < 20000) {
                    pause();
                    continue;
                }
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_.load(std::memory_order_acquire) != seen; });
                break;
            }
            seen = gen_.load(std::memory_order_acquire);
            if (quit_) return;
            part(id);
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }
    int n_;
    std::vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> pending_{0};
    const std::function<void(int64_t, int64_t)>* job_ = nullptr;
    int64_t items_ = 0;
    std::atomic<bool> quit_{false};
    std::mutex mu_;
    std::condition_variable cv_;
};

ForPool* g_pool = nullptr;
void par(int64_t n, const std::function<void(int64_t, int64_t)>& f) { g_pool->for_range(n, f); }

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
    int64_t bos = -1, eos = -1;
};

struct Layer {
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const uint8_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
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
        if (const auto* v = gg_.meta().get("tokenizer.ggml.bos_token_id")) g.bos = (int64_t) v->num();
        if (const auto* v = gg_.meta().get("tokenizer.ggml.eos_token_id")) g.eos = (int64_t) v->num();
        if (num("expert_gating_func") != 2) die("expert_gating_func is not sigmoid (2)");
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

    /// Runs `ids` (appended at n_past) through the model in chunks; logits of the last one into `logits`.
    /// `dump` (optional): the last token's hidden state after every layer.
    void run(const std::vector<int32_t>& ids, std::vector<float>& logits, std::vector<float>* dump) {
        for (size_t s = 0; s < ids.size(); s += (size_t) chunk_) {
            const int T = (int) std::min<size_t>((size_t) chunk_, ids.size() - s);
            const bool last = s + (size_t) T == ids.size();
#if defined(DACAN_M3_CUDA)
            if (!gdev_.empty()) {
                forward_gpu(ids.data() + s, T, last ? &logits : nullptr, last ? dump : nullptr);
                continue;
            }
#endif
            forward(ids.data() + s, T, last ? &logits : nullptr, last ? dump : nullptr);
        }
    }

    bool verbose = false;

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
        // bytes per layer, to split the layers over the cards in order; the head goes on the last card
        std::vector<size_t> lb((size_t) g.n_layer);
        size_t total = 0;
        for (int64_t l = 0; l < g.n_layer; ++l) {
            const Layer& L = m_.layers[(size_t) l];
            lb[(size_t) l] = q8b(E, QD) * 2 + q8b(E, KD) * 2 + q8b(E, L.ff) * 2 + q8b(L.ff, E) + (size_t) ctx_ * KD * 8;
            total += lb[(size_t) l];
        }
        total += q8b(E, g.n_vocab);
        gdev_.resize((size_t) n_dev);
        size_t acc = 0;
        gl_.resize((size_t) g.n_layer);
        for (int64_t l = 0; l < g.n_layer; ++l) {
            gl_[(size_t) l].dev = (int) std::min<size_t>((size_t) n_dev - 1, acc * (size_t) n_dev / total);
            acc += lb[(size_t) l];
        }
        const int TM = chunk_;
        for (int d = 0; d < n_dev; ++d) {
            GDev& D = gdev_[(size_t) d];
            D.id = d;
            gpu_check(cudaSetDevice(d), "cudaSetDevice");
            gpu_check(cudaStreamCreateWithFlags(&D.s, cudaStreamNonBlocking), "cudaStreamCreate");
            gpu_check(cudaEventCreateWithFlags(&D.ev, cudaEventDisableTiming), "cudaEventCreate");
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
            gpu_check(cudaHostAlloc((void**) &D.h_xn, (size_t) TM * E * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc");
            gpu_check(cudaHostAlloc((void**) &D.h_o, (size_t) TM * E * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc");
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
            W.kc = dalloc<float>((size_t) ctx_ * KD);
            W.vc = dalloc<float>((size_t) ctx_ * KD);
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

private:
    static constexpr int kWholeLayerTokens = 64;

#if defined(DACAN_M3_CUDA)
    struct GDev {
        int id = 0;
        cudaStream_t s = nullptr;
        cudaEvent_t ev = nullptr;
        float *x = nullptr, *xn = nullptr, *o = nullptr, *o2 = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
        float *att = nullptr, *gt = nullptr, *ut = nullptr;
        uint8_t* q81 = nullptr;
        int *posq = nullptr, *posk = nullptr;
        float *h_xn = nullptr, *h_o = nullptr;   // pinned: the normalised x to the CPU's experts, their sum back
    };
    struct GLayer {
        int dev = 0;
        void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *gate = nullptr, *up = nullptr, *down = nullptr;
        float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        float *kc = nullptr, *vc = nullptr;     // [ctx][n_kv * head_dim]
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

    void forward_gpu(const int32_t* ids, int T, std::vector<float>* logits, std::vector<float>* dump) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv;
        const int64_t QD = NH * HD, KD = NKV * HD;
        if (n_past_ + T > ctx_) die("context full: %lld + %d > %lld", (long long) n_past_, T, (long long) ctx_);
        x_.assign((size_t) T * E, 0.0f);
        for (int t = 0; t < T; ++t) {
            const int32_t id = ids[t];
            if (id < 0 || id >= g.n_vocab) die("token id %d outside the vocabulary", id);
            g_q8_deq(m_.token_embd + (size_t) id * q8_row(E), x_.data() + (size_t) t * E, E);
        }
        std::vector<int> posq((size_t) (T * NH)), posk((size_t) (T * NKV));
        for (int64_t r = 0; r < T * NH; ++r) posq[(size_t) r] = (int) (n_past_ + r / NH);
        for (int64_t r = 0; r < T * NKV; ++r) posk[(size_t) r] = (int) (n_past_ + r / NKV);
        for (GDev& D : gdev_) {
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            gpu_check(cudaMemcpyAsync(D.posq, posq.data(), posq.size() * sizeof(int), cudaMemcpyHostToDevice, D.s), "pos");
            gpu_check(cudaMemcpyAsync(D.posk, posk.data(), posk.size() * sizeof(int), cudaMemcpyHostToDevice, D.s), "pos");
        }
        int cur = gl_[0].dev;
        gpu_check(cudaSetDevice(gdev_[(size_t) cur].id), "cudaSetDevice");
        gpu_check(cudaMemcpyAsync(gdev_[(size_t) cur].x, x_.data(), (size_t) T * E * 4, cudaMemcpyHostToDevice, gdev_[(size_t) cur].s), "x");
        const bool fused = dacan::kernels::native_norm_rope_usable((int) HD, (int) g.n_rot);
        const float scale = 1.0f / std::sqrt((float) HD);
        double t_layer = now_s();
        for (int64_t l = 0; l < g.n_layer; ++l) {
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
            gpu_check(cudaMemcpyAsync(D.xn, D.x, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
            dacan::kernels::rms_norm_weighted(D.xn, W.attn_norm, T, E, g.eps, s);
            mmvq(W.wq, D.xn, D.q, E, QD, T, D.q81, s);
            mmvq(W.wk, D.xn, D.k, E, KD, T, D.q81, s);
            mmvq(W.wv, D.xn, D.v, E, KD, T, D.q81, s);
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
            gpu_check(cudaMemcpyAsync(W.kc + (size_t) (n_past_ * KD), D.k, (size_t) T * KD * 4, cudaMemcpyDeviceToDevice, s), "kc");
            gpu_check(cudaMemcpyAsync(W.vc + (size_t) (n_past_ * KD), D.v, (size_t) T * KD * 4, cudaMemcpyDeviceToDevice, s), "vc");
            if (!dacan::m3::gpu_attention(D.q, W.kc, W.vc, D.att, T, (int) NH, (int) NKV, (int) HD, n_past_, scale, s))
                die("the GPU attention takes head_dim 128");
            mmvq(W.wo, D.att, D.o, QD, E, T, D.q81, s);
            dacan::kernels::add_inplace(D.x, D.o, T * E, s);
            // ---- feed-forward: the routed experts on the CPU while the card runs the shared expert / dense MLP
            gpu_check(cudaMemcpyAsync(D.xn, D.x, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
            dacan::kernels::rms_norm_weighted(D.xn, W.ffn_norm, T, E, g.eps, s);
            if (L.moe) {
                gpu_check(cudaMemcpyAsync(D.h_xn, D.xn, (size_t) T * E * 4, cudaMemcpyDeviceToHost, s), "xn down");
                gpu_check(cudaEventRecord(D.ev, s), "event");
            }
            mmvq(W.gate, D.xn, D.gt, E, L.ff, T, D.q81, s);
            mmvq(W.up, D.xn, D.ut, E, L.ff, T, D.q81, s);
            dacan::m3::gpu_swigluoai(D.gt, D.ut, D.gt, (int64_t) T * L.ff, g.alpha, g.limit, s);
            mmvq(W.down, D.gt, D.o, L.ff, E, T, D.q81, s);
            dacan::kernels::add_inplace(D.x, D.o, T * E, s);
            if (L.moe) {
                gpu_check(cudaEventSynchronize(D.ev), "event sync");
                xn_.assign(D.h_xn, D.h_xn + (size_t) T * E);
                xq_.resize((size_t) T * q8_row(E));
                quant_rows(xn_.data(), E, T, xq_.data());
                o_.assign((size_t) T * E, 0.0f);
                moe(L, l, T);
                std::memcpy(D.h_o, o_.data(), (size_t) T * E * 4);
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
        if (!logits) {
            gpu_check(cudaStreamSynchronize(D.s), "sync");
            return;
        }
        if (&D != &gdev_.back()) die("the head is on the last card, the last layer is not");
        gpu_check(cudaMemcpyAsync(D.xn, D.x + (size_t) (T - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, D.s), "x last");
        dacan::kernels::rms_norm_weighted(D.xn, out_norm_, 1, E, g.eps, D.s);
        mmvq(out_w_, D.xn, d_logits_, E, g.n_vocab, 1, D.q81, D.s);
        logits->resize((size_t) g.n_vocab);
        gpu_check(cudaMemcpyAsync(logits->data(), d_logits_, (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost, D.s), "logits");
        gpu_check(cudaStreamSynchronize(D.s), "sync");
    }

    std::vector<GDev> gdev_;
    std::vector<GLayer> gl_;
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
        for (int64_t l = 0; l < g.n_layer; ++l) {
            const Layer& L = m_.layers[(size_t) l];
            // a long chunk routes to nearly every expert: read the next layers' whole expert tensors ahead
            if (T >= kWholeLayerTokens)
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
            const int64_t half = g.n_rot / 2;
            par((int64_t) T * (NH + NKV), [&](int64_t b, int64_t e) {
                float tmp[512];
                for (int64_t i = b; i < e; ++i) {
                    const int64_t t = i / (NH + NKV), h = i % (NH + NKV);
                    float* vec = h < NH ? &q_[(size_t) (t * QD + h * HD)] : &k_[(size_t) (t * KD + (h - NH) * HD)];
                    rms_norm(vec, h < NH ? L.q_norm : L.k_norm, HD, g.eps, tmp);
                    const int64_t p = n_past_ + t;
                    const float* c = &rope_cos_[(size_t) (p * half)];
                    const float* s = &rope_sin_[(size_t) (p * half)];
                    for (int64_t j = 0; j < half; ++j) {
                        const float x1 = tmp[j], x2 = tmp[j + half];
                        vec[j] = x1 * c[j] - x2 * s[j];
                        vec[j + half] = x2 * c[j] + x1 * s[j];
                    }
                    for (int64_t j = g.n_rot; j < HD; ++j) vec[j] = tmp[j];
                }
            });
            float* kc = &kc_[(size_t) (l * ctx_ * KD)];
            float* vc = &vc_[(size_t) (l * ctx_ * KD)];
            for (int t = 0; t < T; ++t) {
                std::memcpy(kc + (size_t) ((n_past_ + t) * KD), &k_[(size_t) (t * KD)], (size_t) KD * sizeof(float));
                std::memcpy(vc + (size_t) ((n_past_ + t) * KD), &v_[(size_t) (t * KD)], (size_t) KD * sizeof(float));
            }
            const float scale = 1.0f / std::sqrt((float) HD);
            const int64_t grp = NH / NKV;
            par((int64_t) T * NH, [&](int64_t b, int64_t e) {
                std::vector<float> sc((size_t) (n_past_ + T));
                for (int64_t i = b; i < e; ++i) {
                    const int64_t t = i / NH, h = i % NH, kvh = h / grp;
                    const int64_t p = n_past_ + t;
                    const float* qv = &q_[(size_t) (t * QD + h * HD)];
                    float mx = -INFINITY;
                    for (int64_t j = 0; j <= p; ++j) {
                        const float* kv = kc + (size_t) (j * KD + kvh * HD);
                        float d = 0.0f;
                        for (int64_t c = 0; c < HD; ++c) d += qv[c] * kv[c];
                        sc[(size_t) j] = d * scale;
                        mx = std::max(mx, sc[(size_t) j]);
                    }
                    double sum = 0.0;
                    for (int64_t j = 0; j <= p; ++j) {
                        sc[(size_t) j] = std::exp(sc[(size_t) j] - mx);
                        sum += sc[(size_t) j];
                    }
                    float* out = &att_[(size_t) (t * QD + h * HD)];
                    std::fill(out, out + HD, 0.0f);
                    const float inv = (float) (1.0 / sum);
                    for (int64_t j = 0; j <= p; ++j) {
                        const float w = sc[(size_t) j] * inv;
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
        // router: sigmoid(W x); the top K of sigmoid + bias; weights = the chosen sigmoids renormalised x scale
        std::vector<float> logit((size_t) (T * X));
        par((int64_t) T * X, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const int64_t t = i / X, x = i % X;
                const float* w = L.router + (size_t) (x * E);
                const float* xv = &xn_[(size_t) (t * E)];
                double d = 0.0;
                for (int64_t j = 0; j < E; ++j) d += (double) w[j] * xv[j];
                logit[(size_t) i] = (float) d;
            }
        });
        std::vector<int32_t> sel((size_t) (T * K));
        std::vector<float> wt((size_t) (T * K));
        std::vector<int> order((size_t) X);
        for (int t = 0; t < T; ++t) {
            std::vector<float> sg((size_t) X), key((size_t) X);
            for (int64_t e = 0; e < X; ++e) {
                sg[(size_t) e] = 1.0f / (1.0f + std::exp(-logit[(size_t) (t * X + e)]));
                key[(size_t) e] = sg[(size_t) e] + L.bias[e];
            }
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + K, order.end(),
                              [&](int a, int b) { return key[(size_t) a] > key[(size_t) b] || (key[(size_t) a] == key[(size_t) b] && a < b); });
            double s = 0.0;
            for (int64_t k = 0; k < K; ++k) s += sg[(size_t) order[(size_t) k]];
            for (int64_t k = 0; k < K; ++k) {
                sel[(size_t) (t * K + k)] = order[(size_t) k];
                wt[(size_t) (t * K + k)] = (float) (sg[(size_t) order[(size_t) k]] / s) * g.exp_scale;
            }
        }
        // the tokens of every chosen expert; pair p = (expert, slot) owns act/down buffers
        std::vector<std::vector<int>> etok((size_t) X);
        std::vector<int> pair_of((size_t) (T * K));
        for (int t = 0; t < T; ++t)
            for (int64_t k = 0; k < K; ++k) etok[(size_t) sel[(size_t) (t * K + k)]].push_back(t);
        std::vector<int> used, base((size_t) X, -1);
        int np = 0;
        for (int64_t e = 0; e < X; ++e)
            if (!etok[(size_t) e].empty()) {
                used.push_back((int) e);
                base[(size_t) e] = np;
                np += (int) etok[(size_t) e].size();
            }
        if (T < kWholeLayerTokens) {   // the chosen experts' bytes, asked for at once (whole layers were asked ahead otherwise)
            std::vector<std::pair<const void*, size_t>> r;
            for (int e : used) m_.expert_ranges(l, e, r);
            for (const auto& x : r) willneed(x.first, x.second);
        }
        {
            std::vector<int> fill((size_t) X, 0);
            for (int t = 0; t < T; ++t)
                for (int64_t k = 0; k < K; ++k) {
                    const int e = sel[(size_t) (t * K + k)];
                    pair_of[(size_t) (t * K + k)] = base[(size_t) e] + fill[(size_t) e]++;
                }
        }
        // the activations, prepared once per token for the gate/up rows
        if ((int) actx_.size() < T) actx_.resize((size_t) T);
        par(T, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; ++t)
                dacan::kernels::cpu::nvfp4_prepare(xq_.data() + (size_t) t * q8_row(E), (int) E, &actx_[(size_t) t]);
        });
        hf_.resize((size_t) np * F);
        const size_t gr = nv_row(E), dr = nv_row(F);
        par((int64_t) used.size() * F, [&](int64_t b, int64_t e_) {
            for (int64_t i = b; i < e_; ++i) {
                const int e = used[(size_t) (i / F)];
                const int64_t r = i % F;
                const uint8_t* grow = L.gate_exps + (size_t) (e * F + r) * gr;
                const uint8_t* urow = L.up_exps + (size_t) (e * F + r) * gr;
                const std::vector<int>& tk = etok[(size_t) e];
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
        });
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
        par((int64_t) used.size() * (E / 2), [&](int64_t b, int64_t e_) {
            for (int64_t i = b; i < e_; ++i) {
                const int e = used[(size_t) (i / (E / 2))];
                const int64_t r = 2 * (i % (E / 2));
                const uint8_t* r0 = L.down_exps + (size_t) (e * E + r) * dr;
                const uint8_t* r1 = r0 + dr;
                const size_t cnt = etok[(size_t) e].size();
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
        });
        par((int64_t) T * E, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const int64_t t = i / E, r = i % E;
                float s = 0.0f;
                for (int64_t k = 0; k < K; ++k) s += wt[(size_t) (t * K + k)] * yd_[(size_t) pair_of[(size_t) (t * K + k)] * E + r];
                o_[(size_t) i] += s;
            }
        });
    }

    const Model& m_;
    const Geo& g_;
    int64_t ctx_;
    int chunk_;
    int64_t n_past_ = 0;
    Prefetcher pf_;
    std::vector<float> kc_, vc_, rope_cos_, rope_sin_;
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
    std::printf("INFO arch=minimax_m3 layers=%lld experts=%lld\n", (long long) g.n_layer, (long long) g.n_expert);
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
        for (size_t at = keep; at < ids.size(); at += (size_t) chunk) {
            const size_t n = std::min((size_t) chunk, ids.size() - at);
            const double c0 = now_s();
            eng.run(std::vector<int32_t>(ids.begin() + (long) at, ids.begin() + (long) (at + n)), logits, nullptr);
            session.insert(session.end(), ids.begin() + (long) at, ids.begin() + (long) (at + n));
            std::printf("PP %zu %zu %.1f %.1f\n", at + n, ids.size(), (now_s() - c0) * 1e3, (at + n - keep) / (now_s() - t0));
            std::fflush(stdout);
            if (stop_req.load()) {
                finish = "cancel";
                break;
            }
        }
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
    std::string model_path, ids_s, dump_path;
    int n_gen = 1, threads = 0, chunk = 64, top = 8;
    int64_t ctx = 4096;
    bool verbose = false, serve_mode = false, cpu_only = false;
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
        else if (a == "--ids") ids_s = val();
        else if (a == "--n") n_gen = std::stoi(val());
        else if (a == "--dump") dump_path = val();
        else if (a == "--top") top = std::stoi(val());
        else if (a == "--verbose") verbose = true;
        else if (a == "--cpu") cpu_only = true;   // the CPU path even with a CUDA card (the oracle of the GPU path)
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
#if defined(DACAN_M3_CUDA)
    if (!cpu_only && !eng.init_gpu()) std::fprintf(stderr, "dacan (minimax_m3): no CUDA card - the CPU path\n");
#else
    (void) cpu_only;
#endif
    if (serve_mode) return serve(eng, g, ctx, chunk);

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
        if (next == g.eos || i + 1 == n_gen) break;
        eng.run({next}, logits, nullptr);
    }
    std::printf("\n");
    const double te = now_s();
    std::fprintf(stderr, "dacan (minimax_m3): %d generated in %.2f s (%.2f t/s); total %.1f s\n", produced, te - tg,
                 produced > 1 ? (produced - 1) / (te - tg) : 0.0, te - t0);
    return 0;
}
