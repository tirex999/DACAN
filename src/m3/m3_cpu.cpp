// src/m3/m3_cpu.cpp - DACAN (25.10.2026): MiniMax-M3 (the `minimax_m3` GGUF of tools/m31_convert.py) on the CPU.
//
// The first path of DACAN's minimax_m3 support, and the oracle the GPU path is checked against.  Every step is the
// reference's (tools/m31_etalon.py: torch float32 from the original safetensors, which answers the chat-format
// "capital of France" with 'Paris' at 1.0000) on the GGUF's own formats: Q8_0 attention, dense layers, shared expert
// and head (ggml-cpu's dots, the activations quantized to Q8_0 as llama.cpp's CPU backend does), NVFP4 routed
// experts (DACAN's AVX-512 rows, nvfp4_avx512.cpp) times their per-expert `.scale` (1 / weight_global_scale),
// F32 norms and router.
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
//   dacan-m3 --model <any shard> --ids 1,2,3 [--n 16] [--ctx 4096] [--threads 48] [--chunk 64] [--dump file]
//       prompt ids -> greedy tokens, the top-8 of every step on stderr; --dump writes the last prompt token's hidden
//       state after every layer (n_layer x n_embd f32) and the logits (n_vocab f32) - tools/m3_compare.py checks
//       them against the reference's dump
#include "dacan/artifact/gguf_reader.hpp"
#include "dacan/artifact/gguf_split.hpp"
#include "dacan/kernels/cpu/nvfp4_avx512.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace {

using dacan::kernels::cpu::Nvfp4Act;

[[noreturn]] void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "dacan-m3: ");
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

/// madvise(MADV_WILLNEED) on a file-backed range: the kernel reads it ahead in big asynchronous requests instead of
/// one 4 KiB fault at a time (the model lives on NFS: 60 MB/s by faults, 25.10).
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
            die("%s: general.architecture is '%s', this program runs 'minimax_m3'", path.c_str(), arch ? arch->s.c_str() : "?");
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
        if (g.n_rot % 2 || g.n_rot > g.head_dim || g.n_head % g.n_head_kv || g.n_embd % 64 || g.n_ff_exp % 64)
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

    /// Reads every tensor but the routed experts once, so the first tokens do not page them in one 4 KiB fault at
    /// a time (the model lives on NFS); the experts page in as they are routed to.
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
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t i = 0; i < (int64_t) piece.size(); ++i) {
            const volatile uint8_t* p = piece[(size_t) i].first;
            for (uint64_t o = 0; o < piece[(size_t) i].second; o += 4096) (void) p[o];
        }
        std::fprintf(stderr, "dacan-m3: %.1f GB of non-expert weights read in %.1f s\n", bytes / 1e9, now_s() - t0);
    }

    /// The bytes of layer l's routed experts (gate, up, down): whole tensors, or one expert's slices.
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
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n_out; ++r) {
        const uint8_t* w = W + (size_t) r * rb;
        for (int t = 0; t < T; ++t) {
            float s = 0.0f;
            g_q8_dot((int) n_in, &s, 0, w, 0, xq + (size_t) t * rb, 0, 1);
            y[(size_t) t * n_out + r] = s;
        }
    }
}

void quant_rows(const float* x, int64_t n, int T, uint8_t* xq) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) g_q8_quant(x + (size_t) t * n, xq + (size_t) t * q8_row(n), n);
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
        const int64_t KD = g_.n_head_kv * g_.head_dim;
        kc_.assign((size_t) (g_.n_layer * ctx_ * KD), 0.0f);
        vc_.assign((size_t) (g_.n_layer * ctx_ * KD), 0.0f);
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

    int64_t n_past() const { return n_past_; }
    void reset(int64_t n = 0) { n_past_ = n; }

    /// Runs `ids` (appended at n_past) through the model in chunks; logits of the last one into `logits`.
    /// `dump` (optional): the last token's hidden state after every layer.
    void run(const std::vector<int32_t>& ids, std::vector<float>& logits, std::vector<float>* dump) {
        for (size_t s = 0; s < ids.size(); s += (size_t) chunk_) {
            const int T = (int) std::min<size_t>((size_t) chunk_, ids.size() - s);
            const bool last = s + (size_t) T == ids.size();
            forward(ids.data() + s, T, last ? &logits : nullptr, last ? dump : nullptr);
        }
    }

private:
    void forward(const int32_t* ids, int T, std::vector<float>* logits, std::vector<float>* dump) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv;
        const int64_t QD = NH * HD, KD = NKV * HD;
        if (n_past_ + T > ctx_) die("context full: %lld + %d > %lld", (long long) n_past_, T, (long long) ctx_);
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
#pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t) rms_norm(&x_[(size_t) t * E], L.attn_norm, E, g.eps, &xn_[(size_t) t * E]);
            quant_rows(xn_.data(), E, T, xq_.data());
            gemv_q8(L.wq, E, QD, xq_.data(), T, q_.data());
            gemv_q8(L.wk, E, KD, xq_.data(), T, k_.data());
            gemv_q8(L.wv, E, KD, xq_.data(), T, v_.data());
            const int64_t half = g.n_rot / 2;
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < (int64_t) T * (NH + NKV); ++i) {
                const int t = (int) (i / (NH + NKV));
                const int64_t h = i % (NH + NKV);
                float* vec = h < NH ? &q_[(size_t) (t * QD + h * HD)] : &k_[(size_t) (t * KD + (h - NH) * HD)];
                float tmp[512];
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
            float* kc = &kc_[(size_t) (l * ctx_ * KD)];
            float* vc = &vc_[(size_t) (l * ctx_ * KD)];
            for (int t = 0; t < T; ++t) {
                std::memcpy(kc + (size_t) ((n_past_ + t) * KD), &k_[(size_t) (t * KD)], (size_t) KD * sizeof(float));
                std::memcpy(vc + (size_t) ((n_past_ + t) * KD), &v_[(size_t) (t * KD)], (size_t) KD * sizeof(float));
            }
            const float scale = 1.0f / std::sqrt((float) HD);
            const int64_t grp = NH / NKV;
#pragma omp parallel
            {
                std::vector<float> sc((size_t) (n_past_ + T));
#pragma omp for schedule(dynamic, 4)
                for (int64_t i = 0; i < (int64_t) T * NH; ++i) {
                    const int t = (int) (i / NH);
                    const int64_t h = i % NH, kvh = h / grp;
                    const int64_t p = n_past_ + t;
                    const float* qv = &q_[(size_t) (t * QD + h * HD)];
                    float mx = -INFINITY;
                    for (int64_t j = 0; j <= p; ++j) {
                        const float* kv = kc + (size_t) (j * KD + kvh * HD);
                        float d = 0.0f;
                        for (int64_t e = 0; e < HD; ++e) d += qv[e] * kv[e];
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
                        for (int64_t e = 0; e < HD; ++e) out[e] += w * vv[e];
                    }
                }
            }
            quant_rows(att_.data(), QD, T, xq_.data());
            gemv_q8(L.wo, QD, E, xq_.data(), T, o_.data());
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < (int64_t) T * E; ++i) x_[(size_t) i] += o_[(size_t) i];
            // ---- feed-forward
#pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t) rms_norm(&x_[(size_t) t * E], L.ffn_norm, E, g.eps, &xn_[(size_t) t * E]);
            quant_rows(xn_.data(), E, T, xq_.data());
            mlp_q8(L, T);                                   // o_ = dense MLP / shared expert
            if (L.moe) moe(L, l, T);                        // o_ += routed experts
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < (int64_t) T * E; ++i) x_[(size_t) i] += o_[(size_t) i];
            if (dump) std::copy(&x_[(size_t) (T - 1) * E], &x_[(size_t) T * E], dump->begin() + (size_t) (l * E));
            if (verbose) {
                double d = 0.0;
                for (int64_t i = 0; i < E; ++i) d += (double) x_[(size_t) ((T - 1) * E + i)] * x_[(size_t) ((T - 1) * E + i)];
                std::fprintf(stderr, "dacan-m3: layer %2lld |h| %.4g, %.2f s\n", (long long) l, std::sqrt(d), now_s() - t_layer);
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
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t) T * F; ++i) gt_[(size_t) i] = swigluoai(gt_[(size_t) i], ut_[(size_t) i], g.alpha, g.limit);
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
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t) T * X; ++i) {
            const int t = (int) (i / X);
            const int64_t e = i % X;
            const float* w = L.router + (size_t) (e * E);
            const float* xv = &xn_[(size_t) t * E];
            double d = 0.0;
            for (int64_t j = 0; j < E; ++j) d += (double) w[j] * xv[j];
            logit[(size_t) i] = (float) d;
        }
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
#pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) dacan::kernels::cpu::nvfp4_prepare(xq_.data() + (size_t) t * q8_row(E), (int) E, &actx_[(size_t) t]);
        hf_.resize((size_t) np * F);
        const size_t gr = nv_row(E), dr = nv_row(F);
        const int64_t n1 = (int64_t) used.size() * F;
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n1; ++i) {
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
        // the down activations
        hq_.resize((size_t) np * q8_row(F));
        if ((int) acth_.size() < np) acth_.resize((size_t) np);
#pragma omp parallel for schedule(static)
        for (int p = 0; p < np; ++p) {
            g_q8_quant(&hf_[(size_t) p * F], hq_.data() + (size_t) p * q8_row(F), F);
            dacan::kernels::cpu::nvfp4_prepare(hq_.data() + (size_t) p * q8_row(F), (int) F, &acth_[(size_t) p]);
        }
        yd_.resize((size_t) np * E);
        const int64_t n2 = (int64_t) used.size() * (E / 2);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n2; ++i) {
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
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t) T * E; ++i) {
            const int t = (int) (i / E);
            const int64_t r = i % E;
            float s = 0.0f;
            for (int64_t k = 0; k < K; ++k) s += wt[(size_t) (t * K + k)] * yd_[(size_t) pair_of[(size_t) (t * K + k)] * E + r];
            o_[(size_t) i] += s;
        }
    }

public:
    bool verbose = false;

private:
    static constexpr int kWholeLayerTokens = 64;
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

void print_top(const std::vector<float>& logits, int n) {
    std::vector<int> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(), [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
    const float mx = logits[(size_t) idx[0]];
    double z = 0.0;
    for (float v : logits) z += std::exp((double) v - mx);
    for (int i = 0; i < n; ++i)
        std::fprintf(stderr, "   %6d %.4f (logit %.3f)\n", idx[(size_t) i], std::exp((double) logits[(size_t) idx[(size_t) i]] - mx) / z,
                     logits[(size_t) idx[(size_t) i]]);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, ids_s, dump_path;
    int n_gen = 1, threads = 0, chunk = 64, top = 8;
    int64_t ctx = 4096;
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) die("%s needs a value", a.c_str());
            return argv[++i];
        };
        if (a == "--model") model_path = val();
        else if (a == "--ids") ids_s = val();
        else if (a == "--n") n_gen = std::stoi(val());
        else if (a == "--ctx") ctx = std::stoll(val());
        else if (a == "--threads") threads = std::stoi(val());
        else if (a == "--chunk") chunk = std::stoi(val());
        else if (a == "--dump") dump_path = val();
        else if (a == "--top") top = std::stoi(val());
        else if (a == "--verbose") verbose = true;
        else die("unknown argument %s", a.c_str());
    }
    if (model_path.empty() || ids_s.empty()) die("usage: dacan-m3 --model <shard> --ids 1,2,3 [--n N] [--ctx C] [--threads T] [--dump f]");
    if (!dacan::kernels::cpu::nvfp4_avx512_ok()) die("this path needs AVX-512 VNNI (the NVFP4 expert rows)");
    if (threads > 0) omp_set_num_threads(threads);
    ggml_cpu_init();
    g_q8_dot = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot;
    g_q8_quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    g_q8_deq = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;

    double t0 = now_s();
    Model m(model_path);
    const Geo& g = m.geo;
    std::fprintf(stderr, "dacan-m3: %lld layers, embd %lld, heads %lld/%lld x %lld (rope %lld, base %g), dense %lld x %lld, "
                 "experts %lld top %lld x %lld (scale %g), shared %lld, vocab %lld, eps %g, swiglu %g/%g; %d threads\n",
                 (long long) g.n_layer, (long long) g.n_embd, (long long) g.n_head, (long long) g.n_head_kv,
                 (long long) g.head_dim, (long long) g.n_rot, g.rope_base, (long long) g.n_dense, (long long) g.n_ff,
                 (long long) g.n_expert, (long long) g.n_used, (long long) g.n_ff_exp, g.exp_scale, (long long) g.n_ff_shexp,
                 (long long) g.n_vocab, g.eps, g.alpha, g.limit, omp_get_max_threads());
    m.warm_dense();
    Engine eng(m, ctx, chunk);
    eng.verbose = verbose;
    std::vector<int32_t> ids = parse_ids(ids_s);
    std::vector<float> logits, dump;
    if (!dump_path.empty()) dump.assign((size_t) (g.n_layer * g.n_embd), 0.0f);
    double t1 = now_s();
    eng.run(ids, logits, dump_path.empty() ? nullptr : &dump);
    double t2 = now_s();
    std::fprintf(stderr, "dacan-m3: prompt %zu tokens in %.2f s (%.2f t/s); next token:\n", ids.size(), t2 - t1, ids.size() / (t2 - t1));
    print_top(logits, top);
    if (!dump_path.empty()) {
        FILE* f = std::fopen(dump_path.c_str(), "wb");
        if (!f) die("cannot write %s", dump_path.c_str());
        std::fwrite(dump.data(), sizeof(float), dump.size(), f);
        std::fwrite(logits.data(), sizeof(float), logits.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "dacan-m3: dump %s (%lld x %lld hidden + %lld logits)\n", dump_path.c_str(), (long long) g.n_layer,
                     (long long) g.n_embd, (long long) g.n_vocab);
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
    std::fprintf(stderr, "dacan-m3: %d generated in %.2f s (%.2f t/s); total %.1f s\n", produced, te - tg,
                 produced > 1 ? (produced - 1) / (te - tg) : 0.0, te - t0);
    return 0;
}
