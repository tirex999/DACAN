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
#include "dacan/kernels/cpu/expert_layout.hpp"
#include "dacan/kernels/cpu/nvfp4_avx512.hpp"
#include "dacan/kernels/cpu/pool.hpp"
#include "dacan/spec/draft_policy.hpp"
#include "dacan/spec/suffix_drafter.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cctype>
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
#include <map>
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

// Selected once at startup. A null fallback means the multi-token AVX-512 kernel.
ggml_vec_dot_t g_nvfp4_fallback = nullptr;

class ExpertActivations {
public:
    void reset(const uint8_t* q8, int n, size_t count) {
        q8_ = q8;
        width_ = n;
        stride_ = q8_row(n);
        if (!g_nvfp4_fallback && prepared_.size() < count) prepared_.resize(count);
    }

    void prepare(size_t i) {
        if (!g_nvfp4_fallback)
            dacan::kernels::cpu::nvfp4_prepare(q8_ + i * stride_, width_, &prepared_[i]);
    }

    // Both projections use the same token mapping: routed token indices for gate/up,
    // contiguous expert-local indices for the two adjacent down rows.
    template<class RowIndex>
    void dots2(const uint8_t* w0, const uint8_t* w1, int nt, RowIndex index, float* o0, float* o1) const {
        if (g_nvfp4_fallback) {
            for (int j = 0; j < nt; ++j) {
                const uint8_t* x = q8_ + index(j) * stride_;
                g_nvfp4_fallback(width_, &o0[j], 0, w0, 0, x, 0, 1);
                g_nvfp4_fallback(width_, &o1[j], 0, w1, 0, x, 0, 1);
            }
        } else {
            const Nvfp4Act* a[8];
            for (int j = 0; j < nt; ++j) a[j] = &prepared_[index(j)];
            dacan::kernels::cpu::nvfp4_dots2(w0, w1, width_, a, nt, o0, o1);
        }
    }

private:
    const uint8_t* q8_ = nullptr;
    int width_ = 0;
    size_t stride_ = 0;
    std::vector<Nvfp4Act> prepared_;
};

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
        // 27.10.2026: the CPU of the first thread for the wide calls only (a core's second hardware thread, idle while
        // a decode step runs narrow) - the Launcher's; a thread started by the caller inherits the caller's one CPU
        spare_cpu_ = pin && n_ > n_phys ? cores[(size_t) n_phys] : -1;
        // 27.10.2026 03:3x: that CPU is thread 0's core's second hardware thread - the launcher shared the core with the
        // caller (the experts, the spin on the cards) and queued a layer's ~55 launches in ~300 us, the cards waiting
        // on it.  It takes the last physical core of its own now: the narrow calls run on one core fewer (the experts
        // are bound by the memory more than by the cores), that core's thread takes the wide calls only.
        // DACAN_M3_LAUNCHER_CORE=0 (or DACAN_M3_LAUNCHER=0): the second hardware thread as before
        {
            const char* lc = std::getenv("DACAN_M3_LAUNCHER_CORE");
            const char* lv = std::getenv("DACAN_M3_LAUNCHER");
            if (spare_cpu_ >= 0 && n_phys > 2 && !(lc && lc[0] == '0') && !(lv && lv[0] == '0')) {
                n_core_ = n_phys - 1;
                width_ = n_core_;
                spare_cpu_ = cores[(size_t) (n_phys - 1)];
            }
        }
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
    /// a CPU no narrow call uses (the first wide-only thread's), -1: none
    int spare_cpu() const { return spare_cpu_; }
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
        // 27.10.2026: the one on the Launcher's CPU sleeps at once after a wide call (spinning, it would share that CPU
        // with the launcher through the first decode steps after a prompt)
        const long my_spin = spare_cpu_ >= 0 && id == n_core_ ? 0L : spin_max;
        std::atomic<uint64_t>& gen = second ? gen_wide_ : gen_;
        std::condition_variable& cv = second ? cv_wide_ : cv_;
        uint64_t seen = 0;
        for (;;) {
            for (long spin = 0;; ++spin) {
                if (gen.load(std::memory_order_acquire) != seen) break;
                if (spin < my_spin) {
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
    int spare_cpu_ = -1;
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

/// One host thread that runs jobs in order (27.10.2026, Vadim «постарайся выжать максимум по скорости»): forward_pipe's
/// queueing of the cards' work - a layer's cached picks, the add of its experts and the next layers' fronts - went on
/// the pool's thread 0 inside the experts' gate/up, and with 765 cached experts (kv_resize) it took 220-260 us a layer
/// (12.7-14.7 ms a token of launches) while the other threads' blocks were done sooner: the gate/up's threads in work
/// 59 %.  Here it runs beside the pool; the poster waits for it (idle()) before its own CUDA calls.  It spins a while
/// for the next job (a layer's comes every ~0.5 ms), then sleeps.
class Launcher {
public:
    /// `cpu`: the CPU it runs on (a thread started by the pool's caller inherits that one CPU - 27.10 02:3x the first
    /// build ran its jobs in the caller's time slices, 2.9 t/s)
    explicit Launcher(int cpu) : th_([this, cpu] {
        if (cpu >= 0) dacan::kernels::cpu::pin_current_thread(cpu);
        loop();
    }) {}
    ~Launcher() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_one();
        th_.join();
    }
    void post(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(std::move(f));
            posted_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_one();
    }
    /// every job posted so far done
    void idle() {
        const uint64_t want = posted_.load(std::memory_order_acquire);
        while (done_.load(std::memory_order_acquire) < want) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
    }

private:
    void loop() {
        for (;;) {
            std::function<void()> f;
            for (long spin = 0;; ++spin) {
                {
                    std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
                    if (lk.owns_lock() && !q_.empty()) {
                        f = std::move(q_.front());
                        q_.pop_front();
                        break;
                    }
                    if (lk.owns_lock() && quit_) return;
                }
                if (spin < 200000) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                    continue;
                }
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
                if (q_.empty()) return;
                f = std::move(q_.front());
                q_.pop_front();
                break;
            }
            f();
            done_.fetch_add(1, std::memory_order_release);
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> q_;
    std::atomic<uint64_t> posted_{0}, done_{0};
    bool quit_ = false;
    std::thread th_;   // last: it starts once the members it uses exist
};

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
/// `first` (optional): run by the calling thread (thread 0) before it takes items - the others take them meanwhile
/// (forward_pipe: the card's next work queued while the experts run); with no items it runs alone.
void par_numa(int64_t n0, int64_t n1, const std::function<void(int, int64_t)>& f, const std::function<void()>* first = nullptr) {
    if (n0 + n1 <= 0) {
        if (first) (*first)();
        return;
    }
    std::atomic<int64_t> next[2];
    next[0].store(0, std::memory_order_relaxed);
    next[1].store(0, std::memory_order_relaxed);
    const int64_t n[2] = {n0, n1};
    par(g_pool->width(), [&](int64_t b, int64_t) {
        if (b == 0 && first) (*first)();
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
bool g_avx512 = false;  // set after parsing the CPU policy, before starting the pool
/// 26.10.2026: [p, p + n) read with 64-byte loads and folded together (Engine::bench_experts' memory ceiling)
__attribute__((target("avx512f"))) uint64_t read_stream_avx512(const uint8_t* p, size_t n) {
    __m512i acc = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 256 <= n; i += 256) {
        acc = _mm512_xor_si512(acc, _mm512_loadu_si512((const void*) (p + i)));
        acc = _mm512_xor_si512(acc, _mm512_loadu_si512((const void*) (p + i + 64)));
        acc = _mm512_xor_si512(acc, _mm512_loadu_si512((const void*) (p + i + 128)));
        acc = _mm512_xor_si512(acc, _mm512_loadu_si512((const void*) (p + i + 192)));
    }
    for (; i + 64 <= n; i += 64) acc = _mm512_xor_si512(acc, _mm512_loadu_si512((const void*) (p + i)));
    alignas(64) uint64_t v[8];
    _mm512_store_si512((void*) v, acc);
    return v[0] ^ v[1] ^ v[2] ^ v[3] ^ v[4] ^ v[5] ^ v[6] ^ v[7];
}
#endif
inline uint64_t read_stream(const uint8_t* p, size_t n) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (g_avx512) return read_stream_avx512(p, n);
#endif
    uint64_t v = 0;
    for (size_t i = 0; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        v ^= w;
    }
    return v;
}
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
                ds_commit_run();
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
                ds_commit_run();
                continue;
            }
#endif
            forward(at, T, last ? &logits : nullptr, last ? dump : nullptr);
        }
    }

    bool verbose = false;
    /// the request's dacan_tune dbg (Sampling::dbg): 1 forward_gpu for decode, 4 no expert from the cards' cache, 8 no
    /// cache_follow swaps, 16 the cache back to its start at the first decode step
    int dbg_ = 0;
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
    /// DACAN_M3_BENCH_EXPERTS=<rounds> (26.10.2026, Vadim «2 карты, 2 нума, нвлинк, 16 каналов озу ... еще и avx512vnni»):
    /// after the arena is built, one decode token's expert work - 4 random experts in every MoE layer, their arena rows,
    /// the decode's AVX-512 VNNI kernel, one token - timed three ways: (a) as moe() runs it, a pool dispatch for each of
    /// the router, gate/up, h, down and the sum in every layer; (b) every layer's gate/up items in one dispatch, then
    /// every layer's down items in one (the per-layer barriers out); (c) the same bytes read plainly with 64-byte loads
    /// in one dispatch (the memory's ceiling for this pattern); (b) and (c) once more on all the pool's threads.  GB/s
    /// of the expert bytes, fresh random experts every round (no cache reuse).  A line on stderr, then the service.
    void bench_experts(int rounds) {
        if (!arena_on_ || rounds <= 0) return;
        const Geo& g = g_;
        const int64_t E = g.n_embd, F = g.n_ff_exp, X = g.n_expert;
        const size_t gr = nv_row(E), dr = nv_row(F);
        const int64_t Fh = F / 2, Eh = E / 2, ph = Eh / 2;
        constexpr int64_t kRows = 64;
        const int64_t nb_gu = (Fh + kRows - 1) / kRows, nb_d = (ph + kRows / 2 - 1) / (kRows / 2);
        std::mt19937 rng(7);
        std::normal_distribution<float> nrm(0.0f, 1.0f);
        std::vector<float> xf((size_t) E), hf((size_t) F);
        for (float& v : xf) v = nrm(rng);
        for (float& v : hf) v = nrm(rng);
        std::vector<uint8_t> xq(q8_row(E)), hq(q8_row(F));
        g_q8_quant(xf.data(), xq.data(), E);
        g_q8_quant(hf.data(), hq.data(), F);
        ExpertActivations gate_act, down_act;
        gate_act.reset(xq.data(), (int) E, 1);
        down_act.reset(hq.data(), (int) F, 1);
        gate_act.prepare(0);
        down_act.prepare(0);
        const auto first_row = [](int) { return 0; };
        std::vector<int64_t> moel;
        for (int64_t l = 0; l < g.n_layer; ++l)
            if (m_.layers[(size_t) l].moe) moel.push_back(l);
        constexpr int KE = 4;
        const int64_t nl = (int64_t) moel.size(), npick = nl * KE;
        std::vector<int> pe((size_t) npick);
        std::atomic<uint64_t> sink{0};
        auto keep = [&](float s) { sink.fetch_add(s != s ? 1u : 0u, std::memory_order_relaxed); };
        auto gu = [&](int64_t pk, int nd, int64_t blk) {             // 64 gate and up rows of a pick's node half
            const Arena& A = arena_[(size_t) moel[(size_t) (pk / KE)]];
            const int64_t r0 = blk * kRows, r1 = std::min(Fh, r0 + kRows);
            const size_t o = ((size_t) pe[(size_t) pk] * Fh + (size_t) r0) * gr;
            float s = 0.0f;
            for (int64_t r = r0; r < r1; ++r) {
                float go, uo;
                gate_act.dots2(A.g[nd] + o + (size_t) (r - r0) * gr, A.u[nd] + o + (size_t) (r - r0) * gr,
                               1, first_row, &go, &uo);
                s += go + uo;
            }
            keep(s);
        };
        auto dn = [&](int64_t pk, int nd, int64_t blk) {             // 32 pairs of down rows of a pick's node half
            const Arena& A = arena_[(size_t) moel[(size_t) (pk / KE)]];
            const int64_t q0 = blk * (kRows / 2), q1 = std::min(ph, q0 + kRows / 2);
            const uint8_t* d0 = A.d[nd] + ((size_t) pe[(size_t) pk] * Eh + (size_t) (2 * q0)) * dr;
            float s = 0.0f;
            for (int64_t q = q0; q < q1; ++q) {
                const uint8_t* rp = d0 + (size_t) (2 * (q - q0)) * dr;
                float o0, o1;
                down_act.dots2(rp, rp + dr, 1, first_row, &o0, &o1);
                s += o0 + o1;
            }
            keep(s);
        };
        auto gu_raw = [&](int64_t pk, int nd, int64_t blk) {         // the same bytes, plainly read
            const Arena& A = arena_[(size_t) moel[(size_t) (pk / KE)]];
            const int64_t r0 = blk * kRows, r1 = std::min(Fh, r0 + kRows);
            const size_t o = ((size_t) pe[(size_t) pk] * Fh + (size_t) r0) * gr, n = (size_t) (r1 - r0) * gr;
            sink.fetch_add(read_stream(A.g[nd] + o, n) ^ read_stream(A.u[nd] + o, n), std::memory_order_relaxed);
        };
        auto dn_raw = [&](int64_t pk, int nd, int64_t blk) {
            const Arena& A = arena_[(size_t) moel[(size_t) (pk / KE)]];
            const int64_t q0 = blk * (kRows / 2), q1 = std::min(ph, q0 + kRows / 2);
            const uint8_t* d0 = A.d[nd] + ((size_t) pe[(size_t) pk] * Eh + (size_t) (2 * q0)) * dr;
            sink.fetch_add(read_stream(d0, (size_t) (2 * (q1 - q0)) * dr), std::memory_order_relaxed);
        };
        const double bytes = (double) npick * (double) (2 * (size_t) F * gr + (size_t) E * dr);
        auto timed = [&](auto&& round) {
            double t = 0.0;
            for (int i = 0; i < rounds; ++i) {
                for (int& e : pe) e = (int) (rng() % (uint32_t) X);
                const double t0 = now_s();
                round();
                t += now_s() - t0;
            }
            return bytes * rounds / t / 1e9;
        };
        auto as_decode = [&] {                                       // (a)
            for (int64_t li = 0; li < nl; ++li) {
                const Layer& L = m_.layers[(size_t) moel[(size_t) li]];
                par(X, [&](int64_t b, int64_t e) {
                    float s = 0.0f;
                    for (int64_t x = b; x < e; ++x) s += dot_f32(L.router + (size_t) (x * E), xf.data(), E);
                    keep(s);
                });
                const int64_t base = li * KE;
                par_numa(KE * nb_gu, KE * nb_gu, [&](int nd, int64_t i) { gu(base + i / nb_gu, nd, i % nb_gu); });
                par(KE, [&](int64_t, int64_t) { keep(0.0f); });
                par_numa(KE * nb_d, KE * nb_d, [&](int nd, int64_t i) { dn(base + i / nb_d, nd, i % nb_d); });
                par(E, [&](int64_t, int64_t) { keep(0.0f); });
            }
        };
        auto one_dispatch = [&] {                                    // (b)
            par_numa(npick * nb_gu, npick * nb_gu, [&](int nd, int64_t i) { gu(i / nb_gu, nd, i % nb_gu); });
            par_numa(npick * nb_d, npick * nb_d, [&](int nd, int64_t i) { dn(i / nb_d, nd, i % nb_d); });
        };
        auto plain = [&] {                                           // (c)
            par_numa(npick * nb_gu, npick * nb_gu, [&](int nd, int64_t i) { gu_raw(i / nb_gu, nd, i % nb_gu); });
            par_numa(npick * nb_d, npick * nb_d, [&](int nd, int64_t i) { dn_raw(i / nb_d, nd, i % nb_d); });
        };
        // (f) the same plain read with every node's threads on the OTHER node's half first - if the arena's pages were
        // not on their nodes, local and remote would read alike
        auto plain_remote = [&] {
            std::atomic<int64_t> next[2];
            next[0].store(0);
            next[1].store(0);
            const int64_t n_gu = npick * nb_gu, n_d = npick * nb_d;
            par(g_pool->width(), [&](int64_t b, int64_t) {
                const int other = 1 - std::min(1, g_pool->node((int) b));
                for (int pass = 0; pass < 2; ++pass) {
                    const int nd = pass ? 1 - other : other;
                    for (int64_t i; (i = next[nd].fetch_add(1)) < n_gu + n_d;)
                        if (i < n_gu) gu_raw(i / nb_gu, nd, i % nb_gu);
                        else dn_raw((i - n_gu) / nb_d, nd, (i - n_gu) % nb_d);
                }
            });
        };
        g_pool->set_wide(false);
        const double a = timed(as_decode), b = timed(one_dispatch), c = timed(plain), f = timed(plain_remote);
        g_pool->set_wide(true);
        const double b2 = timed(one_dispatch), c2 = timed(plain);
        g_pool->set_wide(false);
        std::fprintf(stderr, "dacan (minimax_m3): experts bench (%d random a MoE layer, one token, %.2f GB a round, %d rounds, "
                     "%d / %d threads): as the decode runs them (5 dispatches a layer) %.0f GB/s; gate/up and down in one "
                     "dispatch each %.0f GB/s; the same bytes plainly read %.0f GB/s, from the other node %.0f GB/s; on all "
                     "threads: one dispatch %.0f, plain %.0f GB/s (%llu)\n", KE, bytes / 1e9, rounds, g_pool->width(),
                     g_pool->size(), a, b, c, f, b2, c2, (unsigned long long) sink.load());
        // (e) the whole arena read in 16 MB slices, every node's threads on their own node's slices, each slice timed on
        // its thread: a memory region interleaved over fewer channels (16 and 32 GB DIMMs mixed: a socket's top part
        // on the two big ones only) reads slower and shows as a slow tail of slices
        constexpr size_t kSlice = (size_t) 16 << 20;
        struct Sl {
            const uint8_t* p;
            size_t n;
        };
        std::vector<Sl> sl[2];
        for (int64_t l : moel) {
            const Arena& A = arena_[(size_t) l];
            for (int nd = 0; nd < 2; ++nd) {
                const size_t ngu = (size_t) X * (size_t) Fh * gr, nd_ = (size_t) X * (size_t) Eh * dr;
                for (const auto& [base, len] : {std::pair<const uint8_t*, size_t>{A.g[nd], ngu}, {A.u[nd], ngu}, {A.d[nd], nd_}})
                    for (size_t o = 0; o < len; o += kSlice) sl[nd].push_back({base + o, std::min(kSlice, len - o)});
            }
        }
        std::vector<double> gbs[2];
        gbs[0].assign(sl[0].size(), 0.0);
        gbs[1].assign(sl[1].size(), 0.0);
        const double te0 = now_s();
        {
            std::atomic<int64_t> next[2];
            next[0].store(0);
            next[1].store(0);
            par(g_pool->width(), [&](int64_t b, int64_t) {
                const int nd = std::min(1, g_pool->node((int) b));
                for (int64_t i; (i = next[nd].fetch_add(1)) < (int64_t) sl[nd].size();) {
                    const double t0 = now_s();
                    sink.fetch_add(read_stream(sl[nd][(size_t) i].p, sl[nd][(size_t) i].n), std::memory_order_relaxed);
                    gbs[nd][(size_t) i] = sl[nd][(size_t) i].n / std::max(1e-9, now_s() - t0) / 1e9;
                }
            });
        }
        const double te = now_s() - te0;
        double total = 0.0;
        for (int nd = 0; nd < 2; ++nd)
            for (const Sl& s : sl[nd]) total += (double) s.n;
        std::string hist;
        for (int nd = 0; nd < 2; ++nd) {
            std::vector<double> v = gbs[nd];
            std::sort(v.begin(), v.end());
            if (v.empty()) continue;
            const double med = v[v.size() / 2];
            size_t slow = 0;
            for (double x : v) slow += x < 0.6 * med ? 1 : 0;
            char b[200];
            std::snprintf(b, sizeof b, "%snode %d: %zu slices, a thread's GB/s p5 %.2f p25 %.2f median %.2f p75 %.2f p95 %.2f, "
                          "below 60%% of the median %zu (%.1f%%)", nd ? "; " : "", nd, v.size(), v[v.size() / 20],
                          v[v.size() / 4], med, v[3 * v.size() / 4], v[19 * v.size() / 20], slow, 100.0 * slow / v.size());
            hist += b;
        }
        std::fprintf(stderr, "dacan (minimax_m3): the arena read whole (%.1f GB in %.1f s = %.0f GB/s, every node's threads on "
                     "its own slices of 16 MB): %s\n", total / 1e9, te, total / te / 1e9, hist.c_str());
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
        if (tp_) {     // DACAN_M3_TP: the MoE layers' cached experts split over the cards by their free VRAM (the last
                       // card holds the head and DSpark), the first layers on card 0
            double fr[2] = {0.0, 0.0};
            for (int d = 0; d < 2; ++d) {
                size_t free_b = 0, tot_b = 0;
                gpu_check(cudaSetDevice(d), "cudaSetDevice");
                gpu_check(cudaMemGetInfo(&free_b, &tot_b), "cudaMemGetInfo");
                fr[d] = std::max(0.0, (double) free_b - (double) keep0 - (lm_on_ ? (double) lm_card_bytes(d) : 0.0));
            }
            int64_t nm = 0;
            for (const Layer& L : m_.layers) nm += L.moe ? 1 : 0;
            const int64_t on0 = fr[0] + fr[1] > 0 ? (int64_t) std::llround((double) nm * fr[0] / (fr[0] + fr[1])) : nm / 2;
            int64_t k = 0;
            for (int64_t l = 0; l < g.n_layer; ++l) {
                const int c = m_.layers[(size_t) l].moe && k++ < on0 ? 0 : 1;
                gl_[(size_t) l].cdev = glb_[(size_t) l].cdev = c;
            }
        }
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
            D.cgu = dalloc<float>((size_t) dacan::kernels::kIqBatch * 2 * F);   // the batch of picks (27.10)
            D.cdb = dalloc<float>((size_t) dacan::kernels::kIqBatch * E);
            D.chqb = dalloc<uint8_t>((size_t) dacan::kernels::kIqBatch * (F / 32) * 36);
            D.o3 = dalloc<float>((size_t) TS * E);
            D.cxq = dalloc<uint8_t>((size_t) TS * (E / 32) * 36);
            D.chq = dalloc<uint8_t>((size_t) (F / 32) * 36);
            size_t free_b = 0, tot_b = 0;
            gpu_check(cudaMemGetInfo(&free_b, &tot_b), "cudaMemGetInfo");
            std::vector<int64_t> layers;
            for (int64_t l = 0; l < g.n_layer; ++l)
                if (m_.layers[(size_t) l].moe && gl_[(size_t) l].cdev == D.id) layers.push_back(l);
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
            // the pool in chunks (27.10.2026, kv_resize): kCacheChunk slots each, the lent tail its own chunk
            {
                const int64_t nsl = per * (int64_t) layers.size(), nb = lend ? band : 0;
                D.sptr.assign((size_t) nsl, nullptr);
                for (int64_t s0 = 0; s0 < nsl - nb; s0 += kCacheChunk) cache_chunk_add((int) (&D - &gdev_[0]), s0, std::min(kCacheChunk, nsl - nb - s0));
                if (nb > 0) {
                    D.chunk_band = (int64_t) D.chunk.size();
                    cache_chunk_add((int) (&D - &gdev_[0]), nsl - nb, nb);
                    D.cpool = D.sptr[(size_t) (nsl - nb)];
                }
            }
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
            D.slot_key.assign(pk.size(), -1);
            for (const Pick& p : pk) {
                blob_up(D.sptr[(size_t) sl], p.l, p.e, nullptr);
                cslot_[(size_t) (p.l * X + p.e)] = (int32_t) sl;
                D.slot_key[(size_t) sl] = p.l * X + p.e;
                hit += (double) p.c;
                ++sl;
            }
            gpu_check(cudaDeviceSynchronize(), "cache");
            D.n_cslots = sl;
            D.slot_key0 = D.slot_key;
            if (lend) {
                D.band0 = sl - band;
                D.band_n = band;
                D.band_keys.clear();
                for (int64_t i = D.band0; i < sl; ++i) D.band_keys.push_back(pk[(size_t) i].l * X + pk[(size_t) i].e);
            }
            total += sl;
        }
        cache_on_ = total > 0;
        if (cache_on_) dscore_.assign((size_t) (g.n_layer * X), 0.0f);   // cache_follow's scores
        prof_cnt_ = cnt;                                 // the profile: the adaptive cache's tie-break (adapt_cache)
        prof_max_ = cnt.empty() ? 0.0 : (double) *std::max_element(cnt.begin(), cnt.end());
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
        follow_flush();                                  // cache_follow's uploads in place first (the tails' keys, cs)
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
                blob_up(D.sptr[(size_t) (D.band0 + i)], key / X, (int) (key % X), D.cs);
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

    /// serve(): a new request of `n` positions in all (the kept ones and its prompt) - the K/V arrays back to what it
    /// needs when they hold more than twice that (kv_resize), so the expert cache gets the cards back
    void kv_fit(int64_t n) {
        if (!kv_lazy_ || gdev_.empty()) return;
        if (dbg_ & 32) {                                 // dbg 32: from the least (the arrays grow through the request)
            const int64_t least = kv_round(n_past_ + 1);
            if (kv_cap_ > least) kv_resize(least);
            return;
        }
        const int64_t want = kv_round(std::max(n, kv_start_));
        if (kv_cap_ >= 2 * want) kv_resize(want);
    }
    /// serve(): a new request - its prompt's picks counted from zero (adapt_cache)
    void begin_request() {
        follow_first_ = true;                            // cache_follow: dbg 16 resets at its first decode step
        if (prof_cnt_.empty()) return;
        req_cnt_.assign((size_t) (g_.n_layer * g_.n_expert), 0);
        req_tokens_ = 0;
        adapt_done_ = false;
    }

    /// The expert cache follows the request, once, before its first decode step (26.10.2026, Vadim «может экспертов ...
    /// местами поменять»): each card's slots of each of its layers take that layer's experts the request's prompt picked
    /// most (the profile's counts break ties); a slot whose expert drops out gets the next one, copied up from the pinned
    /// arena (the two cards at once).  The profile alone kept 33.8 % of the picks on the cards; one request's top
    /// experts took 48-62 % of its picks (12:0x).
    void adapt_cache() {
        if (adapt_done_) return;
        adapt_done_ = true;
        if (!adapt_on_ || !cache_on_ || req_cnt_.empty() || req_tokens_ < adapt_min_t_) return;
        const Geo& g = g_;
        const int64_t X = g.n_expert;
        const double t0 = now_s();
        int64_t changed = 0, slots = 0;
        double before = 0.0, after = 0.0, all = 0.0;
        for (GDev& D : gdev_) {
            if (D.slot_key.empty()) continue;
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            gpu_check(cudaStreamSynchronize(D.s), "sync");            // no kernel reads the slots while they change
            std::vector<std::vector<int64_t>> by_layer((size_t) g.n_layer);
            for (int64_t i = 0; i < (int64_t) D.slot_key.size(); ++i)   // (27.10: a slot loading, empty or given away: -)
                if (D.slot_key[(size_t) i] >= 0) by_layer[(size_t) (D.slot_key[(size_t) i] / X)].push_back(i);
            for (int64_t l = 0; l < g.n_layer; ++l) {
                const std::vector<int64_t>& sl = by_layer[(size_t) l];
                if (sl.empty()) continue;
                const uint64_t* rc = &req_cnt_[(size_t) (l * X)];
                const uint64_t* pc = &prof_cnt_[(size_t) (l * X)];
                std::vector<int> ord((size_t) X);
                std::iota(ord.begin(), ord.end(), 0);
                std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return rc[a] != rc[b] ? rc[a] > rc[b] : pc[a] > pc[b]; });
                std::vector<char> want((size_t) X, 0);
                std::vector<int> add;                                  // wanted, not cached yet - in rank order
                for (size_t i = 0; i < sl.size(); ++i) {
                    want[(size_t) ord[i]] = 1;
                    if (cslot_[(size_t) (l * X + ord[i])] < 0) add.push_back(ord[i]);
                }
                for (int64_t e = 0; e < X; ++e) all += (double) rc[e];
                size_t ai = 0;
                for (int64_t s : sl) {
                    const int e_old = (int) (D.slot_key[(size_t) s] % X);
                    before += (double) rc[e_old];
                    if (want[(size_t) e_old]) continue;
                    const int e_new = add[ai++];
                    cslot_[(size_t) (l * X + e_old)] = -1;
                    cslot_[(size_t) (l * X + e_new)] = (int32_t) s;
                    D.slot_key[(size_t) s] = l * X + e_new;
                    blob_up(D.sptr[(size_t) s], l, e_new, D.cs);
                    ++changed;
                }
                for (int64_t s : sl) after += (double) rc[D.slot_key[(size_t) s] % X];
                slots += (int64_t) sl.size();
            }
            for (int64_t i = 0; i < D.band_n; ++i) D.band_keys[(size_t) i] = D.slot_key[(size_t) (D.band0 + i)];
        }
        for (GDev& D : gdev_) {
            if (D.slot_key.empty()) continue;
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            gpu_check(cudaStreamSynchronize(D.cs), "sync");
        }
        std::fprintf(stderr, "dacan (minimax_m3): the expert cache follows the request (%lld prompt tokens): %lld of %lld slots "
                     "changed in %.2f s; the cached experts hold %.1f%% -> %.1f%% of the prompt's picks\n", (long long) req_tokens_,
                     (long long) changed, (long long) slots, now_s() - t0, all > 0 ? 100.0 * before / all : 0.0,
                     all > 0 ? 100.0 * after / all : 0.0);
    }

    /// The expert cache follows the answer (27.10.2026, Vadim «постарайся выжать максимум по скорости, ты за главного»).
    /// build_cache fills the cards from the profile of earlier decodes, and adapt_cache (the prompt's picks) predicted
    /// the answer worse (26.10).  Measured 27.10 01:3x on one process: the cache is worth 24 % on a chat whose experts
    /// the profile holds (21.9 against 17.7 t/s with every pick on the CPU) and 1.5 % on an English text whose experts
    /// it does not, and Vadim's Russian chat with thinking ran 5 % of its picks on the cards (26.10 23:4x).  Neighbouring
    /// tokens share ~40 % of their experts (26.10 16:1x), so every decode pick counts into a score that halves in ~140
    /// steps, and before every decode forward (the cards idle: the last forward is done) the finished uploads are
    /// mapped, and up to kFollowPerStep slots a card whose expert scores far below the best uncached expert of its layer
    /// are unmapped and reloaded with that one from the pinned arena on the card's copy stream - mapped at a later step,
    /// once its event is done (no kernel reads a slot in between).  It changes only where an expert runs (the card's or
    /// the CPU's kernel), not which.  dbg 8: no swaps for the request; dbg 16: the cache back to build_cache's slots and
    /// the scores cleared at the request's first decode step (an A/B from the same start).
    static constexpr float kFollowDecay = 0.995f;
    static constexpr int kFollowPerStep = 2, kFollowInFlight = 8;
    /// a slot's new expert in place: its key mapped, the pool's lent tail told
    void follow_map(int di, int64_t slot, int64_t key) {   // di: the card's index in gdev_ (GDev is declared below)
        auto& D = gdev_[(size_t) di];
        cslot_[(size_t) key] = (int32_t) slot;
        D.slot_key[(size_t) slot] = key;
        if (slot >= D.band0 && slot < D.band0 + D.band_n) D.band_keys[(size_t) (slot - D.band0)] = key;
    }
    /// every upload under way waited for and mapped (before the lent tails go, a reset)
    void follow_flush() {
        if (cswap_.empty()) return;
        for (const CacheSwap& w : cswap_) {
            gpu_check(cudaSetDevice(gdev_[(size_t) w.dev].id), "cudaSetDevice");
            gpu_check(cudaEventSynchronize(w.ev), "follow sync");
            follow_map(w.dev, w.slot, w.key);
            cswap_evs_[(size_t) w.dev].push_back(w.ev);   // an event is its card's (27.10 01:5x: one of the other card - invalid handle)
            ++cswaps_;
        }
        cswap_.clear();
    }
    /// a free slot's best expert for card `di`: the highest score (the decode's, the profile's share as the tie-break)
    /// among the uncached experts of the MoE layers whose cache lives on that card, none under way
    float follow_score(int64_t k) const {
        return dscore_[(size_t) k] + (prof_max_ > 0.0 ? 0.5f * (float) ((double) prof_cnt_[(size_t) k] / prof_max_) : 0.0f);
    }
    void follow_upload(int di, int64_t slot, int64_t key) {   // the slot unmapped by the caller; its new expert on the way
        auto& D = gdev_[(size_t) di];
        const int64_t X = g_.n_expert;
        gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
        D.slot_key[(size_t) slot] = -1;
        blob_up(D.sptr[(size_t) slot], key / X, (int) (key % X), D.cs);
        cudaEvent_t ev;
        if (cswap_evs_.size() <= (size_t) di) cswap_evs_.resize(gdev_.size());
        if (cswap_evs_[(size_t) di].empty()) {
            gpu_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "event");
        } else {
            ev = cswap_evs_[(size_t) di].back();
            cswap_evs_[(size_t) di].pop_back();
        }
        gpu_check(cudaEventRecord(ev, D.cs), "event");
        cswap_.push_back({di, slot, key, ev});
    }
    bool follow_pending(int64_t k) const {
        for (const CacheSwap& w : cswap_)
            if (w.key == k) return true;
        return false;
    }
    void cache_follow() {
        if (!follow_on_ || !cache_on_ || dscore_.empty() || lm_borrowed_) return;
        const int64_t X = g_.n_expert;
        if (follow_first_) {
            follow_first_ = false;
            if (dbg_ & 16) {                             // back to build_cache's slots, scores cleared
                follow_flush();
                for (int di = 0; di < (int) gdev_.size(); ++di) {
                    auto& D = gdev_[(size_t) di];
                    if (D.slot_key0.empty()) continue;
                    gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
                    bool any = false;
                    for (int64_t s = 0; s < (int64_t) D.slot_key0.size(); ++s) {
                        if (!D.sptr[(size_t) s] || D.slot_key[(size_t) s] == D.slot_key0[(size_t) s]) continue;
                        if (D.slot_key[(size_t) s] >= 0) cslot_[(size_t) D.slot_key[(size_t) s]] = -1;
                        const int64_t k0 = D.slot_key0[(size_t) s];
                        if (cslot_[(size_t) k0] >= 0) {  // its start expert sits in another slot now: that one empties
                            const int64_t o = cslot_[(size_t) k0];
                            cslot_[(size_t) k0] = -1;
                            D.slot_key[(size_t) o] = -3;
                        }
                        blob_up(D.sptr[(size_t) s], k0 / X, (int) (k0 % X), D.cs);
                        D.slot_key[(size_t) s] = -1;
                        any = true;
                    }
                    if (any) gpu_check(cudaStreamSynchronize(D.cs), "follow reset");
                    for (int64_t s = 0; s < (int64_t) D.slot_key0.size(); ++s)
                        if (D.sptr[(size_t) s] && D.slot_key[(size_t) s] == -1) follow_map(di, s, D.slot_key0[(size_t) s]);
                }
                std::fill(dscore_.begin(), dscore_.end(), 0.0f);
            }
        }
        for (size_t i = 0; i < cswap_.size();) {          // the finished uploads mapped
            const CacheSwap w = cswap_[i];
            const cudaError_t q = cudaEventQuery(w.ev);
            if (q == cudaErrorNotReady) {
                cudaGetLastError();                      // not an error: the upload still under way
                ++i;
                continue;
            }
            gpu_check(q, "follow event");
            follow_map(w.dev, w.slot, w.key);
            cswap_evs_[(size_t) w.dev].push_back(w.ev);
            cswap_[i] = cswap_.back();
            cswap_.pop_back();
            ++cswaps_;
        }
        for (float& v : dscore_) v *= kFollowDecay;
        // the empty slots (a chunk back from the K/V cache, kv_resize) filled first: the card's best uncached experts
        for (int di = 0; di < (int) gdev_.size(); ++di) {
            auto& D = gdev_[(size_t) di];
            std::vector<int64_t> empty;
            for (int64_t s = 0; s < (int64_t) D.slot_key.size(); ++s)
                if (D.sptr[(size_t) s] && D.slot_key[(size_t) s] == -3) empty.push_back(s);
            if (empty.empty()) continue;
            std::vector<std::pair<float, int64_t>> best;
            for (int64_t l = 0; l < g_.n_layer; ++l) {
                if (!m_.layers[(size_t) l].moe || gl_[(size_t) l].cdev != di) continue;
                for (int64_t e = 0; e < X; ++e) {
                    const int64_t k = l * X + e;
                    if (cslot_[(size_t) k] < 0 && !follow_pending(k)) best.push_back({follow_score(k), k});
                }
            }
            const size_t n = std::min({empty.size(), best.size(), (size_t) kFollowFill});
            std::partial_sort(best.begin(), best.begin() + (long) n, best.end(),
                              [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) { return a.first > b.first; });
            for (size_t i = 0; i < n; ++i) follow_upload(di, empty[i], best[i].second);
        }
        if (dbg_ & 8) return;
        for (int di = 0; di < (int) gdev_.size() && (int) cswap_.size() < kFollowInFlight; ++di) {
            auto& D = gdev_[(size_t) di];
            if (D.slot_key.empty()) continue;
            // each layer of this card: its mapped slot of the lowest score, against the best uncached expert
            struct Cand {
                float gain;
                int64_t slot, key;
            };
            std::vector<int64_t> worst((size_t) g_.n_layer, -1);
            for (int64_t s = 0; s < (int64_t) D.slot_key.size(); ++s) {
                const int64_t k = D.slot_key[(size_t) s];
                if (k < 0) continue;                     // loading, empty or given away
                const int64_t l = k / X;
                if (worst[(size_t) l] < 0 || dscore_[(size_t) k] < dscore_[(size_t) D.slot_key[(size_t) worst[(size_t) l]]])
                    worst[(size_t) l] = s;
            }
            std::vector<Cand> cand;
            for (int64_t l = 0; l < g_.n_layer; ++l) {
                if (worst[(size_t) l] < 0) continue;
                int64_t best = -1;
                for (int64_t e = 0; e < X; ++e) {
                    const int64_t k = l * X + e;
                    if (cslot_[(size_t) k] >= 0 || follow_pending(k)) continue;
                    if (best < 0 || dscore_[(size_t) k] > dscore_[(size_t) best]) best = k;
                }
                if (best < 0) continue;
                const float b = dscore_[(size_t) best], w = dscore_[(size_t) D.slot_key[(size_t) worst[(size_t) l]]];
                if (b >= 2.0f && b > 2.0f * w + 1.0f) cand.push_back({b - w, worst[(size_t) l], best});
            }
            std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.gain > b.gain; });
            for (size_t c = 0; c < cand.size() && c < (size_t) kFollowPerStep && (int) cswap_.size() < kFollowInFlight; ++c) {
                cslot_[(size_t) D.slot_key[(size_t) cand[c].slot]] = -1;   // unmapped: no kernel reads the slot until its new expert is in
                follow_upload(di, cand[c].slot, cand[c].key);
            }
        }
    }

    /// The K/V cache on the cards grows and shrinks with the context (27.10.2026, Vadim «постарайся выжать максимум по
    /// скорости, ты за главного»).  The cache of the experts on the cards is worth 24 % on a chat whose experts it holds
    /// (27.10 01:3x), and with --max-context 262144 the K/V arrays took 15.4 GB of the two cards from the start, which
    /// left it 280 experts (707 at 65536) - while a chat uses a few thousand positions.  Now the arrays hold kv_cap_
    /// positions: DACAN_M3_KV_START (32768) at the start, doubled before a forward that needs more (to the context),
    /// and back to what a new request needs (kv_fit, when that is under half).  Growing gives the K/V cache the pool's
    /// chunks of kCacheChunk experts from its end (their experts leave the cache; never the lent tail's chunk), shrinking
    /// takes them back empty for cache_follow to fill; the arrays are allocated anew at the new size and the kept
    /// positions copied over (a resize waits for the cards first).  The largest context still fits as before: the full
    /// arrays are what the cards had with the old fixed size and fewer cached experts.  DACAN_M3_KV_LAZY=0: the full
    /// arrays at the start (as before).
    static constexpr int64_t kCacheChunk = 16, kKvStep = 8192;
    static constexpr int kFollowFill = 8;
    void cache_chunk_add(int di, int64_t s0, int64_t n) {   // build_cache: a new chunk of slots s0 .. s0 + n - 1
        auto& D = gdev_[(size_t) di];
        uint8_t* p = dalloc<uint8_t>((size_t) n * cache_blob_);
        D.chunk.push_back(p);
        D.chunk_s0.push_back(s0);
        D.chunk_n.push_back(n);
        for (int64_t i = 0; i < n; ++i) D.sptr[(size_t) (s0 + i)] = p + (size_t) i * cache_blob_;
    }
    /// the last chunk still held (not the lent tail's) given to the K/V cache: its experts leave the cache
    bool cache_chunk_give(int di) {
        auto& D = gdev_[(size_t) di];
        for (int64_t c = (int64_t) D.chunk.size() - 1; c >= 0; --c) {
            if (c == D.chunk_band || !D.chunk[(size_t) c]) continue;
            for (int64_t i = 0; i < D.chunk_n[(size_t) c]; ++i) {
                const int64_t s = D.chunk_s0[(size_t) c] + i;
                if (D.slot_key[(size_t) s] >= 0) cslot_[(size_t) D.slot_key[(size_t) s]] = -1;
                D.slot_key[(size_t) s] = -4;
                D.sptr[(size_t) s] = nullptr;
            }
            gpu_check(cudaFree(D.chunk[(size_t) c]), "cudaFree (cache chunk)");
            D.chunk[(size_t) c] = nullptr;
            return true;
        }
        return false;
    }
    /// the first chunk given away taken back (empty slots), if the card has the memory for it and `spare` beside
    bool cache_chunk_take(int di, size_t spare) {
        auto& D = gdev_[(size_t) di];
        for (int64_t c = 0; c < (int64_t) D.chunk.size(); ++c) {
            if (D.chunk[(size_t) c]) continue;
            size_t fr = 0, tot = 0;
            gpu_check(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            const size_t b = (size_t) D.chunk_n[(size_t) c] * cache_blob_;
            if (fr < b + spare) return false;
            void* p = nullptr;
            if (cudaMalloc(&p, b) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            D.chunk[(size_t) c] = (uint8_t*) p;
            for (int64_t i = 0; i < D.chunk_n[(size_t) c]; ++i) {
                const int64_t s = D.chunk_s0[(size_t) c] + i;
                D.sptr[(size_t) s] = (uint8_t*) p + (size_t) i * cache_blob_;
                D.slot_key[(size_t) s] = -3;
            }
            return true;
        }
        return false;
    }
    /// one layer's K/V arrays (a card's heads) for `cap` positions: bytes
    size_t kv_layer_bytes(int64_t cap) const {
        const size_t rpp = (size_t) (tp_ ? g_.n_head_kv / 2 : g_.n_head_kv);
        size_t b = (size_t) cap * rpp *
                   (dacan::m3::kv_row_bytes(kv_k) + dacan::m3::kv_row_bytes(kv_v) +
                    4 * (size_t) (dacan::m3::kv_row_scales(kv_k) + dacan::m3::kv_row_scales(kv_v)));
        if (msa_) b += (size_t) cap * (dacan::m3::kv_row_bytes(kv_i) + 4 * (size_t) dacan::m3::kv_row_scales(kv_i));
        return b;
    }
    /// a layer's arrays (on the current card) anew for `cap` positions, the first `keep` copied
    void kv_realloc(void*& kd, float*& ks, void*& vd, float*& vs, void*& ikd, float*& iks, int64_t cap, int64_t keep) {
        const size_t rpp = (size_t) (tp_ ? g_.n_head_kv / 2 : g_.n_head_kv);
        auto re = [&](void*& p, size_t per_pos) {
            if (!p) return;
            void* q = nullptr;
            gpu_check(cudaMalloc(&q, std::max<size_t>((size_t) cap * per_pos, 1)), "cudaMalloc (K/V)");
            if (keep > 0) gpu_check(cudaMemcpy(q, p, (size_t) keep * per_pos, cudaMemcpyDeviceToDevice), "K/V copy");
            gpu_check(cudaFree(p), "cudaFree (K/V)");
            p = q;
        };
        void* t = ks;
        re(kd, rpp * dacan::m3::kv_row_bytes(kv_k));
        re(t, rpp * 4 * (size_t) dacan::m3::kv_row_scales(kv_k));
        ks = (float*) t;
        t = vs;
        re(vd, rpp * dacan::m3::kv_row_bytes(kv_v));
        re(t, rpp * 4 * (size_t) dacan::m3::kv_row_scales(kv_v));
        vs = (float*) t;
        t = iks;
        re(ikd, dacan::m3::kv_row_bytes(kv_i));
        re(t, 4 * (size_t) dacan::m3::kv_row_scales(kv_i));
        iks = (float*) t;
    }
    /// a size of the arrays: steps of kKvStep, of 1024 under it (only dbg 32 asks that little - the check of the growth
    /// on a prompt short enough for the CPU's experts, whose numbers no cache changes)
    int64_t kv_round(int64_t n) const {
        const int64_t st = n <= kKvStep ? 1024 : kKvStep;
        return std::min(ctx_, std::max<int64_t>(1024, (n + st - 1) / st * st));
    }
    void kv_resize(int64_t cap) {
        cap = std::max<int64_t>(1024, std::min(cap, ctx_));
        cap = std::max(cap, std::min(ctx_, kv_round(n_past_)));   // never under the positions held
        if (cap == kv_cap_ || gdev_.empty()) return;
        const double t0 = now_s();
        follow_flush();
        for (GDev& D : gdev_) {
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            gpu_check(cudaDeviceSynchronize(), "sync (K/V resize)");
        }
        const int64_t keep = std::min(n_past_, std::min(cap, kv_cap_));
        const bool grow = cap > kv_cap_;
        int64_t gave = 0, took = 0;
        for (int di = 0; di < (int) gdev_.size(); ++di) {
            GDev& D = gdev_[(size_t) di];
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            int64_t nl = 0;
            for (const GLayer& W : gl_) nl += W.dev == di ? 1 : 0;
            for (const GLayer& W : glb_) nl += W.dev == di ? 1 : 0;
            if (nl == 0) continue;
            if (grow) {                                  // the room: the new arrays less the old, one layer's new beside
                const size_t need = (size_t) nl * (kv_layer_bytes(cap) - kv_layer_bytes(kv_cap_)) + kv_layer_bytes(cap) +
                                    vram_reserve + ((size_t) 256 << 20);
                for (;;) {
                    size_t fr = 0, tot = 0;
                    gpu_check(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
                    if (fr >= need) break;
                    if (!cache_chunk_give(di)) die("card %d: no room for a K/V cache of %lld tokens (%zu MB free, %zu needed)",
                                                   D.id, (long long) cap, fr >> 20, need >> 20);
                    ++gave;
                }
            }

            for (int part = 0; part < 2; ++part) {
                std::vector<GLayer>& v = part ? glb_ : gl_;
                for (GLayer& W : v)
                    if (W.dev == di) kv_realloc(W.kd, W.ks, W.vd, W.vs, W.ikd, W.iks, cap, keep);
            }
            if (!grow) {
                const size_t spare = vram_reserve + ((size_t) 1024 << 20);   // as build_cache's keep
                while (cache_chunk_take(di, spare)) ++took;
            }
        }
        const int64_t was = kv_cap_;
        kv_cap_ = cap;
        int64_t slots = 0;
        for (const GDev& D : gdev_)
            for (uint8_t* p : D.sptr) slots += p ? 1 : 0;
        std::fprintf(stderr, "dacan (minimax_m3): the K/V cache %lld -> %lld tokens (%lld kept) in %.2f s: %lld chunks of the "
                     "expert cache %s, %lld slots now\n", (long long) was, (long long) cap, (long long) keep, now_s() - t0,
                     (long long) (grow ? gave : took), grow ? "given to it" : "back (empty, cache_follow fills them)", (long long) slots);
    }
    /// a forward's positions up to `n` in the K/V arrays (doubled from kv_cap_ at least)
    void kv_need(int64_t n) {
        if (n <= kv_cap_) return;
        kv_resize(kv_round(std::max(n, 2 * kv_cap_)));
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
                base = D.sptr[(size_t) D.band0];          // the lent tail: one chunk (27.10)
                ++lent;
            } else {
                D.band_n = 0;
                D.band_keys.clear();
                D.chunk_band = -1;                       // its chunk an ordinary one then (kv_resize may give it away)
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
        // each card's host-to-card copy rate from the pinned arena, best of three (26.10.2026: .105's card 0 came up on one
        // PCIe lane after a reboot - its half of the streamed experts held a prompt's read at 42 t/s against 466): the
        // streamed experts split by it (moe_gpu)
        if (lm_peer_ && arena_on_ && arena_pinned_) {
            int64_t l0 = -1;
            for (int64_t l = 0; l < g.n_layer && l0 < 0; ++l)
                if (m_.layers[(size_t) l].moe) l0 = l;
            const size_t n = std::min((size_t) kLmRing * blob, (size_t) X * (size_t) Fh * gr);
            std::string said;
            for (GDev& D : gdev_) {
                gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
                cudaEvent_t ea = nullptr, eb = nullptr;
                gpu_check(cudaEventCreate(&ea), "cudaEventCreate");
                gpu_check(cudaEventCreate(&eb), "cudaEventCreate");
                float best = 1e30f;
                for (int rep = 0; rep < 3; ++rep) {
                    gpu_check(cudaEventRecord(ea, D.cs), "event");
                    gpu_check(cudaMemcpyAsync(D.ring, arena_[(size_t) l0].g[0], n, cudaMemcpyHostToDevice, D.cs), "probe");
                    gpu_check(cudaEventRecord(eb, D.cs), "event");
                    gpu_check(cudaEventSynchronize(eb), "event sync");
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, ea, eb) == cudaSuccess) best = std::min(best, ms);
                }
                cudaEventDestroy(ea);
                cudaEventDestroy(eb);
                if (D.id < 2 && best < 1e29f) lm_bw_[D.id] = (double) n / (best * 1e-3) / 1e9;
                char b[64];
                std::snprintf(b, sizeof b, "%scard %d %.1f GB/s", said.empty() ? "" : ", ", D.id, D.id < 2 ? lm_bw_[D.id] : 0.0);
                said += b;
            }
            std::fprintf(stderr, "dacan (minimax_m3): the layer-major path's copy rate from the pinned arena: %s - the streamed "
                         "experts split by it\n", said.c_str());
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
        // DACAN_M3_TP=1: two cards with peer access over the bridge, the heads, the K/V heads, the index heads (or one) and
        // every feed-forward split evenly on Q8_0 blocks
        if (const char* tv = std::getenv("DACAN_M3_TP"); tv && tv[0] == '1') {
            bool ok = n_dev == 2 && g.n_head % 2 == 0 && g.n_head_kv % 2 == 0 && (QD / 2) % 32 == 0 && E % 64 == 0 &&
                      (!msa_ || IH == 1 || IH % 2 == 0);
            for (const Layer& L : m_.layers) ok = ok && L.ff % 64 == 0;
            if (ok) {
                int a = 0, b = 0;
                cudaDeviceCanAccessPeer(&a, 0, 1);
                cudaDeviceCanAccessPeer(&b, 1, 0);
                ok = a && b;
                for (int i = 0; i < 2 && ok; ++i) {
                    gpu_check(cudaSetDevice(i), "cudaSetDevice");
                    const cudaError_t e = cudaDeviceEnablePeerAccess(1 - i, 0);
                    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) ok = false;
                    cudaGetLastError();
                }
            }
            tp_ = ok;
            tp_ih_ = !msa_ ? 0 : IH == 1 ? 1 : IH / 2;
            // x's card: the one with the faster host link, best of three 64 MB pinned copies (26.10.2026: the service's
            // CUDA1 came up on one PCIe lane - 0.8 GB/s against 13 - and a layer's 24 KB to and from the CPU's experts
            // cost ~60 us there); the last card (the head's) on a tie
            tp_m_ = n_dev - 1;
            if (tp_) {
                const size_t pn = (size_t) 64 << 20;
                void* hp = nullptr;
                double bw[2] = {0.0, 0.0};
                if (cudaHostAlloc(&hp, pn, cudaHostAllocPortable) == cudaSuccess) {
                    for (int d = 0; d < 2; ++d) {
                        gpu_check(cudaSetDevice(d), "cudaSetDevice");
                        void* dp = nullptr;
                        cudaEvent_t ea = nullptr, eb = nullptr;
                        if (cudaMalloc(&dp, pn) != cudaSuccess) continue;
                        cudaEventCreate(&ea);
                        cudaEventCreate(&eb);
                        float best = 1e30f;
                        for (int rep = 0; rep < 3; ++rep) {
                            cudaEventRecord(ea, 0);
                            cudaMemcpyAsync(dp, hp, pn, cudaMemcpyHostToDevice, 0);
                            cudaEventRecord(eb, 0);
                            float ms = 0.0f;
                            if (cudaEventSynchronize(eb) == cudaSuccess && cudaEventElapsedTime(&ms, ea, eb) == cudaSuccess)
                                best = std::min(best, ms);
                        }
                        if (best < 1e29f) bw[d] = (double) pn / (best * 1e-3) / 1e9;
                        cudaEventDestroy(ea);
                        cudaEventDestroy(eb);
                        cudaFree(dp);
                    }
                    cudaFreeHost(hp);
                }
                cudaGetLastError();
                tp_m_ = bw[0] > 1.5 * bw[1] ? 0 : bw[1] > 1.5 * bw[0] ? 1 : n_dev - 1;
                std::fprintf(stderr, "dacan (minimax_m3): DACAN_M3_TP: the host links card 0 %.1f GB/s, card 1 %.1f GB/s - x on "
                             "card %d\n", bw[0], bw[1], tp_m_);
            }
            if (!ok)
                std::fprintf(stderr, "dacan (minimax_m3): DACAN_M3_TP=1 takes two cards with peer access and heads, K/V heads, "
                             "index heads and feed-forwards that split evenly - each layer on one card as before\n");
        }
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
            if (tp_) {                                   // dev_of: the cached experts' cards; half of every layer on each
                const size_t kv_half = (size_t) (g.n_head_kv / 2) * (row(kv_k) + row(kv_v)) + (msa_ ? row(kv_i) : 0);
                need.assign((size_t) n_dev, bufs(ctx));
                need[(size_t) n_dev - 1] += head;
                for (int64_t l = 0; l < g.n_layer; ++l)
                    for (int d = 0; d < 2; ++d) need[(size_t) d] += wl[(size_t) l] / 2 + (size_t) ctx * kv_half;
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
        kv_cap_ = kv_lazy_ ? std::max<int64_t>(kKvStep, std::min(ctx_, kv_round(kv_start_))) : ctx_;
        std::fprintf(stderr, "dacan (minimax_m3): K/V cache %s, %.1f GB for %lld tokens%s\n", kv_name_of(kv_k, kv_v),
                     (double) kv_tok * (double) g.n_layer * (double) ctx_ / 1e9, (long long) ctx_,
                     kv_cap_ < ctx_ ? " - held for the first ones now and grown with the context (kv_resize; DACAN_M3_KV_LAZY=0: "
                                      "all at once)" : "");
        std::vector<int> dev_of;
        std::vector<size_t> need;
        plan(ctx_, dev_of, need);
        gdev_.resize((size_t) n_dev);
        gl_.resize((size_t) g.n_layer);
        if (!tp_) tp_m_ = n_dev - 1;
        tp_h_ = tp_ ? 1 - tp_m_ : 0;
        for (int64_t l = 0; l < g.n_layer; ++l) {
            gl_[(size_t) l].dev = tp_ ? tp_m_ : dev_of[(size_t) l];
            gl_[(size_t) l].cdev = dev_of[(size_t) l];
        }
        if (tp_) {
            glb_.resize((size_t) g.n_layer);
            for (int64_t l = 0; l < g.n_layer; ++l) {
                glb_[(size_t) l].dev = tp_h_;
                glb_[(size_t) l].cdev = dev_of[(size_t) l];
            }
        }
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
            gpu_check(cudaEventCreateWithFlags(&D.esw, cudaEventDisableTiming), "cudaEventCreate");
            gpu_check(cudaEventCreateWithFlags(&D.evx, cudaEventDisableTiming), "cudaEventCreate");
            gpu_check(cudaEventCreateWithFlags(&D.evo, cudaEventDisableTiming), "cudaEventCreate");
            gpu_check(cudaEventCreateWithFlags(&D.evp, cudaEventDisableTiming), "cudaEventCreate");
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
        // forward_pipe's handover memory, pinned and mapped into every card (DACAN_M3_PIPE=0: forward_gpu for decode too;
        // DACAN_M3_TP runs every forward but the layer-major runs through forward_pipe, a prompt chunk's rows too)
        pipe_rows_ = tp_ ? std::max<int64_t>(kSpecMaxT, chunk_) : kSpecMaxT;
        if (const char* pv = std::getenv("DACAN_M3_PIPE"); tp_ || !(pv && pv[0] == '0')) {
            const unsigned fl = cudaHostAllocPortable | cudaHostAllocMapped;
            bool ok = cudaHostAlloc((void**) &pipe_flags_, 64, fl) == cudaSuccess &&
                      cudaHostAlloc((void**) &pipe_xn_, (size_t) pipe_rows_ * E * 4, fl) == cudaSuccess &&
                      cudaHostAlloc((void**) &pipe_o_, (size_t) pipe_rows_ * E * 4, fl) == cudaSuccess;
            if (ok) pipe_flags_[0] = pipe_flags_[1] = 0;
            for (int d = 0; d < n_dev && ok; ++d) {
                gpu_check(cudaSetDevice(d), "cudaSetDevice");
                void *a = nullptr, *b = nullptr, *c = nullptr;
                ok = cudaHostGetDevicePointer(&a, pipe_flags_, 0) == cudaSuccess &&
                     cudaHostGetDevicePointer(&b, pipe_xn_, 0) == cudaSuccess && cudaHostGetDevicePointer(&c, pipe_o_, 0) == cudaSuccess;
                pipe_dflags_.push_back((unsigned*) a);
                pipe_dxn_.push_back((float*) b);
                pipe_do_.push_back((float*) c);
            }
            cudaGetLastError();
            pipe_ok_ = ok;
            // the cards' work queued by a thread of its own beside the experts (Launcher, 27.10; DACAN_M3_LAUNCHER=0: the
            // pool's thread 0 as before)
            // 27.10.2026: a decode step's router on the layer's card - the CPU's router read the layer's 3 MB of f32 rows on
            // the pool (a dispatch, ~3 ms a token); the card has x right after its norm.  DACAN_M3_ROUTER_GPU=0: as before
            if (const char* rv = std::getenv("DACAN_M3_ROUTER_GPU");
                ok && !(rv && rv[0] == '0') && g_.n_expert <= 128 && g_.n_used <= 8 && g_.n_embd % 128 == 0) {
                const unsigned fl2 = cudaHostAllocPortable | cudaHostAllocMapped;
                bool ok2 = cudaHostAlloc((void**) &pipe_sel_, (size_t) kSpecMaxT * 8 * 4, fl2) == cudaSuccess &&
                           cudaHostAlloc((void**) &pipe_wt_, (size_t) kSpecMaxT * 8 * 4, fl2) == cudaSuccess;
                for (int d = 0; d < n_dev && ok2; ++d) {
                    gpu_check(cudaSetDevice(d), "cudaSetDevice");
                    void *a = nullptr, *b = nullptr;
                    ok2 = cudaHostGetDevicePointer(&a, pipe_sel_, 0) == cudaSuccess && cudaHostGetDevicePointer(&b, pipe_wt_, 0) == cudaSuccess;
                    pipe_dsel_.push_back((int*) a);
                    pipe_dwt_.push_back((float*) b);
                    if (ok2) gdev_[(size_t) d].dlg = dalloc<float>((size_t) kSpecMaxT * g_.n_expert);
                }
                cudaGetLastError();
                router_gpu_ = ok2;
                if (ok2)
                    std::fprintf(stderr, "dacan (minimax_m3): a decode step's router on the layer's card, its picks handed with x "
                                 "(DACAN_M3_ROUTER_GPU=0: the CPU's)\n");
            }
            if (const char* lv = std::getenv("DACAN_M3_LAUNCHER"); ok && g_pool->spare_cpu() >= 0 && !(lv && lv[0] == '0')) {
                launcher_.reset(new Launcher(g_pool->spare_cpu()));
                std::fprintf(stderr, "dacan (minimax_m3): the cards' work of a decode step queued by a thread of its own on CPU %d "
                             "(DACAN_M3_LAUNCHER=0: the pool's thread 0)\n", g_pool->spare_cpu());
            }
            if (tp_ && !ok) die("DACAN_M3_TP needs pinned memory mapped into the cards (forward_pipe)");
            std::fprintf(stderr, ok ? "dacan (minimax_m3): decode steps queued a layer ahead - the cards and the CPU's experts hand "
                                      "over through pinned memory (DACAN_M3_PIPE=0: off)\n"
                                    : "dacan (minimax_m3): pinned memory could not be mapped into the cards: decode steps as "
                                      "before\n");
        }
        const double t0 = now_s();
        size_t up = 0;
        // DACAN_M3_TP: a Q8_0 weight's output rows [r0, r0 + n), or every row's input columns [c0, c0 + nc) (their blocks
        // gathered on the host) - a card's half of it
        auto up_rows = [&](const void* w, int64_t in, int64_t r0, int64_t n) {
            return upload((const uint8_t*) w + (size_t) r0 * q8_row(in), (size_t) n * q8_row(in), up);
        };
        auto up_cols = [&](const void* w, int64_t in, int64_t out, int64_t c0, int64_t nc) {
            const size_t rb = q8_row(in), sb = q8_row(nc), off = q8_row(c0);
            std::vector<uint8_t> h((size_t) out * sb);
            for (int64_t r = 0; r < out; ++r) std::memcpy(h.data() + (size_t) r * sb, (const uint8_t*) w + (size_t) r * rb + off, sb);
            return upload(h.data(), h.size(), up);
        };
        for (int64_t l = 0; l < g.n_layer; ++l) {
            const Layer& L = m_.layers[(size_t) l];
            for (int part = 0; part < (tp_ ? 2 : 1); ++part) {
                GLayer& W = part ? glb_[(size_t) l] : gl_[(size_t) l];
                gpu_check(cudaSetDevice(W.dev), "cudaSetDevice");
                if (tp_) {
                    const int64_t qd = QD / 2, kd = KD / 2, ff = L.ff / 2;
                    W.wq = up_rows(L.wq, E, part * qd, qd);
                    W.wk = up_rows(L.wk, E, part * kd, kd);
                    W.wv = up_rows(L.wv, E, part * kd, kd);
                    W.wo = up_cols(L.wo, QD, E, part * qd, qd);
                    W.gate = up_rows(L.gate, E, part * ff, ff);
                    W.up = up_rows(L.up, E, part * ff, ff);
                    W.down = up_cols(L.down, L.ff, E, part * ff, ff);
                } else {
                    W.wq = upload(L.wq, q8b(E, QD), up);
                    W.wk = upload(L.wk, q8b(E, KD), up);
                    W.wv = upload(L.wv, q8b(E, KD), up);
                    W.wo = upload(L.wo, q8b(QD, E), up);
                    W.gate = upload(L.gate, q8b(E, L.ff), up);
                    W.up = upload(L.up, q8b(E, L.ff), up);
                    W.down = upload(L.down, q8b(L.ff, E), up);
                }
                if (router_gpu_ && L.moe && part == 0) {  // 27.10: the decode step's router (TP: x's card)
                    W.rwd = (float*) upload(L.router, (size_t) g.n_expert * E * 4, up);
                    W.rbd = (float*) upload(L.bias, (size_t) g.n_expert * 4, up);
                }
                W.attn_norm = (float*) upload(L.attn_norm, (size_t) E * 4, up);
                W.ffn_norm = (float*) upload(L.ffn_norm, (size_t) E * 4, up);
                W.q_norm = (float*) upload(L.q_norm, (size_t) HD * 4, up);
                W.k_norm = (float*) upload(L.k_norm, (size_t) HD * 4, up);
                // the K/V cache of the card's K/V heads in its format (--kv)
                const size_t rows = (size_t) kv_cap_ * (size_t) (tp_ ? g.n_head_kv / 2 : g.n_head_kv);
                W.kd = dalloc<uint8_t>(rows * dacan::m3::kv_row_bytes(kv_k));
                W.vd = dalloc<uint8_t>(rows * dacan::m3::kv_row_bytes(kv_v));
                if (dacan::m3::kv_row_scales(kv_k)) W.ks = dalloc<float>(rows * dacan::m3::kv_row_scales(kv_k));
                if (dacan::m3::kv_row_scales(kv_v)) W.vs = dalloc<float>(rows * dacan::m3::kv_row_scales(kv_v));
                if (msa_) {                                // the indexer (Q8_0 from prepare_msa) and its key cache
                    if (tp_ && IH > 1) W.iq = up_rows(idxq8_[(size_t) l].data(), E, part * tp_ih_ * ID, tp_ih_ * ID);
                    else W.iq = upload(idxq8_[(size_t) l].data(), idxq8_[(size_t) l].size(), up);
                    W.ik = upload(idxk8_[(size_t) l].data(), idxk8_[(size_t) l].size(), up);
                    W.iqn = (float*) upload(L.idx_q_norm, (size_t) ID * 4, up);
                    W.ikn = (float*) upload(L.idx_k_norm, (size_t) ID * 4, up);
                    W.ikd = dalloc<uint8_t>((size_t) kv_cap_ * dacan::m3::kv_row_bytes(kv_i));
                    if (dacan::m3::kv_row_scales(kv_i)) W.iks = dalloc<float>((size_t) kv_cap_ * dacan::m3::kv_row_scales(kv_i));
                }
            }
        }
        GDev& last = gdev_.back();
        gpu_check(cudaSetDevice(last.id), "cudaSetDevice");
        out_w_ = upload(m_.output, q8b(E, g.n_vocab), up);
        out_norm_ = (float*) upload(m_.output_norm, (size_t) E * 4, up);
        d_logits_ = dalloc<float>((size_t) kSpecMaxT * g.n_vocab);   // a verify window's rows
        scaling_.freq_base = g.rope_base;
        int per[16] = {0};
        for (const GLayer& W : gl_) ++per[std::min(W.dev, 15)];
        std::string split;
        for (int d = 0; d < n_dev; ++d) split += (d ? " / " : "") + std::to_string(per[d]);
        if (tp_) split = "all on both (DACAN_M3_TP: a half of every layer's heads and feed-forward a card, NVLink)";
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

    /// Speculative decoding (26.10.2026, Vadim «может MTP сделать какой-то»): the widest window verify() takes - the
    /// last sampled token and up to kSpecMaxT - 1 drafts after it.
    static constexpr int kSpecMaxT = 8;
    int64_t n_past() const { return n_past_; }
#if defined(DACAN_M3_CUDA)
    /// The window `ids` (the last sampled token, then the drafts) at n_past in one decode forward, the logits of every
    /// position into `rows` (ids.size() rows of n_vocab): row i is what follows ids[i].  The caller keeps the K/V of the
    /// accepted prefix and drops the rest with reset().
    void verify(const std::vector<int32_t>& ids, std::vector<float>& rows) {
        if (ids.empty() || ids.size() > (size_t) kSpecMaxT || gdev_.empty())
            die("verify takes 1..%d tokens on the GPU path", kSpecMaxT);
        g_pool->set_wide(false);
        logit_rows_ = (int) ids.size();
        forward_gpu(ids.data(), (int) ids.size(), &rows, nullptr);
        logit_rows_ = 1;
    }

    /// DSpark, the model's own draft head (26.10.2026, Vadim «может MTP сделать какой-то»; MiniMax-M3.1-Flash ships it
    /// in dspark/).  DACAN_M3_DSPARK=<its safetensors> loads it onto the last card before the expert cache takes the
    /// rest: 5 dense layers (64/4 heads x 128, partial RoPE 64, Gemma RMSNorm, FFN 12288 swigluoai) whose attention
    /// sees the context through the target's hidden states - the outputs of layers 3, 17, 31, 45 and the final
    /// post-norm one, fused by fc + hidden_norm into every draft layer's K/V (a ring of the last 4096 positions) - and
    /// drafts the 7 tokens after the token just sampled in one pass over a block [that token, the mask token x 6]
    /// (no causal mask inside the block): its logits through the target's own head, a rank-256 Markov head (logits_k
    /// += W2 W1[the token before]) token by token, and a confidence head (each draft's acceptance given the ones
    /// before it).  After NVIDIA NeMo AutoModel's MiniMaxM3DSparkModel; weights MXFP8 (E4M3, a power-of-two scale per
    /// 32) and BF16 kept as Q8_0.
    static constexpr int kDsBlock = 7;
    bool ds_ready() const { return ds_on_; }
    double ds_seconds() const { return ds_time_; }
    /// the draft's seconds so far by part: its layers and head (until its states are on the host), the Markov head's
    /// token-by-token steps, the commits into the context ring
    void ds_parts(double& pass, double& markov, double& commit) const {
        pass = ds_t_pass_;
        markov = ds_t_markov_;
        commit = ds_t_commit_;
    }

    bool ds_init() {
        const char* path = std::getenv("DACAN_M3_DSPARK");
        if (!path || !*path || gdev_.empty()) return false;
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv, QD = NH * HD, KD = NKV * HD;
        if (g.n_layer != 60 || HD != 128 || g.n_rot != 64 || NH != NKV * 16) {
            std::fprintf(stderr, "dacan (minimax_m3): DSpark: the model is not MiniMax-M3.1-Flash's shape - no drafts\n");
            return false;
        }
        const double t0 = now_s();
        FILE* f = std::fopen(path, "rb");
        if (!f) {
            std::fprintf(stderr, "dacan (minimax_m3): DSpark: cannot open %s - no drafts\n", path);
            return false;
        }
        uint64_t hlen = 0;
        std::string hdr;
        if (std::fread(&hlen, 8, 1, f) == 1 && hlen < (1u << 26)) {
            hdr.resize((size_t) hlen);
            if (std::fread(hdr.data(), 1, hdr.size(), f) != hdr.size()) hdr.clear();
        }
        const auto tens = ds_header(hdr);
        const std::string pre = "language_model.model.dspark.";
        std::vector<uint8_t> raw, raw2;
        auto load = [&](const std::string& name, const char* dtype, std::initializer_list<int64_t> shape,
                        std::vector<uint8_t>& out) {
            const auto it = tens.find(pre + name);
            if (it == tens.end()) die("DSpark: no tensor %s in %s", (pre + name).c_str(), path);
            const DsTensor& t = it->second;
            if (t.dtype != dtype || t.shape != std::vector<int64_t>(shape))
                die("DSpark: %s is %s with another shape than this path takes", name.c_str(), t.dtype.c_str());
            out.resize((size_t) (t.end - t.off));
#if defined(_WIN32)
            _fseeki64(f, (long long) (8 + hlen + t.off), SEEK_SET);
#else
            fseeko(f, (off_t) (8 + hlen + t.off), SEEK_SET);
#endif
            if (std::fread(out.data(), 1, out.size(), f) != out.size()) die("DSpark: short read of %s", name.c_str());
        };
        GDev& D = gdev_.back();
        ds_dev_ = (int) gdev_.size() - 1;
        gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
        size_t up = 0;
        auto fp8 = [&](const std::string& name, int64_t rows, int64_t cols) {   // MXFP8 -> Q8_0 on the card
            load(name + ".weight", "F8_E4M3", {rows, cols}, raw);
            load(name + ".weight_scale_inv", "U8", {rows, cols / 32}, raw2);
            const std::vector<uint8_t> q = ds_q8_rows(raw.data(), raw2.data(), nullptr, rows, cols);
            return upload(q.data(), q.size(), up);
        };
        auto bf16 = [&](const std::string& name, int64_t rows, int64_t cols) {   // BF16 -> Q8_0 on the card
            load(name, "BF16", {rows, cols}, raw);
            const std::vector<uint8_t> q = ds_q8_rows(nullptr, nullptr, (const uint16_t*) raw.data(), rows, cols);
            return upload(q.data(), q.size(), up);
        };
        auto norm = [&](const std::string& name, int64_t n) {                  // Gemma RMSNorm: x / rms * (1 + w)
            load(name, "BF16", {n}, raw);
            std::vector<float> w((size_t) n);
            for (int64_t i = 0; i < n; ++i) w[(size_t) i] = 1.0f + bf16_f((const uint16_t*) raw.data(), i);
            return (float*) upload(w.data(), (size_t) n * 4, up);
        };
        ds_fc_ = bf16("fc.weight", E, kDsFeat * E);
        ds_hn_ = norm("hidden_norm.weight", E);
        ds_fn_ = norm("final_norm.weight", E);
        ds_l_.assign(kDsLayers, DsLayer{});
        for (int L = 0; L < kDsLayers; ++L) {
            const std::string p = "layers." + std::to_string(L) + ".decoder_layer.";
            DsLayer& Y = ds_l_[(size_t) L];
            Y.n_in = norm(p + "input_layernorm.weight", E);
            Y.n_post = norm(p + "post_attention_layernorm.weight", E);
            Y.qn = norm(p + "self_attn.q_norm.weight", HD);
            Y.kn = norm(p + "self_attn.k_norm.weight", HD);
            Y.wq = fp8(p + "self_attn.q_proj", QD, E);
            Y.wk = fp8(p + "self_attn.k_proj", KD, E);
            Y.wv = fp8(p + "self_attn.v_proj", KD, E);
            Y.wo = fp8(p + "self_attn.o_proj", E, QD);
            Y.wg = fp8(p + "mlp.gate_proj", kDsFF, E);
            Y.wu = fp8(p + "mlp.up_proj", kDsFF, E);
            Y.wd = fp8(p + "mlp.down_proj", E, kDsFF);
            Y.kr = dalloc<float>((size_t) kDsW * KD);
            Y.vr = dalloc<float>((size_t) kDsW * KD);
            gpu_check(cudaMemset(Y.kr, 0, (size_t) kDsW * KD * 4), "memset");
            gpu_check(cudaMemset(Y.vr, 0, (size_t) kDsW * KD * 4), "memset");
            up += (size_t) kDsW * KD * 8;
        }
        ds_w2_ = bf16("markov_head.markov_w2.weight", g.n_vocab, kDsRank);
        load("markov_head.markov_w1.weight", "BF16", {g.n_vocab, kDsRank}, raw);
        ds_w1_.assign((const uint16_t*) raw.data(), (const uint16_t*) raw.data() + (size_t) g.n_vocab * kDsRank);
        ds_w1d_ = (uint16_t*) upload(raw.data(), raw.size(), up);   // the Markov steps run on the card
        load("confidence_head.proj.weight", "BF16", {1, E + kDsRank}, raw);
        ds_cw_.resize((size_t) (E + kDsRank));
        for (int64_t i = 0; i < E + kDsRank; ++i) ds_cw_[(size_t) i] = bf16_f((const uint16_t*) raw.data(), i);
        load("confidence_head.proj.bias", "BF16", {1}, raw);
        ds_cb_ = bf16_f((const uint16_t*) raw.data(), 0);
        std::fclose(f);
        std::vector<uint8_t>().swap(raw);
        std::vector<uint8_t>().swap(raw2);
        // the pass's buffers: a block (8 rows: a commit's group), the scores, the head's bias, the positions
        const int R = 8;
        ds_x_ = dalloc<float>((size_t) R * E);
        ds_xn_ = dalloc<float>((size_t) R * E);
        ds_o_ = dalloc<float>((size_t) R * E);
        ds_c_ = dalloc<float>((size_t) R * E);
        ds_cat_ = dalloc<float>((size_t) R * kDsFeat * E);
        ds_q_ = dalloc<float>((size_t) R * QD);
        ds_att_ = dalloc<float>((size_t) R * QD);
        ds_kb_ = dalloc<float>((size_t) R * KD);
        ds_vb_ = dalloc<float>((size_t) R * KD);
        ds_g_ = dalloc<float>((size_t) R * kDsFF);
        ds_u_ = dalloc<float>((size_t) R * kDsFF);
        ds_sc_ = dalloc<float>(dacan::m3::ds_scores_floats(kDsBlock, (int) NKV, kDsW));
        ds_posq_ = dalloc<int>((size_t) R * NH);
        ds_posk_ = dalloc<int>((size_t) R * NKV);
        ds_pos1_ = dalloc<int>((size_t) R);
        ds_tok_ = dalloc<int>((size_t) kDsBlock + 1);
        ds_part_ = dalloc<int>((size_t) dacan::m3::ds_markov_part_ints());
        ds_q81_ = dalloc<uint8_t>((size_t) 8 * (size_t) (kDsFeat * E / 32) * 36);
        ds_rpos_ = dalloc<int>((size_t) kDsW);
        gpu_check(cudaMemset(ds_rpos_, 0xff, (size_t) kDsW * sizeof(int)), "memset");   // -1: no position yet
        gpu_check(cudaHostAlloc((void**) &ds_cap_, (size_t) kDsFeat * kDsCap * E * 4, cudaHostAllocPortable), "cudaHostAlloc");
        ds_h_.resize((size_t) kDsBlock * E);
        ds_rope_.freq_base = 1e7;                        // the draft's rope_theta (config: 10000000), rotary_dim 64
        ds_on_ = true;
        std::fprintf(stderr, "dacan (minimax_m3): DSpark draft head on card %d: %d layers, a block of %d, context ring %d, "
                     "%.2f GB (Q8_0) in %.1f s\n", D.id, kDsLayers, kDsBlock, kDsW, up / 1e9, now_s() - t0);
        return true;
    }

    /// A prompt's end (serve, before its pieces): run() commits only the rows the draft's window can still see
    /// at that end; 0 after the prompt (decode commits every row)
    void ds_prompt_end(int64_t end) { ds_need_from_ = end > kDsW ? end - kDsW : 0; }
    /// A new conversation (no tokens kept): the ring's positions belong to another text - none valid
    void ds_forget() {
        if (!ds_on_) return;
        gpu_check(cudaSetDevice(gdev_[(size_t) ds_dev_].id), "cudaSetDevice");
        gpu_check(cudaStreamSynchronize(gdev_[(size_t) ds_dev_].s), "sync");   // a commit still running (27.10: not waited for)
        gpu_check(cudaMemset(ds_rpos_, 0xff, (size_t) kDsW * sizeof(int)), "memset");
    }
    /// Whether this request drafts with DSpark (serve, before its prompt): only then do the forwards capture the target's
    /// states and commit them into the context ring - a request without drafts pays nothing for the draft head
    void ds_set_active(bool on) { ds_active_ = ds_on_ && on; }
    /// run()'s commit of a forward: its captured rows from ds_need_from_ on
    void ds_commit_run() {
        if (!ds_active_) return;
        const int64_t first = std::max<int64_t>(0, ds_need_from_ - ds_cap_pos_);
        if (first < ds_cap_n_) ds_commit((int) first, ds_cap_n_ - (int) first);
    }
    /// Rows first .. first + n - 1 of the last forward's capture (positions ds_cap_pos_ + first ..) into every draft
    /// layer's context ring: fc over the five target states, hidden_norm, then each layer's K (k_norm, RoPE at the
    /// position) and V.  run() commits a forward's rows itself; after verify() the caller commits the accepted prefix.
    void ds_commit(int first, int n) {
        if (!ds_on_ || n <= 0 || first < 0) return;
        n = std::min(n, ds_cap_n_ - first);
        if (n <= 0) return;
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, NKV = g.n_head_kv, KD = NKV * HD;
        GDev& D = gdev_[(size_t) ds_dev_];
        gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
        cudaStream_t s = D.s;
        const double t0 = now_s();
        const DsFastMmvq fast;                           // the draft's own products: the faster multi-column layout
        int pos1[8], posk[8 * 8];
        for (int r0 = first; r0 < first + n; r0 += 8) {
            const int nr = std::min(8, first + n - r0);
            for (int j = 0; j < kDsFeat; ++j)
                gpu_check(cudaMemcpy2DAsync(ds_cat_ + (size_t) j * E, (size_t) kDsFeat * E * 4,
                                            ds_cap_ + ((size_t) j * kDsCap + (size_t) r0) * E, (size_t) E * 4, (size_t) E * 4,
                                            (size_t) nr, cudaMemcpyHostToDevice, s), "dspark rows");
            mmvq(ds_fc_, ds_cat_, ds_c_, kDsFeat * E, E, nr, ds_q81_, s);
            dacan::kernels::rms_norm_weighted(ds_c_, ds_hn_, nr, E, kDsEps, s);
            for (int r = 0; r < nr; ++r) {
                pos1[r] = (int) (ds_cap_pos_ + r0 + r);
                for (int64_t h = 0; h < NKV; ++h) posk[r * NKV + h] = pos1[r];
            }
            gpu_check(cudaMemcpyAsync(ds_pos1_, pos1, (size_t) nr * sizeof(int), cudaMemcpyHostToDevice, s), "pos");
            gpu_check(cudaMemcpyAsync(ds_posk_, posk, (size_t) nr * NKV * sizeof(int), cudaMemcpyHostToDevice, s), "pos");
            for (int L = 0; L < kDsLayers; ++L) {
                const DsLayer& Y = ds_l_[(size_t) L];
                mmvq(Y.wk, ds_c_, ds_kb_, E, KD, nr, ds_q81_, s);
                mmvq(Y.wv, ds_c_, ds_vb_, E, KD, nr, ds_q81_, s);
                ds_norm_rope(ds_kb_, Y.kn, (int) (nr * NKV), ds_posk_, s);
                dacan::m3::gpu_ds_ring_store(ds_kb_, ds_vb_, Y.kr, Y.vr, L == kDsLayers - 1 ? ds_rpos_ : nullptr, ds_pos1_, nr,
                                             (int) KD, kDsW, s);
            }
        }
        // the captured rows are written by the next forward: the host waits for the commit's copies of them - unless every
        // capture comes on this same stream (DACAN_M3_TP with the draft on x's card: the stream keeps the order), then the
        // commit runs on while the host samples and queues the next step (27.10.2026; DACAN_M3_DS_SYNC=1: wait always)
        static const bool ds_sync = [] {
            const char* v = std::getenv("DACAN_M3_DS_SYNC");
            return v && v[0] == '1';
        }();
        if (ds_sync || !(tp_ && ds_dev_ == tp_m_)) gpu_check(cudaStreamSynchronize(s), "sync");
        ds_time_ += now_s() - t0;
        ds_t_commit_ += now_s() - t0;
    }

    /// The drafts after `anchor` (the token just sampled, at position n_past): kDsBlock tokens into d and each one's
    /// acceptance estimate given the ones before (the confidence head, a probability) into conf.  Returns how many.
    int ds_draft(int32_t anchor, int32_t* d, float* conf) {
        if (!ds_on_) return 0;
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv, QD = NH * HD, KD = NKV * HD;
        const int nq = kDsBlock;
        const int64_t p = n_past_;
        GDev& D = gdev_[(size_t) ds_dev_];
        gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
        cudaStream_t s = D.s;
        const double t0 = now_s();
        const DsFastMmvq fast;                           // the draft's own products: the faster multi-column layout
        std::vector<float> xb((size_t) nq * E);
        for (int i = 0; i < nq; ++i)
            g_q8_deq(m_.token_embd + (size_t) (i == 0 ? anchor : kDsMask) * q8_row(E), xb.data() + (size_t) i * E, E);
        gpu_check(cudaMemcpyAsync(ds_x_, xb.data(), xb.size() * 4, cudaMemcpyHostToDevice, s), "dspark block");
        std::vector<int> pq((size_t) nq * NH), pk((size_t) nq * NKV);
        for (int64_t r = 0; r < nq * NH; ++r) pq[(size_t) r] = (int) (p + r / NH);
        for (int64_t r = 0; r < nq * NKV; ++r) pk[(size_t) r] = (int) (p + r / NKV);
        gpu_check(cudaMemcpyAsync(ds_posq_, pq.data(), pq.size() * sizeof(int), cudaMemcpyHostToDevice, s), "pos");
        gpu_check(cudaMemcpyAsync(ds_posk_, pk.data(), pk.size() * sizeof(int), cudaMemcpyHostToDevice, s), "pos");
        const float scale = 1.0f / std::sqrt((float) HD);
        for (int L = 0; L < kDsLayers; ++L) {
            const DsLayer& Y = ds_l_[(size_t) L];
            gpu_check(cudaMemcpyAsync(ds_xn_, ds_x_, (size_t) nq * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
            dacan::kernels::rms_norm_weighted(ds_xn_, Y.n_in, nq, E, kDsEps, s);
            mmvq(Y.wq, ds_xn_, ds_q_, E, QD, nq, ds_q81_, s);
            mmvq(Y.wk, ds_xn_, ds_kb_, E, KD, nq, ds_q81_, s);
            mmvq(Y.wv, ds_xn_, ds_vb_, E, KD, nq, ds_q81_, s);
            ds_norm_rope(ds_q_, Y.qn, (int) (nq * NH), ds_posq_, s);
            ds_norm_rope(ds_kb_, Y.kn, (int) (nq * NKV), ds_posk_, s);
            if (!dacan::m3::gpu_ds_attention(ds_q_, ds_kb_, ds_vb_, Y.kr, Y.vr, ds_rpos_, ds_sc_, ds_att_, p, kDsW, nq, (int) NH,
                                             (int) NKV, (int) HD, scale, s))
                die("DSpark: the draft attention takes 16 heads a group of head_dim 128");
            mmvq(Y.wo, ds_att_, ds_o_, QD, E, nq, ds_q81_, s);
            dacan::kernels::add_inplace(ds_x_, ds_o_, nq * E, s);
            gpu_check(cudaMemcpyAsync(ds_xn_, ds_x_, (size_t) nq * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
            dacan::kernels::rms_norm_weighted(ds_xn_, Y.n_post, nq, E, kDsEps, s);
            mmvq(Y.wg, ds_xn_, ds_g_, E, kDsFF, nq, ds_q81_, s);
            mmvq(Y.wu, ds_xn_, ds_u_, E, kDsFF, nq, ds_q81_, s);
            dacan::m3::gpu_swigluoai(ds_g_, ds_u_, ds_g_, (int64_t) nq * kDsFF, 1.702f, 7.0f, s);
            mmvq(Y.wd, ds_g_, ds_o_, kDsFF, E, nq, ds_q81_, s);
            dacan::kernels::add_inplace(ds_x_, ds_o_, nq * E, s);
        }
        gpu_check(cudaMemcpyAsync(ds_xn_, ds_x_, (size_t) nq * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
        dacan::kernels::rms_norm_weighted(ds_xn_, ds_fn_, nq, E, kDsEps, s);
        mmvq(out_w_, ds_xn_, d_logits_, E, g.n_vocab, nq, ds_q81_, s);   // the target's own head
        gpu_check(cudaMemcpyAsync(ds_h_.data(), ds_xn_, (size_t) nq * E * 4, cudaMemcpyDeviceToHost, s), "dspark h");
        gpu_check(cudaStreamSynchronize(s), "sync");
        const double t_pass = now_s();                   // the layers and the head done
        ds_t_pass_ += t_pass - t0;
        // the Markov head token by token, greedy, on the card: step k reads the token before its slot from ds_tok_[k]
        // and writes its draft into ds_tok_[k + 1] - one copy back for all seven
        gpu_check(cudaMemcpyAsync(ds_tok_, &anchor, sizeof(int), cudaMemcpyHostToDevice, s), "anchor");
        for (int k = 0; k < nq; ++k)
            dacan::m3::gpu_ds_markov_step(d_logits_ + (size_t) k * g.n_vocab, ds_w2_, ds_w1d_, (int) g.n_vocab, ds_tok_ + k,
                                          ds_part_, s);
        int32_t toks[kDsBlock + 1] = {0};
        gpu_check(cudaMemcpyAsync(toks, ds_tok_, (size_t) (nq + 1) * sizeof(int), cudaMemcpyDeviceToHost, s), "drafts");
        gpu_check(cudaStreamSynchronize(s), "sync");
        for (int k = 0; k < nq; ++k) {                   // the confidence head: [h_k, W1[the token before]]
            double z = ds_cb_;
            const float* h = ds_h_.data() + (size_t) k * E;
            for (int64_t i = 0; i < E; ++i) z += (double) ds_cw_[(size_t) i] * h[i];
            for (int r = 0; r < kDsRank; ++r)
                z += (double) ds_cw_[(size_t) (E + r)] * bf16_f(ds_w1_.data(), (int64_t) toks[k] * kDsRank + r);
            d[k] = toks[k + 1];
            conf[k] = (float) (1.0 / (1.0 + std::exp(-z)));
        }
        ds_t_markov_ += now_s() - t_pass;
        ds_time_ += now_s() - t0;
        return nq;
    }
#endif

private:
    int logit_rows_ = 1;                                 // the last positions forward_gpu writes logits for (verify)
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
        cudaEvent_t esw = nullptr;                       // forward_pipe: this card's queue done up to x crossing to the next
        // DACAN_M3_TP: card 0's normalised x ready (evx), a card's half of the attention's out (evo) and of the
        // feed-forward (evp) ready for the other card
        cudaEvent_t evx = nullptr, evo = nullptr, evp = nullptr;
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
        float* dlg = nullptr;                            // 27.10: a decode step's router logits [kSpecMaxT][X]
        // the routed experts cached on this card (build_cache): slots of [gate F rows | up F rows | down E rows] in NVFP4
        // as the GGUF has them, and one cached pick's scratch (a few tokens: decode)
        uint8_t* cpool = nullptr;                        // 27.10: the lent tail's chunk (lm_init's buffers), else unused
        int64_t n_cslots = 0;
        // 27.10.2026 (kv_resize): the pool in chunks of kCacheChunk slots (the lent tail its own chunk) - a chunk goes to
        // the K/V cache as the context grows and comes back as it shrinks; sptr: each slot's memory (nullptr: given away)
        std::vector<uint8_t*> sptr;
        std::vector<uint8_t*> chunk;                     // nullptr: given to the K/V cache
        std::vector<int64_t> chunk_s0, chunk_n;          // its first slot, its slots
        int64_t chunk_band = -1;                         // the lent tail's chunk (never given away)
        float *cg = nullptr, *cu = nullptr, *ch = nullptr, *cd = nullptr, *o3 = nullptr;
        void *cxq = nullptr, *chq = nullptr;             // q8_1 of the tokens' x (gate / up input) and of h (down input)
        // 27.10: a layer's batch of cached picks (iq_mmvq_batch): [p][gate F | up F], h of each as q8_1, the down outputs [p][E]
        float *cgu = nullptr, *cdb = nullptr;
        void* chqb = nullptr;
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
        std::vector<int64_t> slot_key;                   // the expert (layer * X + expert) in each cache slot, -1 loading
        std::vector<int64_t> slot_key0;                  // build_cache's (cache_follow's dbg 16 puts them back)
    };
    struct GLayer {
        int dev = 0;                            // the card that runs the layer (DACAN_M3_TP: card 0, x's card)
        int cdev = 0;                           // the card of its cached experts (DACAN_M3_TP: either; else dev)
        void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *gate = nullptr, *up = nullptr, *down = nullptr;
        float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        void *kd = nullptr, *vd = nullptr;      // the K / V cache: [ctx][n_kv] rows of head_dim in kv_k / kv_v
        float *ks = nullptr, *vs = nullptr;     // their scales (int8: one a row, 4-bit: one per 32 values)
        void *iq = nullptr, *ik = nullptr;      // MSA: the indexer's Q8_0 weights
        float *iqn = nullptr, *ikn = nullptr;   // its norms
        float *rwd = nullptr, *rbd = nullptr;   // 27.10: a MoE layer's router [X][E] and bias here (a decode step's router)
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

    /// The attention of T rows at position np on card D: its NH query, NKV K/V and IH index heads (all of them, or
    /// under DACAN_M3_TP the card's half) from the normalised x `xin` (x's card's, read over the bridge on the helper) - the
    /// projections, their norms and RoPE (positions in D.posq / posk / posi / pos1), the K/V and index keys into the
    /// layer's caches, the attention (MSA past K blocks), the out projection into D.o; with `ev` the profile's events.
    void attn_rows(GDev& D, GLayer& W, const float* xin, int T, int64_t np, int64_t NH, int64_t NKV, int64_t IH, bool ev) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, QD = NH * HD, KD = NKV * HD;
        const int64_t ID = g.idx_dim, BS = g.idx_block, K = g.idx_topk;
        const bool fused = dacan::kernels::native_norm_rope_usable((int) HD, (int) g.n_rot);
        const float scale = 1.0f / std::sqrt((float) HD);
        const bool sparse = msa_ && np + T > BS * K;
        gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
        cudaStream_t s = D.s;
        proj(D, W.wq, xin, D.q, E, QD, T, s);
        proj(D, W.wk, xin, D.k, E, KD, T, s);
        proj(D, W.wv, xin, D.v, E, KD, T, s);
        if (ev) gpu_check(cudaEventRecord(D.t1, s), "event");
        if (fused) {
            dacan::kernels::native_qsa_rms_norm_rope(D.q, (int) HD, W.q_norm, D.q, (int) (T * NH), (int) HD, (int) g.n_rot, g.eps,
                                                     scaling_, D.posq, s);
            dacan::kernels::native_qsa_rms_norm_rope(D.k, (int) HD, W.k_norm, D.k, (int) (T * NKV), (int) HD, (int) g.n_rot, g.eps,
                                                     scaling_, D.posk, s);
        } else {
            dacan::kernels::rms_norm_weighted(D.q, W.q_norm, T * NH, HD, g.eps, s);
            dacan::kernels::rms_norm_weighted(D.k, W.k_norm, T * NKV, HD, g.eps, s);
            dacan::kernels::native_rope_apply(D.q, D.q, (int) (T * NH), (int) HD, (int) g.n_rot, scaling_, D.posq, s);
            dacan::kernels::native_rope_apply(D.k, D.k, (int) (T * NKV), (int) HD, (int) g.n_rot, scaling_, D.posk, s);
        }
        if (!dacan::m3::gpu_kv_store(D.k, T, (int) NKV, (int) HD, kv_k, W.kd, W.ks, np, s) ||
            !dacan::m3::gpu_kv_store(D.v, T, (int) NKV, (int) HD, kv_v, W.vd, W.vs, np, s))
            die("the K/V cache takes head_dim 128");
        if (msa_) {
            proj(D, W.iq, xin, D.iqo, E, IH * ID, T, s);
            proj(D, W.ik, xin, D.iko, E, ID, T, s);
            if (fused) {
                dacan::kernels::native_qsa_rms_norm_rope(D.iqo, (int) ID, W.iqn, D.iqo, (int) (T * IH), (int) ID, (int) g.n_rot,
                                                         g.eps, scaling_, D.posi, s);
                dacan::kernels::native_qsa_rms_norm_rope(D.iko, (int) ID, W.ikn, D.iko, T, (int) ID, (int) g.n_rot, g.eps, scaling_,
                                                         D.pos1, s);
            } else {
                dacan::kernels::rms_norm_weighted(D.iqo, W.iqn, T * IH, ID, g.eps, s);
                dacan::kernels::rms_norm_weighted(D.iko, W.ikn, T, ID, g.eps, s);
                dacan::kernels::native_rope_apply(D.iqo, D.iqo, (int) (T * IH), (int) ID, (int) g.n_rot, scaling_, D.posi, s);
                dacan::kernels::native_rope_apply(D.iko, D.iko, T, (int) ID, (int) g.n_rot, scaling_, D.pos1, s);
            }
            if (!dacan::m3::gpu_kv_store(D.iko, T, 1, (int) ID, kv_i, W.ikd, W.iks, np, s)) die("the index keys take 128");
        }
        if (ev) gpu_check(cudaEventRecord(D.t2, s), "event");
        const bool mma = att_mma_ && T > dacan::m3::split_max_t();
        if (sparse) {
            if (!dacan::m3::gpu_index_scores(D.iqo, W.ikd, W.iks, kv_i, D.bsc, T, (int) IH, (int) ID, (int) BS, np, max_blocks_,
                                             1.0f / std::sqrt((float) ID), s) ||
                !dacan::m3::gpu_index_topk(D.bsc, D.bsel, T, (int) IH, (int) BS, np, max_blocks_, (int) K, s) ||
                (!(mma && dacan::m3::gpu_attention_mma(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, (int) IH, (int) K, D.att, T,
                                                       (int) NH, (int) NKV, (int) HD, np, scale, s)) &&
                 !dacan::m3::gpu_attention_split(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, (int) IH, (int) K, D.part, D.att,
                                                 T, (int) NH, (int) NKV, (int) HD, np, scale, s) &&
                 !dacan::m3::gpu_sparse_attention(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, D.att, T, (int) NH, (int) NKV,
                                                  (int) IH, (int) K, (int) HD, (int) BS, np, scale, s)))
                die("the GPU MSA could not run (heads / blocks of 128, up to 4 index heads, top <= 32)");
        } else if (!(mma && dacan::m3::gpu_attention_mma(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, nullptr, 0, 0, D.att, T, (int) NH,
                                                         (int) NKV, (int) HD, np, scale, s)) &&
                   !dacan::m3::gpu_attention_split(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, nullptr, 0, 0, D.part, D.att, T, (int) NH,
                                                   (int) NKV, (int) HD, np, scale, s) &&
                   !dacan::m3::gpu_attention(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.att, T, (int) NH, (int) NKV, (int) HD, np,
                                             scale, s)) {
            die("the GPU attention takes head_dim 128 and the K/V caches f32, fp16, int8, k8v4, q4_0");
        }
        if (ev) gpu_check(cudaEventRecord(D.t3, s), "event");
        proj(D, W.wo, D.att, D.o, QD, E, T, s);
    }

    /// The shared expert / dense MLP of T rows on card D - its `ff` rows of gate / up (DACAN_M3_TP: the card's half) -
    /// from `xin` into `out` (down's columns of those rows: a part of the sum under DACAN_M3_TP)
    void ffn_rows(GDev& D, GLayer& W, const float* xin, int T, int64_t ff, float* out) {
        const Geo& g = g_;
        const int64_t E = g.n_embd;
        gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
        cudaStream_t s = D.s;
        proj(D, W.gate, xin, D.gt, E, ff, T, s);
        proj(D, W.up, xin, D.ut, E, ff, T, s);
        dacan::m3::gpu_swigluoai(D.gt, D.ut, D.gt, (int64_t) T * ff, g.alpha, g.limit, s);
        proj(D, W.down, D.gt, out, ff, E, T, s);
    }

    /// A decode step queued a layer ahead (26.10.2026, Vadim «Разбирайся дальше с движком»).  forward_gpu queues a
    /// layer's kernels only after the CPU's experts of the layer before - ~100 us of launches a layer while the card has
    /// nothing to run, 57 MoE layers - and waits for the card with an event.  Here each MoE layer's card hands its
    /// normalised x to the host through pinned memory and a counter (gpu_flag_out) that the host spins on, runs the
    /// shared expert and the cached picks, and then holds on the host's counter (gpu_flag_wait) until the CPU's experts
    /// are in pinned memory, adds them from there and goes straight on to the next layer, whose kernels thread 0 queued
    /// while the other threads ran this layer's experts (moe(): pipe_after_).  The cards' kernels, their inputs and
    /// their order are forward_gpu's: the same numbers.  A layer's x crosses to the next card over the bridge (a peer
    /// copy after an event) instead of through the host.  T <= kSpecMaxT (a decode step, a verify window).
    /// DACAN_M3_TP (tp_): every layer on both cards - x's card (tp_m_) normalises x, the helper (tp_h_) waits for that
    /// (evx) and reads it over the bridge, each runs its half of the heads (attn) into its o and x's card adds both (the
    /// helper's after evo); the feed-forward the same way into each card's o2, a MoE layer's halves added by back() with
    /// the CPU's experts and the cached picks (on their card, into its o2) after the helper's evp.  Every forward but the
    /// layer-major runs comes here then, a prompt chunk's rows too (T <= pipe_rows_): its x and experts cross the host by
    /// copies, not mapped reads.
    void forward_pipe(const int32_t* ids, int T, std::vector<float>* logits) {
        const Geo& g = g_;
        const int64_t E = g.n_embd, NL = g.n_layer;
        if (n_past_ + T > ctx_) die("context full: %lld + %d > %lld", (long long) n_past_, T, (long long) ctx_);
        kv_need(n_past_ + T);                            // the K/V arrays hold the positions (kv_resize, 27.10)
        if (T > pipe_rows_) die("forward_pipe takes up to %lld rows, %d asked", (long long) pipe_rows_, T);
        lm_restore();
        const bool chunk = T >= kWholeLayerTokens;       // a prompt chunk (DACAN_M3_TP): no cache hook, adapt_cache's count
        if (chunk) req_tokens_ += T;
        else adapt_cache();                              // the request's first decode step: the cache follows its prompt
        if (!chunk) cache_follow();                      // ... and every decode step: the answer's experts (27.10)
        cur_T_ = T;
        const double t_fwd = now_s();
        prof_ = Prof{};
        x_.assign((size_t) T * E, 0.0f);
        for (int t = 0; t < T; ++t) {
            const int32_t id = ids[t];
            if (id < 0 || id >= g.n_vocab) die("token id %d outside the vocabulary", id);
            g_q8_deq(m_.token_embd + (size_t) id * q8_row(E), x_.data() + (size_t) t * E, E);
        }
        // a card's heads: all of them, or (DACAN_M3_TP) its half of the query, K/V and index heads
        const int64_t NH = tp_ ? g.n_head / 2 : g.n_head, NKV = tp_ ? g.n_head_kv / 2 : g.n_head_kv;
        const int64_t IH = tp_ ? tp_ih_ : g.idx_heads;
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
        int cur = gl_[0].dev;                            // the card the queue has reached (DACAN_M3_TP: card 0 holds x)
        gpu_check(cudaSetDevice(gdev_[(size_t) cur].id), "cudaSetDevice");
        gpu_check(cudaMemcpyAsync(gdev_[(size_t) cur].x, x_.data(), (size_t) T * E * 4, cudaMemcpyHostToDevice, gdev_[(size_t) cur].s), "x");
        const unsigned base = pipe_seq_;                 // layer l's counters: base + l + 1
        pipe_seq_ += (unsigned) NL;
        volatile unsigned* fl = pipe_flags_;
        const bool mapped = T <= kSpecMaxT;              // x and the experts through mapped reads / writes, else copies
        auto attn = [&](GDev& D, GLayer& W, const float* xin, bool ev) { attn_rows(D, W, xin, T, n_past_, NH, NKV, IH, ev); };
        auto ffn = [&](GDev& D, GLayer& W, const float* xin, int64_t ff, float* out) { ffn_rows(D, W, xin, T, ff, out); };
        // a MoE layer's normalised x (D.xn) to the host: through the mapped buffer, or a copy and then the counter
        // 27.10.2026: a decode step's router on the card (the picks handed with x, gpu_router_rows)
        const bool pick_on_card = router_gpu_ && mapped && !(dbg_ & 256);
        auto hand_out = [&](GDev& D, int64_t l) {
            const unsigned v = base + (unsigned) l + 1;
            if (mapped) {
                dacan::m3::gpu_flag_out(D.xn, (int64_t) T * E, pipe_dxn_[(size_t) D.id], pipe_dflags_[(size_t) D.id], v, D.s);
            } else {
                gpu_check(cudaMemcpyAsync(pipe_xn_, D.xn, (size_t) T * E * 4, cudaMemcpyDeviceToHost, D.s), "xn down");
                dacan::m3::gpu_flag_out(D.xn, 0, pipe_dxn_[(size_t) D.id], pipe_dflags_[(size_t) D.id], v, D.s);
            }
        };
        // a layer's front: the attention, the normalised x (a MoE layer's to the host), the shared expert / dense MLP
        auto front = [&](int64_t l) {
            const Layer& L = m_.layers[(size_t) l];
            if (tp_) {
                GDev& A = gdev_[(size_t) tp_m_];
                GDev& B = gdev_[(size_t) tp_h_];
                GLayer& WA = gl_[(size_t) l];
                GLayer& WB = glb_[(size_t) l];
                const bool ev = prof_on_ && L.moe;
                gpu_check(cudaSetDevice(A.id), "cudaSetDevice");
                if (ev) gpu_check(cudaEventRecord(A.ta, A.s), "event");
                gpu_check(cudaMemcpyAsync(A.xn, A.x, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, A.s), "xn");
                dacan::kernels::rms_norm_weighted(A.xn, WA.attn_norm, T, E, g.eps, A.s);
                gpu_check(cudaEventRecord(A.evx, A.s), "event");
                gpu_check(cudaSetDevice(B.id), "cudaSetDevice");
                gpu_check(cudaStreamWaitEvent(B.s, A.evx, 0), "event wait");
                attn(A, WA, A.xn, ev);
                attn(B, WB, A.xn, false);
                gpu_check(cudaEventRecord(B.evo, B.s), "event");
                gpu_check(cudaSetDevice(A.id), "cudaSetDevice");
                gpu_check(cudaStreamWaitEvent(A.s, B.evo, 0), "event wait");
                dacan::m3::gpu_add_parts(A.x, A.o, B.o, nullptr, (int64_t) T * E, A.s);
                gpu_check(cudaMemcpyAsync(A.xn, A.x, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, A.s), "xn");
                dacan::kernels::rms_norm_weighted(A.xn, WA.ffn_norm, T, E, g.eps, A.s);
                if (L.moe) {                             // the event before the counter: done when the host sees it
                    if (pick_on_card && !dacan::m3::gpu_router_rows(A.xn, WA.rwd, WA.rbd, A.dlg, T, (int) g.n_expert, (int) E,
                                                                    (int) g.n_used, g.exp_scale, pipe_dsel_[(size_t) A.id],
                                                                    pipe_dwt_[(size_t) A.id], A.s))
                        die("the decode step's router on the card: up to 8 tokens, 128 experts, top 8");
                    if (prof_on_) gpu_check(cudaEventRecord(A.tb, A.s), "event");
                    hand_out(A, l);
                }
                gpu_check(cudaEventRecord(A.evx, A.s), "event");
                gpu_check(cudaSetDevice(B.id), "cudaSetDevice");
                gpu_check(cudaStreamWaitEvent(B.s, A.evx, 0), "event wait");
                ffn(A, WA, A.xn, L.ff / 2, A.o2);
                ffn(B, WB, A.xn, L.ff / 2, B.o2);
                if (!L.moe) {                            // a dense layer: its halves added now
                    gpu_check(cudaSetDevice(B.id), "cudaSetDevice");
                    gpu_check(cudaEventRecord(B.evp, B.s), "event");
                    gpu_check(cudaSetDevice(A.id), "cudaSetDevice");
                    gpu_check(cudaStreamWaitEvent(A.s, B.evp, 0), "event wait");
                    dacan::m3::gpu_add_parts(A.x, A.o2, B.o2, nullptr, (int64_t) T * E, A.s);
                    if (ds_active_ && ds_slot(l) >= 0) ds_capture(ds_slot(l), A.x, T, A.s);
                }
                return;
            }
            GLayer& W = gl_[(size_t) l];
            if (W.dev != cur) {
                GDev& P = gdev_[(size_t) cur];
                GDev& N = gdev_[(size_t) W.dev];
                gpu_check(cudaSetDevice(P.id), "cudaSetDevice");
                gpu_check(cudaEventRecord(P.esw, P.s), "event");
                gpu_check(cudaSetDevice(N.id), "cudaSetDevice");
                gpu_check(cudaStreamWaitEvent(N.s, P.esw, 0), "event wait");
                gpu_check(cudaMemcpyPeerAsync(N.x, N.id, P.x, P.id, (size_t) T * E * 4, N.s), "x to the next card");
                cur = W.dev;
            }
            GDev& D = gdev_[(size_t) cur];
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            cudaStream_t s = D.s;
            if (prof_on_ && L.moe) gpu_check(cudaEventRecord(D.ta, s), "event");
            gpu_check(cudaMemcpyAsync(D.xn, D.x, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
            dacan::kernels::rms_norm_weighted(D.xn, W.attn_norm, T, E, g.eps, s);
            attn(D, W, D.xn, prof_on_ && L.moe);
            dacan::kernels::add_inplace(D.x, D.o, T * E, s);
            gpu_check(cudaMemcpyAsync(D.xn, D.x, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
            dacan::kernels::rms_norm_weighted(D.xn, W.ffn_norm, T, E, g.eps, s);
            if (L.moe) {                                 // the event before the counter: done when the host sees it
                if (pick_on_card && !dacan::m3::gpu_router_rows(D.xn, W.rwd, W.rbd, D.dlg, T, (int) g.n_expert, (int) E,
                                                                (int) g.n_used, g.exp_scale, pipe_dsel_[(size_t) D.id],
                                                                pipe_dwt_[(size_t) D.id], s))
                    die("the decode step's router on the card: up to 8 tokens, 128 experts, top 8");
                if (prof_on_) gpu_check(cudaEventRecord(D.tb, s), "event");
                hand_out(D, l);
            }
            ffn(D, W, D.xn, L.ff, D.o);
            dacan::kernels::add_inplace(D.x, D.o, T * E, s);
            if (!L.moe && ds_active_ && ds_slot(l) >= 0) ds_capture(ds_slot(l), D.x, T, s);
        };
        // a MoE layer's back: x's card holds until the CPU's experts are in pinned memory and adds them (with, under
        // DACAN_M3_TP, both cards' feed-forward halves - the helper's after its evp, the cached picks in them)
        auto back = [&](int64_t l) {
            GDev& D = gdev_[(size_t) gl_[(size_t) l].dev];
            const float* cpu = pipe_do_[(size_t) D.id];
            if (tp_) {
                GDev& B = gdev_[(size_t) tp_h_];
                gpu_check(cudaSetDevice(B.id), "cudaSetDevice");
                gpu_check(cudaEventRecord(B.evp, B.s), "event");
            }
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
            dacan::m3::gpu_flag_wait(pipe_dflags_[(size_t) D.id] + 1, base + (unsigned) l + 1, D.s);
            if (!mapped) {                               // a prompt chunk's experts: up by a copy into a free scratch
                gpu_check(cudaMemcpyAsync(D.gt, pipe_o_, (size_t) T * E * 4, cudaMemcpyHostToDevice, D.s), "experts up");
                cpu = D.gt;
            }
            if (tp_) {
                GDev& B = gdev_[(size_t) tp_h_];
                gpu_check(cudaStreamWaitEvent(D.s, B.evp, 0), "event wait");
                dacan::m3::gpu_add_parts(D.x, D.o2, B.o2, cpu, (int64_t) T * E, D.s);
            } else {
                dacan::kernels::add_inplace(D.x, cpu, T * E, D.s);
            }
            if (ds_active_ && ds_slot(l) >= 0) ds_capture(ds_slot(l), D.x, T, D.s);
        };
        int64_t qd = 0;                                  // the layers whose fronts are queued
        auto fronts = [&] {                              // up to and with the next MoE layer (dense ones whole)
            while (qd < NL) {
                const bool moe_l = m_.layers[(size_t) qd].moe;
                front(qd++);
                if (moe_l) break;
            }
        };
        fronts();
        for (int64_t l = 0; l < NL; ++l) {
            beat(l);
            const Layer& L = m_.layers[(size_t) l];
            if (!L.moe) continue;                        // queued whole
            GDev& D = gdev_[(size_t) gl_[(size_t) l].dev];
            const unsigned seq = base + (unsigned) l + 1;
            double tw = now_s();
            while ((int) (fl[0] - seq) < 0) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
            std::atomic_thread_fence(std::memory_order_acquire);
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
            xn_.assign(pipe_xn_, pipe_xn_ + (size_t) T * E);
            xq_.resize((size_t) T * q8_row(E));
            quant_rows(xn_.data(), E, T, xq_.data());
            o_.assign((size_t) T * E, 0.0f);
            prof_.copy += now_s() - tc;
            if (cache_on_ && !chunk) {
                // the cached picks on their card (DACAN_M3_TP: either; x's card's normalised x, over the bridge on the helper), into
                // x on the layer's card, or (DACAN_M3_TP) into that card's feed-forward half for back() to add
                GDev& C = gdev_[(size_t) gl_[(size_t) l].cdev];
                // (27.10: the launcher thread runs it after this iteration's references are gone - the card, the layer
                // and x's card by pointer)
                gpu_hook_ = [&, Cp = &C, Dp = &D, Lp = &L](const std::vector<CachedPick>& picks) {
                    GDev& C = *Cp;
                    GDev& D = *Dp;
                    const Layer& L = *Lp;
                    const int64_t F = g.n_ff_exp;
                    const size_t gr = nv_row(E), q81 = (size_t) (E / 32) * 36;
                    cudaStream_t s = C.s;
                    gpu_check(cudaSetDevice(C.id), "cudaSetDevice");
                    // 27.10.2026: the layer's picks a stage a launch - gate|up of all, swigluoai and q8_1 of all, down of
                    // all, their sum into the layer's - 5 launches instead of 3 + 6 a pick (the launcher spent 220-340 us
                    // a layer at 60 % of the picks on the cards); the same values (iq_mmvq_batch, gpu_expert_combine).
                    // dbg 128: a pick at a time as before
                    if (!(dbg_ & 128) && picks.size() <= (size_t) dacan::kernels::kIqBatch) {
                        const size_t q81f = (size_t) (F / 32) * 36;
                        dacan::kernels::quantize_q8_1_rows(D.xn, T, E, C.cxq, s);
                        dacan::kernels::IqMmvqBatch bg{}, bd{};
                        dacan::kernels::IqSwigluBatch sw{};
                        dacan::m3::ExpertCombine cb{};
                        const int n = (int) picks.size();
                        for (int i = 0; i < n; ++i) {
                            const CachedPick& p = picks[(size_t) i];
                            const uint8_t* b = C.sptr[(size_t) p.slot];
                            bg.w[i] = b;
                            bg.x[i] = (const uint8_t*) C.cxq + (size_t) p.t * q81;
                            bg.y[i] = C.cgu + (size_t) i * 2 * F;
                            sw.sg[i] = L.s_gate[p.e];
                            sw.su[i] = L.s_up[p.e];
                            bd.w[i] = b + (size_t) 2 * F * gr;
                            bd.x[i] = (const uint8_t*) C.chqb + (size_t) i * q81f;
                            bd.y[i] = C.cdb + (size_t) i * E;
                            cb.t[i] = p.t;
                            cb.c[i] = L.s_down[p.e] * p.w;
                        }
                        dacan::kernels::iq_mmvq_batch(kTypeNvfp4, bg, n, (int) E, (int) (2 * F), s);
                        dacan::kernels::iq_swigluoai_q8_1_batch(C.cgu, sw, n, (int) F, g.alpha, g.limit, C.chqb, s);
                        dacan::kernels::iq_mmvq_batch(kTypeNvfp4, bd, n, (int) F, (int) E, s);
                        dacan::m3::gpu_expert_combine(tp_ ? C.o2 : C.x, C.cdb, cb, n, E, T, s);
                        prof_.cached += (double) picks.size();
                        return;
                    }
                    gpu_check(cudaMemsetAsync(C.o3, 0, (size_t) T * E * 4, s), "o3");
                    dacan::kernels::quantize_q8_1_rows(D.xn, T, E, C.cxq, s);
                    for (const CachedPick& p : picks) {
                        const uint8_t* b = C.sptr[(size_t) p.slot];
                        const void* xq = (const uint8_t*) C.cxq + (size_t) p.t * q81;
                        dacan::kernels::iq_mmvq(kTypeNvfp4, b, xq, C.cg, (int) E, (int) F, 1, s);
                        dacan::kernels::iq_mmvq(kTypeNvfp4, b + (size_t) F * gr, xq, C.cu, (int) E, (int) F, 1, s);
                        dacan::m3::gpu_swigluoai_scaled(C.cg, C.cu, C.ch, F, L.s_gate[p.e], L.s_up[p.e], g.alpha, g.limit, s);
                        dacan::kernels::quantize_q8_1_rows(C.ch, 1, F, C.chq, s);
                        dacan::kernels::iq_mmvq(kTypeNvfp4, b + (size_t) 2 * F * gr, C.chq, C.cd, (int) F, (int) E, 1, s);
                        dacan::m3::gpu_axpy(C.o3 + (size_t) p.t * E, C.cd, L.s_down[p.e] * p.w, E, s);
                    }
                    dacan::kernels::add_inplace(tp_ ? C.o2 : C.x, C.o3, T * E, s);
                    prof_.cached += (double) picks.size();
                };
            }
            pipe_after_ = [&, l] {
                back(l);
                fronts();
            };
            gpu_picks_ = pick_on_card;
            moe(L, l, T);
            gpu_picks_ = false;
            gpu_hook_ = nullptr;
            pipe_after_ = nullptr;
            tw = now_s();
            std::memcpy(pipe_o_, o_.data(), (size_t) T * E * 4);
            std::atomic_thread_fence(std::memory_order_release);
            fl[1] = seq;
            prof_.copy += now_s() - tw;
        }
        if (launcher_) {                                 // the launcher's last jobs queued before the head (27.10)
            launcher_->idle();
            prof_.enq += (double) enq_ns_.exchange(0, std::memory_order_relaxed) * 1e-9;
        }
        // the head and DSpark's final rows on the last card (x's card under DACAN_M3_TP; another card's x would be read over
        // the bridge after its evx)
        GDev& H = gdev_.back();
        const float* xh = gdev_[(size_t) cur].x;
        if (tp_ && &gdev_[(size_t) tp_m_] != &H) {
            GDev& A = gdev_[(size_t) tp_m_];
            gpu_check(cudaSetDevice(A.id), "cudaSetDevice");
            gpu_check(cudaEventRecord(A.evx, A.s), "event");
            gpu_check(cudaSetDevice(H.id), "cudaSetDevice");
            gpu_check(cudaStreamWaitEvent(H.s, A.evx, 0), "event wait");
            xh = A.x;
        } else if (!tp_ && &gdev_[(size_t) cur] != &H) {
            die("the head is on the last card, the last layer is not");
        }
        gpu_check(cudaSetDevice(H.id), "cudaSetDevice");
        if (ds_active_) {                                // DSpark: the final post-norm rows
            const int C = std::min(T, kDsCap);
            gpu_check(cudaMemcpyAsync(H.o, xh + (size_t) (T - C) * E, (size_t) C * E * 4, cudaMemcpyDefault, H.s), "x");
            dacan::kernels::rms_norm_weighted(H.o, out_norm_, C, E, g.eps, H.s);
            ds_capture(kDsFeat - 1, H.o, C, H.s);
            ds_cap_pos_ = n_past_ + T - C;
            ds_cap_n_ = C;
        }
        n_past_ += T;
        if (!logits) {
            for (GDev& Dv : gdev_) {
                gpu_check(cudaSetDevice(Dv.id), "cudaSetDevice");
                gpu_check(cudaStreamSynchronize(Dv.s), "sync");
            }
            prof_line(T, t_fwd);
            return;
        }
        const int nr = std::clamp(logit_rows_, 1, T);
        gpu_check(cudaMemcpyAsync(H.xn, xh + (size_t) (T - nr) * E, (size_t) nr * E * 4, cudaMemcpyDefault, H.s), "x last");
        dacan::kernels::rms_norm_weighted(H.xn, out_norm_, nr, E, g.eps, H.s);
        mmvq(out_w_, H.xn, d_logits_, E, g.n_vocab, nr, H.q81, H.s);
        logits->resize((size_t) nr * g.n_vocab);
        gpu_check(cudaMemcpyAsync(logits->data(), d_logits_, (size_t) nr * g.n_vocab * 4, cudaMemcpyDeviceToHost, H.s), "logits");
        gpu_check(cudaStreamSynchronize(H.s), "sync");
        prof_line(T, t_fwd);
    }

    void forward_gpu(const int32_t* ids, int T, std::vector<float>* logits, std::vector<float>* dump) {
        if (tp_) {                                       // DACAN_M3_TP: the layers on both cards - forward_pipe alone
            if (dump || verbose || layers_limit > 0) die("--dump, --verbose and --layers take DACAN_M3_TP=0");
            forward_pipe(ids, T, logits);
            return;
        }
        if (pipe_ok_ && !(dbg_ & 1) && T <= kSpecMaxT && !dump && !verbose && layers_limit <= 0) {
            forward_pipe(ids, T, logits);
            return;
        }
        const Geo& g = g_;
        const int64_t E = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv;
        const int64_t QD = NH * HD, KD = NKV * HD;
        if (n_past_ + T > ctx_) die("context full: %lld + %d > %lld", (long long) n_past_, T, (long long) ctx_);
        kv_need(n_past_ + T);                            // the K/V arrays hold the positions (kv_resize, 27.10)
        lm_restore();                                    // after a prompt's layer-major runs: the cache whole again
        if (T >= kWholeLayerTokens) req_tokens_ += T;    // a prompt chunk (adapt_cache's threshold)
        else adapt_cache();                              // the request's first decode step: the cache follows its prompt
        if (T < kWholeLayerTokens) cache_follow();       // ... and every decode step: the answer's experts (27.10)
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
            // a chunk: the tensor-core kernel first (att_mma_), then the split (a few tokens) and grouped / per-head ones
            const bool mma = att_mma_ && T > dacan::m3::split_max_t();
            if (sparse) {
                if (!dacan::m3::gpu_index_scores(D.iqo, W.ikd, W.iks, kv_i, D.bsc, T, (int) IH, (int) ID, (int) BS, n_past_,
                                                 max_blocks_, 1.0f / std::sqrt((float) ID), s) ||
                    !dacan::m3::gpu_index_topk(D.bsc, D.bsel, T, (int) IH, (int) BS, n_past_, max_blocks_, (int) K, s) ||
                    (!(mma && dacan::m3::gpu_attention_mma(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, (int) IH, (int) K, D.att,
                                                           T, (int) NH, (int) NKV, (int) HD, n_past_, scale, s)) &&
                     !dacan::m3::gpu_attention_split(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, (int) IH, (int) K, D.part,
                                                     D.att, T, (int) NH, (int) NKV, (int) HD, n_past_, scale, s) &&
                     !dacan::m3::gpu_sparse_attention(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, D.att, T, (int) NH,
                                                      (int) NKV, (int) IH, (int) K, (int) HD, (int) BS, n_past_, scale, s)))
                    die("the GPU MSA could not run (heads / blocks of 128, up to 4 index heads, top <= 32)");
            } else if (!(mma && dacan::m3::gpu_attention_mma(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, nullptr, 0, 0, D.att, T,
                                                             (int) NH, (int) NKV, (int) HD, n_past_, scale, s)) &&
                       !dacan::m3::gpu_attention_split(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, nullptr, 0, 0, D.part, D.att, T,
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
                            const uint8_t* b = D.sptr[(size_t) p.slot];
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
            if (ds_active_ && ds_slot(l) >= 0) ds_capture(ds_slot(l), D.x, T, s);   // DSpark: a layer its context reads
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
        if (ds_active_ && n_run == g.n_layer) {              // DSpark: the final post-norm rows (D.o is free after the last layer)
            GDev& P = gdev_[(size_t) cur];
            const int C = std::min(T, kDsCap);
            gpu_check(cudaMemcpyAsync(P.o, P.x + (size_t) (T - C) * E, (size_t) C * E * 4, cudaMemcpyDeviceToDevice, P.s), "x");
            dacan::kernels::rms_norm_weighted(P.o, out_norm_, C, E, g.eps, P.s);
            ds_capture(kDsFeat - 1, P.o, C, P.s);
            ds_cap_pos_ = n_past_ + T - C;
            ds_cap_n_ = C;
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
        // the last token's logits; a verify window's: every position's (logit_rows_)
        const int nr = std::clamp(logit_rows_, 1, T);
        gpu_check(cudaMemcpyAsync(D.xn, D.x + (size_t) (T - nr) * E, (size_t) nr * E * 4, cudaMemcpyDeviceToDevice, D.s), "x last");
        dacan::kernels::rms_norm_weighted(D.xn, out_norm_, nr, E, g.eps, D.s);
        mmvq(out_w_, D.xn, d_logits_, E, g.n_vocab, nr, D.q81, D.s);
        logits->resize((size_t) nr * g.n_vocab);
        gpu_check(cudaMemcpyAsync(logits->data(), d_logits_, (size_t) nr * g.n_vocab * 4, cudaMemcpyDeviceToHost, D.s), "logits");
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
        // a card's heads (DACAN_M3_TP: its half; the run's positions for them)
        const int64_t E = g.n_embd, HD = g.head_dim, NH = tp_ ? g.n_head / 2 : g.n_head, NKV = tp_ ? g.n_head_kv / 2 : g.n_head_kv;
        const int64_t QD = NH * HD, KD = NKV * HD, X = g.n_expert, KU = g.n_used;
        if (n_past_ + T > ctx_) die("context full: %lld + %d > %lld", (long long) n_past_, T, (long long) ctx_);
        kv_need(n_past_ + T);                            // the K/V arrays hold the positions (kv_resize, 27.10)
        if (T > lm_tokens_) die("a layer-major run of %d tokens, its buffers hold %d", T, lm_tokens_);
        cur_T_ = T;
        const double t_fwd = now_s();
        lprof_ = LmProf{};
        req_tokens_ += T;                                // adapt_cache's threshold
        lm_borrow();                                     // the expert caches' lent tails carry the run's buffers
        x_.assign((size_t) T * E, 0.0f);
        for (int t = 0; t < T; ++t) {
            const int32_t id = ids[t];
            if (id < 0 || id >= g.n_vocab) die("token id %d outside the vocabulary", id);
            g_q8_deq(m_.token_embd + (size_t) id * q8_row(E), x_.data() + (size_t) t * E, E);
        }
        const int64_t IH = tp_ ? tp_ih_ : g.idx_heads, ID = g.idx_dim, BS = g.idx_block, K = g.idx_topk;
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
                if (tp_) {     // DACAN_M3_TP: the helper's positions, then the sub-chunk's halves on both cards (forward_pipe's)
                    GDev& B = gdev_[(size_t) tp_h_];
                    GLayer& WB = glb_[(size_t) l];
                    gpu_check(cudaSetDevice(B.id), "cudaSetDevice");
                    gpu_check(cudaMemcpyAsync(B.posq, lm_posq_.data() + (size_t) s0 * NH, (size_t) Ts * NH * sizeof(int),
                                              cudaMemcpyHostToDevice, B.s), "pos");
                    gpu_check(cudaMemcpyAsync(B.posk, lm_posk_.data() + (size_t) s0 * NKV, (size_t) Ts * NKV * sizeof(int),
                                              cudaMemcpyHostToDevice, B.s), "pos");
                    if (msa_) {
                        gpu_check(cudaMemcpyAsync(B.posi, lm_posi_.data() + (size_t) s0 * IH, (size_t) Ts * IH * sizeof(int),
                                                  cudaMemcpyHostToDevice, B.s), "pos");
                        gpu_check(cudaMemcpyAsync(B.pos1, lm_pos1_.data() + (size_t) s0, (size_t) Ts * sizeof(int),
                                                  cudaMemcpyHostToDevice, B.s), "pos");
                    }
                    gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
                    gpu_check(cudaMemcpyAsync(D.xn, xr, (size_t) Ts * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
                    dacan::kernels::rms_norm_weighted(D.xn, W.attn_norm, Ts, E, g.eps, s);
                    gpu_check(cudaEventRecord(D.evx, s), "event");
                    gpu_check(cudaSetDevice(B.id), "cudaSetDevice");
                    gpu_check(cudaStreamWaitEvent(B.s, D.evx, 0), "event wait");
                    attn_rows(D, W, D.xn, Ts, np, NH, NKV, IH, false);
                    attn_rows(B, WB, D.xn, Ts, np, NH, NKV, IH, false);
                    gpu_check(cudaEventRecord(B.evo, B.s), "event");
                    gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
                    gpu_check(cudaStreamWaitEvent(s, B.evo, 0), "event wait");
                    dacan::m3::gpu_add_parts(xr, D.o, B.o, nullptr, (int64_t) Ts * E, s);
                    gpu_check(cudaMemcpyAsync(D.xn, xr, (size_t) Ts * E * 4, cudaMemcpyDeviceToDevice, s), "xn");
                    dacan::kernels::rms_norm_weighted(D.xn, W.ffn_norm, Ts, E, g.eps, s);
                    if (L.moe) {
                        if (!dacan::m3::gpu_router(D.xn, W.rw, W.rb, D.llg, Ts, (int) X, (int) E, (int) KU, g.exp_scale,
                                                   D.lsel + (size_t) s0 * KU, D.lwt + (size_t) s0 * KU, s))
                            die("the GPU router takes up to 128 experts, top 8");
                        dacan::kernels::f32_to_f16_bulk(D.xn, D.lxn + (size_t) s0 * E, (int64_t) Ts * E, s);
                    }
                    gpu_check(cudaEventRecord(D.evx, s), "event");
                    gpu_check(cudaSetDevice(B.id), "cudaSetDevice");
                    gpu_check(cudaStreamWaitEvent(B.s, D.evx, 0), "event wait");
                    ffn_rows(D, W, D.xn, Ts, L.ff / 2, D.o2);
                    ffn_rows(B, WB, D.xn, Ts, L.ff / 2, B.o2);
                    gpu_check(cudaEventRecord(B.evp, B.s), "event");
                    gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
                    gpu_check(cudaStreamWaitEvent(s, B.evp, 0), "event wait");
                    dacan::m3::gpu_add_parts(xr, D.o2, B.o2, nullptr, (int64_t) Ts * E, s);
                    continue;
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
                const bool mma = att_mma_ && Ts > dacan::m3::split_max_t();
                if (sparse) {
                    if (!dacan::m3::gpu_index_scores(D.iqo, W.ikd, W.iks, kv_i, D.bsc, Ts, (int) IH, (int) ID, (int) BS, np,
                                                     max_blocks_, 1.0f / std::sqrt((float) ID), s) ||
                        !dacan::m3::gpu_index_topk(D.bsc, D.bsel, Ts, (int) IH, (int) BS, np, max_blocks_, (int) K, s) ||
                        (!(mma && dacan::m3::gpu_attention_mma(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, (int) IH, (int) K,
                                                               D.att, Ts, (int) NH, (int) NKV, (int) HD, np, scale, s)) &&
                         !dacan::m3::gpu_attention_split(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, (int) IH, (int) K, D.part,
                                                         D.att, Ts, (int) NH, (int) NKV, (int) HD, np, scale, s) &&
                         !dacan::m3::gpu_sparse_attention(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, D.bsel, D.att, Ts, (int) NH,
                                                          (int) NKV, (int) IH, (int) K, (int) HD, (int) BS, np, scale, s)))
                        die("the GPU MSA could not run (heads / blocks of 128, up to 4 index heads, top <= 32)");
                } else if (!(mma && dacan::m3::gpu_attention_mma(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, nullptr, 0, 0, D.att, Ts,
                                                                 (int) NH, (int) NKV, (int) HD, np, scale, s)) &&
                           !dacan::m3::gpu_attention_split(D.q, W.kd, W.ks, kv_k, W.vd, W.vs, kv_v, nullptr, 0, 0, D.part, D.att, Ts,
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
            if (ds_active_ && ds_slot(l) >= 0) ds_capture(ds_slot(l), D.lx, T, s);   // DSpark: a layer its context reads
            if (dump) {
                gpu_check(cudaMemcpyAsync(dump->data() + (size_t) (l * E), D.lx + (size_t) (T - 1) * E, (size_t) E * 4,
                                          cudaMemcpyDeviceToHost, s), "x dump");
                gpu_check(cudaStreamSynchronize(s), "sync");
            }
        }
        n_past_ += T;
        GDev& D = gdev_[(size_t) cur];
        if (logits && n_run == g.n_layer) {
            // the head on the last card (DACAN_M3_TP: x's last row from card 0 over the bridge, after its evx)
            GDev& H = gdev_.back();
            if (tp_) {
                gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
                gpu_check(cudaEventRecord(D.evx, D.s), "event");
                gpu_check(cudaSetDevice(H.id), "cudaSetDevice");
                gpu_check(cudaStreamWaitEvent(H.s, D.evx, 0), "event wait");
            } else if (&D != &H) {
                die("the head is on the last card, the last layer is not");
            }
            gpu_check(cudaMemcpyAsync(H.xn, D.lx + (size_t) (T - 1) * E, (size_t) E * 4, cudaMemcpyDefault, H.s), "x last");
            dacan::kernels::rms_norm_weighted(H.xn, out_norm_, 1, E, g.eps, H.s);
            mmvq(out_w_, H.xn, d_logits_, E, g.n_vocab, 1, H.q81, H.s);
            logits->resize((size_t) g.n_vocab);
            gpu_check(cudaMemcpyAsync(logits->data(), d_logits_, (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost, H.s), "logits");
            if (tp_) {                                   // DSpark's in-place norm below waits for the head's copy of the row
                gpu_check(cudaEventRecord(H.evx, H.s), "event");
                gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
                gpu_check(cudaStreamWaitEvent(D.s, H.evx, 0), "event wait");
            }
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
        } else if (logits) {
            logits->assign((size_t) g.n_vocab, 0.0f);
        }
        if (ds_active_ && n_run == g.n_layer) {              // DSpark: the final post-norm rows, in place (the head took its row)
            const int C = std::min(T, kDsCap);
            float* xr = D.lx + (size_t) (T - C) * E;
            dacan::kernels::rms_norm_weighted(xr, out_norm_, C, E, g.eps, D.s);
            ds_capture(kDsFeat - 1, xr, C, D.s);
            ds_cap_pos_ = n_past_ - C;                   // n_past_ has moved past the run
            ds_cap_n_ = C;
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
        if (!req_cnt_.empty())                              // the request's picks (adapt_cache)
            for (int64_t e = 0; e < X; ++e) req_cnt_[(size_t) (l * X + e)] += (uint64_t) cnt[(size_t) e];
        gpu_check(cudaMemcpyAsync(D.lrows, lm_rows_h_.data(), np * sizeof(int), cudaMemcpyHostToDevice, s), "rows up");
        gpu_check(cudaMemcpyAsync(D.lrw, lm_rw_h_.data(), np * sizeof(float), cudaMemcpyHostToDevice, s), "row weights up");
        // the experts: the ones cached on this card here; the streamed ones split with the other card when the two are
        // peers over NVLink (every other one: each card's own PCIe link carries its half) - the other card gets the run's
        // x (lxn) and the rows over the bridge, sums its share into its own lx, and this card adds that over the bridge
        GDev* O = lm_peer_ && gdev_.size() == 2 ? &gdev_[(size_t) (&D == &gdev_[0] ? 1 : 0)] : nullptr;
        // DACAN_M3_TP: a layer's cached experts may sit on the other card (W.cdev) - they run there with its streamed share
        const bool cached_there = O && W.cdev == O->id;
        // the streamed ones by the cards' copy rates (lm_init's probe; equal rates: every other one)
        const double share = O && O->id < 2 && D.id < 2 ? lm_bw_[O->id] / (lm_bw_[D.id] + lm_bw_[O->id]) : 0.0;
        double acc = 0.0;
        std::vector<int> cached, mine, theirs;
        for (int64_t e = 0; e < X; ++e) {
            if (!cnt[(size_t) e]) continue;
            if (cache_on_ && cslot_[(size_t) (l * X + e)] >= 0) {
                cached.push_back((int) e);
                continue;
            }
            acc += share;
            if (O && acc >= 1.0 - 1e-9) {
                acc -= 1.0;
                theirs.push_back((int) e);
            } else {
                mine.push_back((int) e);
            }
        }
        const bool other = O && (!theirs.empty() || (cached_there && !cached.empty()));
        if (other) {
            gpu_check(cudaSetDevice(O->id), "cudaSetDevice");
            gpu_check(cudaStreamWaitEvent(O->s, W.lev[1], 0), "event wait");
            gpu_check(cudaMemcpyAsync(O->lrows, lm_rows_h_.data(), np * sizeof(int), cudaMemcpyHostToDevice, O->s), "rows up");
            gpu_check(cudaMemcpyAsync(O->lrw, lm_rw_h_.data(), np * sizeof(float), cudaMemcpyHostToDevice, O->s), "row weights up");
            gpu_check(cudaMemcpyPeerAsync(O->lxn, O->id, D.lxn, D.id, (size_t) T * E * 2, O->s), "x to the other card");
            gpu_check(cudaMemsetAsync(O->lx, 0, (size_t) T * E * 4, O->s), "partial sum");
            if (cached_there)
                for (int e : cached)
                    expert_gpu(*O, l, e, O->sptr[(size_t) cslot_[(size_t) (l * X + e)]], off[(size_t) e],
                               cnt[(size_t) e]);
            lm_stream_experts(*O, l, theirs, off, cnt);
            gpu_check(cudaEventRecord(O->ev_ep, O->s), "event");
            gpu_check(cudaSetDevice(D.id), "cudaSetDevice");
        }
        if (!cached_there)
            for (int e : cached)
                expert_gpu(D, l, e, D.sptr[(size_t) cslot_[(size_t) (l * X + e)]], off[(size_t) e], cnt[(size_t) e]);
        lm_stream_experts(D, l, mine, off, cnt);
        if (other) {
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
                long long swaps = 0;                     // cache_follow's swaps since the last line
#if defined(DACAN_M3_CUDA)
                swaps = (long long) (cswaps_ - cswaps_prev_);
                cswaps_prev_ = cswaps_;
#endif
                std::fprintf(stderr, "dacan (minimax_m3): decode %d at %lld: %.2f s, %.1f t/s = waiting for the cards %.2f "
                             "(their attention part %.2f: q/k/v %.2f, keys %.2f, attention %.2f, out %.2f; enqueued in %.2f) + "
                             "experts %.2f (router %.2f, gate/up %.2f in work %.0f%%, down %.2f in work %.0f%%, sum %.2f; the cards ran %.0f of the picks, "
                             "%lld swaps) + copies %.2f + the rest %.2f\n",
                             dec_n_, (long long) n_past_, dec_all_, dec_n_ / dec_all_, p.wait, p.gpu, p.g_qkv, p.g_keys, p.g_att,
                             p.gpu - p.g_qkv - p.g_keys - p.g_att, p.enq, ex, p.router, p.gu,
                             100.0 * p.gu_work / (p.gu * nt + 1e-12), p.down, 100.0 * p.down_work / (p.down * nt + 1e-12),
                             p.comb, p.cached, swaps, p.copy, dec_all_ - p.wait - ex - p.copy);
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
    /// DACAN_M3_TP=1 (26.10.2026, Vadim «давай» on both cards on every layer, «зато в vllm давал»): every layer's
    /// attention and shared expert / dense MLP split over the two cards by heads and by the feed-forward's rows - x's card
    /// tp_m_ (the faster host link, measured at the start; gl_) holds x and the first half of the query, K/V and index heads,
    /// of wq / wk / wv / iq's rows, of wo's columns and of gate / up's rows and down's columns; the helper tp_h_ (glb_) the
    /// second half, reading x's card's normalised x over NVLink; x's card adds both halves (the helper's read over the
    /// bridge, 2.6 us an exchange measured).  The K/V of a card's heads on that card; the index keys on both.
    bool tp_ = false;
    std::vector<GLayer> glb_;
    int64_t tp_ih_ = 0;                                  // a card's index heads (half of them, or all when one)
    // the card holding x (init_gpu: the faster host link - 26.10 .105's slot B card came up on one PCIe lane after a
    // reboot) and the helper card; the head and DSpark stay on the last card
    int tp_m_ = 0, tp_h_ = 0;
    /// the layer-major path: each card's measured host-to-card copy rate (GB/s) - the streamed experts split by it
    double lm_bw_[2] = {1.0, 1.0};
    // forward_pipe's handover: [0] the counter a card sets when a layer's normalised x is in pipe_xn_, [1] the one the
    // host sets when the layer's experts are in pipe_o_ (pinned, mapped); the cards' addresses of them
    unsigned* pipe_flags_ = nullptr;
    float *pipe_xn_ = nullptr, *pipe_o_ = nullptr;
    std::vector<unsigned*> pipe_dflags_;
    std::vector<float*> pipe_dxn_, pipe_do_;
    /// 27.10.2026: a decode step's router on the layer's card (gpu_router_rows; DACAN_M3_ROUTER_GPU=0 / dbg 256: the
    /// CPU's) - its picks and weights [T][K] in mapped memory, handed with x; gpu_picks_: moe() takes them
    int32_t* pipe_sel_ = nullptr;
    float* pipe_wt_ = nullptr;
    std::vector<int*> pipe_dsel_;
    std::vector<float*> pipe_dwt_;
    bool router_gpu_ = false;
    bool gpu_picks_ = false;
    unsigned pipe_seq_ = 0;
    bool pipe_ok_ = false;
    int64_t pipe_rows_ = 0;                              // the rows pipe_xn_ / pipe_o_ hold
    dacan::m3::KvFmt kv_i = dacan::m3::KvFmt::I8;   // MSA's index-key cache (init_gpu: F32 / F16 as K, else int8)
    int64_t max_blocks_ = 0;                          // the context's blocks of idx_block (the score buffer's width)
    void* out_w_ = nullptr;
    float* out_norm_ = nullptr;
    float* d_logits_ = nullptr;
    dacan::kernels::RopeScaling scaling_;

    // ---- DSpark (ds_init): the draft head's weights on card ds_dev_ (the last), its context ring, the pass's buffers
    static constexpr int kDsLayers = 5, kDsW = 4096, kDsRank = 256, kDsFeat = 5, kDsFF = 12288, kDsCap = 4096;
    static constexpr int32_t kDsMask = 200058;          // the mask (noise) token of the block's draft slots
    static constexpr float kDsEps = 1e-6f;
    static constexpr int kDsTarget[kDsFeat] = {3, 17, 31, 45, 59};   // the last one is the final post-norm state
    struct DsLayer {
        void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *wg = nullptr, *wu = nullptr, *wd = nullptr;
        float *n_in = nullptr, *n_post = nullptr, *qn = nullptr, *kn = nullptr;   // (1 + w): Gemma RMSNorm
        float *kr = nullptr, *vr = nullptr;              // the context's K / V [kDsW][n_kv][128], a slot per position % kDsW
    };
    struct DsTensor {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t off = 0, end = 0;
    };
    bool ds_on_ = false;
    int ds_dev_ = -1;
    std::vector<DsLayer> ds_l_;
    void *ds_fc_ = nullptr, *ds_w2_ = nullptr;           // fc [E][5E], the Markov head's W2 [vocab][256] (Q8_0)
    float *ds_hn_ = nullptr, *ds_fn_ = nullptr;          // hidden_norm, the final norm (1 + w)
    std::vector<uint16_t> ds_w1_;                        // the Markov head's W1 [vocab][256], BF16 on the host
    uint16_t* ds_w1d_ = nullptr;                         // ... and on the card (the Markov steps)
    std::vector<float> ds_cw_;                           // the confidence head [E + 256] and its bias
    float ds_cb_ = 0.0f;
    int* ds_rpos_ = nullptr;                             // the position each ring slot holds (-1: none)
    float *ds_x_ = nullptr, *ds_xn_ = nullptr, *ds_o_ = nullptr, *ds_c_ = nullptr, *ds_cat_ = nullptr, *ds_q_ = nullptr;
    float *ds_att_ = nullptr, *ds_kb_ = nullptr, *ds_vb_ = nullptr, *ds_g_ = nullptr, *ds_u_ = nullptr, *ds_sc_ = nullptr;
    int *ds_posq_ = nullptr, *ds_posk_ = nullptr, *ds_pos1_ = nullptr;
    int *ds_tok_ = nullptr, *ds_part_ = nullptr;         // the Markov steps' tokens [anchor, d1 .. d7] and their scratch
    bool ds_active_ = false;                             // this request drafts with DSpark: capture and commit (serve)
    uint8_t* ds_q81_ = nullptr;                          // MMVQ's activations for inputs up to 5E wide
    float* ds_cap_ = nullptr;                            // pinned [kDsFeat][kDsCap][E]: the last forward's target states
    int64_t ds_cap_pos_ = 0;                             // the position of the captured first row
    int ds_cap_n_ = 0;                                   // and how many rows
    int64_t ds_need_from_ = 0;                           // run() commits rows from this position on (ds_prompt_end)
    std::vector<float> ds_h_;                            // the draft's final hidden states on the host (confidence head)
    double ds_time_ = 0.0;                               // seconds in the draft's passes and commits
    double ds_t_pass_ = 0.0, ds_t_markov_ = 0.0, ds_t_commit_ = 0.0;   // ... by part (ds_parts)
    dacan::kernels::RopeScaling ds_rope_;

    /// The draft's own products (its pass, its commits) in MMVQ's faster multi-column layout, equal to a single column
    /// only to float rounding - which a draft may be; the verify keeps the exact layout (its window's rows must be a
    /// single token's bit for bit).  Measured 26.10 18:4x: the pass of 7 rows over 3.1 GB took 14-17 ms (~200 GB/s).
    struct DsFastMmvq {
        const bool was = dacan::kernels::native_mmvq_multi_exact();
        DsFastMmvq() { dacan::kernels::native_mmvq_set_multi_exact(false); }
        ~DsFastMmvq() { dacan::kernels::native_mmvq_set_multi_exact(was); }
        DsFastMmvq(const DsFastMmvq&) = delete;
        DsFastMmvq& operator=(const DsFastMmvq&) = delete;
    };
    static float bf16_f(const uint16_t* p, int64_t i) {
        const uint32_t u = (uint32_t) p[i] << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    /// rows x cols of MXFP8 (E4M3 codes `w`, a power-of-two E8M0 scale per 32 in `sc`) or of BF16 (`b`) as Q8_0 rows
    static std::vector<uint8_t> ds_q8_rows(const uint8_t* w, const uint8_t* sc, const uint16_t* b, int64_t rows, int64_t cols) {
        static const std::array<float, 256> e4m3 = [] {
            std::array<float, 256> t{};
            for (int v = 0; v < 256; ++v) {
                const int e = (v >> 3) & 15, m = v & 7;
                float x = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
                if (e == 15 && m == 7) x = 0.0f;         // NaN in E4M3FN: never a weight
                t[(size_t) v] = (v & 0x80) ? -x : x;
            }
            return t;
        }();
        std::vector<uint8_t> out((size_t) rows * q8_row(cols));
        par(rows, [&](int64_t r0, int64_t r1) {
            std::vector<float> f((size_t) cols);
            for (int64_t r = r0; r < r1; ++r) {
                if (b) {
                    for (int64_t c = 0; c < cols; ++c) f[(size_t) c] = bf16_f(b, r * cols + c);
                } else {
                    for (int64_t c = 0; c < cols; ++c) {
                        const uint8_t s = sc[(size_t) (r * (cols / 32) + c / 32)];
                        f[(size_t) c] = e4m3[w[(size_t) (r * cols + c)]] * (s == 255 ? 0.0f : std::ldexp(1.0f, (int) s - 127));
                    }
                }
                g_q8_quant(f.data(), out.data() + (size_t) r * q8_row(cols), cols);
            }
        });
        return out;
    }
    /// The safetensors header: name -> dtype, shape, data offsets (after the header)
    static std::map<std::string, DsTensor> ds_header(const std::string& h) {
        std::map<std::string, DsTensor> out;
        auto ints = [](const std::string& s) {
            std::vector<int64_t> v;
            for (size_t i = 0; i < s.size();) {
                if (std::isdigit((unsigned char) s[i])) {
                    size_t j = i;
                    while (j < s.size() && std::isdigit((unsigned char) s[j])) ++j;
                    v.push_back(std::stoll(s.substr(i, j - i)));
                    i = j;
                } else {
                    ++i;
                }
            }
            return v;
        };
        size_t i = h.find('{');
        if (i == std::string::npos) return out;
        ++i;
        for (;;) {
            const size_t q0 = h.find('"', i);
            if (q0 == std::string::npos) break;
            const size_t q1 = h.find('"', q0 + 1);
            const size_t b0 = q1 == std::string::npos ? q1 : h.find('{', q1);
            const size_t b1 = b0 == std::string::npos ? b0 : h.find('}', b0);
            if (b1 == std::string::npos) break;
            const std::string key = h.substr(q0 + 1, q1 - q0 - 1), obj = h.substr(b0, b1 - b0 + 1);
            i = b1 + 1;
            if (key == "__metadata__") continue;
            DsTensor t;
            size_t d = obj.find("\"dtype\"");
            if (d != std::string::npos) {
                d = obj.find('"', obj.find(':', d) + 1);
                t.dtype = obj.substr(d + 1, obj.find('"', d + 1) - d - 1);
            }
            const size_t s0 = obj.find('[', obj.find("\"shape\"")), s1 = obj.find(']', s0);
            if (s0 != std::string::npos && s1 != std::string::npos) t.shape = ints(obj.substr(s0, s1 - s0));
            const size_t o0 = obj.find('[', obj.find("\"data_offsets\"")), o1 = obj.find(']', o0);
            if (o0 != std::string::npos && o1 != std::string::npos) {
                const std::vector<int64_t> o = ints(obj.substr(o0, o1 - o0));
                if (o.size() == 2) {
                    t.off = (uint64_t) o[0];
                    t.end = (uint64_t) o[1];
                }
            }
            out[key] = t;
        }
        return out;
    }
    /// per-head Gemma RMSNorm (gamma = 1 + w) and the draft's RoPE (rotary 64 of 128, theta 1e7) over `rows` rows
    void ds_norm_rope(float* x, const float* gamma, int rows, const int* pos, cudaStream_t s) {
        const int HD = (int) g_.head_dim;
        if (dacan::kernels::native_norm_rope_usable(HD, 64)) {
            dacan::kernels::native_qsa_rms_norm_rope(x, HD, gamma, x, rows, HD, 64, kDsEps, ds_rope_, pos, s);
        } else {
            dacan::kernels::rms_norm_weighted(x, gamma, rows, HD, kDsEps, s);
            dacan::kernels::native_rope_apply(x, x, rows, HD, 64, ds_rope_, pos, s);
        }
    }
    /// A target layer's rows into the capture: the forward's last min(T, kDsCap) rows of x, slot j of kDsTarget
    void ds_capture(int j, const float* x, int T, cudaStream_t s) {
        const int C = std::min(T, kDsCap);
        gpu_check(cudaMemcpyAsync(ds_cap_ + (size_t) j * kDsCap * g_.n_embd, x + (size_t) (T - C) * g_.n_embd,
                                  (size_t) C * g_.n_embd * 4, cudaMemcpyDeviceToHost, s), "dspark capture");
    }
    static int ds_slot(int64_t l) {
        for (int j = 0; j < kDsFeat - 1; ++j)
            if (kDsTarget[j] == l) return j;
        return -1;
    }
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
        std::vector<int32_t> sel((size_t) (T * K));
        std::vector<float> wt((size_t) (T * K));
        bool on_card_router = false;
#if defined(DACAN_M3_CUDA)
        if (gpu_picks_) {                                  // 27.10: the card's router, its picks handed with x
            std::memcpy(sel.data(), pipe_sel_, (size_t) (T * K) * sizeof(int32_t));
            std::memcpy(wt.data(), pipe_wt_, (size_t) (T * K) * sizeof(float));
            on_card_router = true;
        }
#endif
        std::vector<float> logit(on_card_router ? 0 : (size_t) (T * X));
        if (!on_card_router)
        par((int64_t) T * X, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const int64_t t = i / X, x = i % X;
                logit[(size_t) i] = dot_f32(L.router + (size_t) (x * E), &xn_[(size_t) (t * E)], E);
            }
        });
        if (!on_card_router)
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
        if (T >= kWholeLayerTokens && !req_cnt_.empty())   // a prompt chunk's picks (adapt_cache)
            for (int64_t i = 0; i < T * K; ++i) ++req_cnt_[(size_t) (l * X + sel[(size_t) i])];
#if defined(DACAN_M3_CUDA)
        if (T < kWholeLayerTokens && !dscore_.empty())     // a decode step's picks (cache_follow)
            for (int64_t i = 0; i < T * K; ++i) dscore_[(size_t) (l * X + sel[(size_t) i])] += 1.0f;
#endif
        if (T < kWholeLayerTokens && routes_dec_path_) {   // a decode step's picks, kept across restarts
            if (routes_dec_.empty()) {
                routes_dec_.assign((size_t) (g.n_layer * X), 0);
                if (FILE* f = std::fopen(routes_dec_path_, "rb")) {
                    if (std::fread(routes_dec_.data(), sizeof(uint64_t), routes_dec_.size(), f) != routes_dec_.size())
                        std::fill(routes_dec_.begin(), routes_dec_.end(), 0);
                    std::fclose(f);
                }
            }
            for (int64_t i = 0; i < T * K; ++i) ++routes_dec_[(size_t) (l * X + sel[(size_t) i])];
        }
        // DACAN_M3_PICKS_LOG=<file> (26.10.2026, Vadim «может MTP сделать какой-то»): every decode step's picks, a record
        // per (token, layer): int32 position, int16 layer, int16 x K experts - how much neighbouring tokens' experts
        // overlap, which decides whether checking several drafted tokens a step pays on the CPU's experts
        if (T < kWholeLayerTokens && picks_log_) {
            for (int t = 0; t < T; ++t) {
                const int32_t pos = (int32_t) (n_past_ + t);
                const int16_t ll = (int16_t) l;
                int16_t ex[8] = {0};
                for (int64_t k = 0; k < K && k < 8; ++k) ex[k] = (int16_t) sel[(size_t) (t * K + k)];
                std::fwrite(&pos, 4, 1, picks_log_);
                std::fwrite(&ll, 2, 1, picks_log_);
                std::fwrite(ex, 2, (size_t) std::min<int64_t>(K, 8), picks_log_);
            }
            if (l == g.n_layer - 1) std::fflush(picks_log_);
        }
        // the picks of experts cached on the card go there first (the hook launches them now, so the card runs them while
        // the CPU does the rest); the CPU leaves them out
        std::vector<char> on_card((size_t) (T * K), 0);
        std::vector<CachedPick> picks;
        if (gpu_hook_ && cache_on_ && !(dbg_ & 4)) {     // dbg 4: every pick on the CPU (a check of the cards' cache)
            for (int t = 0; t < T; ++t)
                for (int64_t k = 0; k < K; ++k) {
                    const int e = sel[(size_t) (t * K + k)];
                    const int slot = cslot_[(size_t) (l * X + e)];
                    if (slot < 0) continue;
                    picks.push_back({t, slot, e, wt[(size_t) (t * K + k)]});
                    on_card[(size_t) (t * K + k)] = 1;
                }
            if (!picks.empty() && !pipe_after_) gpu_hook_(picks);
        }
        // forward_pipe: thread 0 launches the cached picks and queues the card's next work (pipe_after_) as the gate/up
        // starts - the other threads take the expert blocks meanwhile.  27.10.2026: the launcher thread does it beside
        // the pool (launcher_; DACAN_M3_LAUNCHER=0: thread 0 as before) with its own copies of the picks and the jobs -
        // forward_pipe waits for it before the head
        const std::function<void()> host0 = [&] {
            const double t0 = now_s();
            if (!picks.empty()) gpu_hook_(picks);
            pipe_after_();
            prof_.enq += now_s() - t0;
        };
        const std::function<void()>* first = pipe_after_ ? &host0 : nullptr;
        // the launcher on the narrow calls only (a decode step): a wide one (a prompt chunk) has a pool thread on its CPU
        if (pipe_after_ && launcher_ && !(dbg_ & 64) && g_pool->width() < g_pool->size()) {   // dbg 64: thread 0 as before
            std::function<void(const std::vector<CachedPick>&)> hook = gpu_hook_;
            std::function<void()> after = pipe_after_;
            launcher_->post([this, hook, after, pk = picks] {
                const double t0 = now_s();
                if (!pk.empty()) hook(pk);
                after();
                enq_ns_.fetch_add((int64_t) ((now_s() - t0) * 1e9), std::memory_order_relaxed);
            });
            first = nullptr;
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
        actx_.reset(xq_.data(), (int) E, (size_t) T);
        if (!g_nvfp4_fallback) {
            par(T, [&](int64_t b, int64_t e) {
                for (int64_t t = b; t < e; ++t) actx_.prepare((size_t) t);
            });
        }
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
        // 26.10.2026: smaller blocks for a decode step's 2-3 experts (8 rows / 4 pairs: the threads in work 85-90 % instead
        // of 70-77 %) took the same time - the CPU's experts are bound by the memory's bandwidth, not by the hand-out
        constexpr int64_t kRows = 64, kPairs = 32;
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
                    float go[8], uo[8];
                    actx_.dots2(grow, urow, nt, [&](int j) { return tk[c + j]; }, go, uo);
                    for (int j = 0; j < nt; ++j)
                        hf_[(size_t) (base[(size_t) e] + (int) c + j) * F + r] =
                            swigluoai(go[j] * L.s_gate[e], uo[j] * L.s_up[e], g.alpha, g.limit);
                }
            }
            in_work.fetch_add((int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ti).count(),
                              std::memory_order_relaxed);
        }, first);
        t1 = now_s();
        prof_.gu += t1 - tp;
        prof_.gu_work += in_work.exchange(0) * 1e-9;
        tp = t1;
        // the down activations
        hq_.resize((size_t) np * q8_row(F));
        acth_.reset(hq_.data(), (int) F, (size_t) np);
        par(np, [&](int64_t b, int64_t e) {
            for (int64_t p = b; p < e; ++p) {
                g_q8_quant(&hf_[(size_t) p * F], hq_.data() + (size_t) p * q8_row(F), F);
                acth_.prepare((size_t) p);
            }
        });
        yd_.resize((size_t) np * E);
        const int64_t ph = Eh / 2;                          // row pairs of a half
        const int64_t nb_d = (ph + kPairs - 1) / kPairs, n_d = (int64_t) busy.size() * nb_d;   // blocks of kPairs pairs
        par_numa(n_d, n_d, [&](int nd, int64_t i) {
            const auto ti = std::chrono::steady_clock::now();
            const int e = busy[(size_t) (i / nb_d)];
            const int64_t p0 = nd * ph + (i % nb_d) * kPairs, p1 = std::min((nd + 1) * ph, p0 + kPairs);
            const uint8_t* d0 = A ? A->d[nd] + ((size_t) e * Eh + (size_t) (2 * p0 - nd * Eh)) * dr
                                  : L.down_exps + ((size_t) e * E + (size_t) (2 * p0)) * dr;
            const size_t cnt = etok[(size_t) e].size();
            for (int64_t pr = p0; pr < p1; ++pr) {
                const int64_t r = 2 * pr;
                const uint8_t* r0 = d0 + (size_t) (r - 2 * p0) * dr;
                const uint8_t* r1 = r0 + dr;
                for (size_t c = 0; c < cnt; c += 8) {
                    const int nt = (int) std::min<size_t>(8, cnt - c);
                    float o0[8], o1[8];
                    acth_.dots2(r0, r1, nt, [&](int j) { return base[(size_t) e] + c + j; }, o0, o1);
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
#if defined(DACAN_M3_CUDA)
    /// cache_follow (27.10.2026): every decode pick's score [layer][expert], decaying; the uploads under way (the slot
    /// unmapped, its new expert on the card's copy stream); their spare events; the swaps done; a request's first step
    struct CacheSwap {
        int dev;                                        // the card's index in gdev_
        int64_t slot, key;                              // the slot, its new expert (layer * X + expert)
        cudaEvent_t ev;
    };
    std::vector<float> dscore_;
    double prof_max_ = 0.0;                             // the profile's largest count (follow_score's prior)
    int64_t kv_cap_ = 0;                                // kv_resize: the positions the cards' K/V arrays hold now
    const bool kv_lazy_ = [] {
        const char* v = std::getenv("DACAN_M3_KV_LAZY");
        return !(v && v[0] == '0');
    }();
    const int64_t kv_start_ = [] {
        const char* v = std::getenv("DACAN_M3_KV_START");
        return v && std::atoll(v) > 0 ? (int64_t) std::atoll(v) : (int64_t) 32768;
    }();
    const bool follow_on_ = [] {                        // DACAN_M3_CACHE_FOLLOW=0: off (the rollback without a build)
        const char* v = std::getenv("DACAN_M3_CACHE_FOLLOW");
        return !(v && v[0] == '0');
    }();
    std::vector<CacheSwap> cswap_;
    std::vector<std::vector<cudaEvent_t>> cswap_evs_;   // spare events, per card (an event records only on its own card)
    int64_t cswaps_ = 0, cswaps_prev_ = 0;
    bool follow_first_ = false;
#endif
    /// set by forward_gpu around moe() for a few tokens: a layer's picks of cached experts, handed to its card
    struct CachedPick {
        int t, slot, e;
        float w;
    };
    std::function<void(const std::vector<CachedPick>&)> gpu_hook_;
    /// forward_pipe's queueing of the cards' work beside the pool (moe() posts it; Launcher), its time
    std::unique_ptr<Launcher> launcher_;
    std::atomic<int64_t> enq_ns_{0};
    /// set by forward_pipe around moe(): the card's next work (this layer's add of the experts, the next layers'
    /// fronts), queued by thread 0 while the experts run
    std::function<void()> pipe_after_;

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
    /// a chunk's attention on the tensor cores (gpu_attention_mma, 26.10.2026); DACAN_M3_ATT_MMA=0: the FP32 kernels
    const bool att_mma_ = [] {
        const char* v = std::getenv("DACAN_M3_ATT_MMA");
        return !(v && v[0] == '0');
    }();
    /// the expert cache following the request (adapt_cache, 26.10.2026, Vadim «может экспертов ... местами поменять»):
    /// the request's picks [layer][expert] counted while its prompt is read, the profile's counts as the tie-break.
    /// DACAN_M3_CACHE_ADAPT=1 on (off by default: measured 26.10 16:0x on the Tidehaven answer, the prompt's picks
    /// predicted the answer's worse than the profile - the cards ran 3278-5167 of 64 tokens' picks instead of
    /// 4661-5542, decode 15.2 -> 13.7 t/s, and the swap cost 1.3 s before the first token); DACAN_M3_CACHE_ADAPT_MIN_T
    /// (256): the shortest prompt it adapts to.
    std::vector<uint64_t> prof_cnt_, req_cnt_;
    int64_t req_tokens_ = 0;
    bool adapt_done_ = true;
    const bool adapt_on_ = [] {
        const char* v = std::getenv("DACAN_M3_CACHE_ADAPT");
        return v && v[0] == '1';
    }();
    const int64_t adapt_min_t_ = [] {
        const char* v = std::getenv("DACAN_M3_CACHE_ADAPT_MIN_T");
        return v && std::atoll(v) > 0 ? (int64_t) std::atoll(v) : (int64_t) 256;
    }();
    const bool lm_detail_ = [] {
        const char* v = std::getenv("DACAN_M3_LM_PROF");
        return v && v[0] == '1';
    }();

public:
    /// DACAN_M3_ROUTES=<file>: the times each layer's experts were chosen, u64 [n_layer][n_expert], rewritten after every
    /// request (26.10.2026: how unevenly the model picks its experts - what a VRAM cache of the busiest ones would hold)
    void save_routes() const {
        if (routes_path_ && !routes_.empty())
            if (FILE* f = std::fopen(routes_path_, "wb")) {
                std::fwrite(routes_.data(), sizeof(uint64_t), routes_.size(), f);
                std::fclose(f);
            }
        // the decode's own picks, kept across restarts: written beside and renamed over, so a crash mid-write cannot
        // leave the next start a half file
        if (routes_dec_path_ && !routes_dec_.empty()) {
            const std::string tmp = std::string(routes_dec_path_) + ".tmp";
            if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
                const bool ok = std::fwrite(routes_dec_.data(), sizeof(uint64_t), routes_dec_.size(), f) == routes_dec_.size();
                if (std::fclose(f) == 0 && ok) std::rename(tmp.c_str(), routes_dec_path_);
            }
        }
    }

private:
    const char* routes_path_ = std::getenv("DACAN_M3_ROUTES");
    /// DACAN_M3_ROUTES_DECODE=<file> (26.10.2026): the decode steps' picks [layer][expert] (u64), loaded at the first
    /// decode step and added to across restarts - the expert cache's profile from the real requests' answers
    /// (DACAN_M3_CACHE_PROFILE may name the same file).  A profile from one answer covered other topics poorly: the
    /// Tidehaven profile kept 33.8 % of its own answer's picks on the cards, 12-18 % of a Russian answer's.
    const char* routes_dec_path_ = std::getenv("DACAN_M3_ROUTES_DECODE");
    std::vector<uint64_t> routes_dec_;
    std::vector<uint64_t> routes_;
    FILE* picks_log_ = [] {
        const char* p = std::getenv("DACAN_M3_PICKS_LOG");
        return p && *p ? std::fopen(p, "ab") : (FILE*) nullptr;
    }();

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
    ExpertActivations actx_, acth_;
};

/// One request's sampling: the keys serve/server.py's sampling_keys() writes after `GEN <max_new>`.  No temperature =
/// greedy.  The sampled path keeps at most 64 candidates (top_k 0 or above 64 = 64), as the qwen4exp path does.
struct Sampling {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
    int penalty_last_n = 64;
    uint64_t seed = 0;
    /// speculative decoding for this request (dacan_tune spec_t / spec_force): the widest window, -1 = the engine's
    /// default (DACAN_M3_SPEC_T), 0 or 1 = no drafts; spec_force = every proposal's drafts up to the window, without
    /// the policy (a measurement of the windows' cost and acceptance)
    int spec_t = -1;
    bool spec_force = false;
    int spec_src = 0;                                    // the drafts: 0 DSpark when loaded, else the lookup; 1 the lookup
    /// dacan_tune dbg (26.10.2026): the earlier way for this request, to time it against the new one on the same process
    /// and expert cache - bits: 1 decode without the queue a layer ahead (forward_gpu); 2 (27.10) DSpark's passes gated
    /// by the old yield (0.5 drafts kept a pass) instead of the measured rates; 4 (27.10) no expert from the cards'
    /// cache - the CPU runs every pick; 8 (27.10) the cache does not follow the answer (cache_follow); 16 the cache
    /// back to its start (build_cache's slots, no scores) at the request's first decode step; 32 the K/V arrays from the
    /// least at the request's start (kv_resize: they grow through it - a check of the growth); 64 the cards' work queued by
    /// the pool's thread 0 as before the launcher thread; 128 the cards' cached picks one at a time (not the layer's batch);
    /// 256 a decode step's router on the CPU (not on the layer's card)
    int dbg = 0;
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
            else if (k == "spec_t") spec_t = std::stoi(v);
            else if (k == "spec_force") spec_force = std::stoi(v) != 0;
            else if (k == "spec_src") spec_src = std::stoi(v);
            else if (k == "dbg") dbg = std::stoi(v);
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
    // DACAN_M3_SPEC_T=<2..8>: speculative decoding with the suffix lookup's drafts, windows of up to that many tokens
    // (a request's dacan_tune spec_t overrides it); 0 / unset: off.  DACAN_M3_LOOKUP_MIN: the shortest match that
    // proposes (3, the drafter's floor)
    const int spec_default_t = [] {
        const char* v = std::getenv("DACAN_M3_SPEC_T");
        return v ? std::clamp(std::atoi(v), 0, Engine::kSpecMaxT) : 0;
    }();
    const int lookup_min = [] {
        const char* v = std::getenv("DACAN_M3_LOOKUP_MIN");
        return v && std::atoi(v) > 0 ? std::atoi(v) : 3;
    }();
    dacan::spec::SuffixDrafter drafter(lookup_min, 32, (size_t) std::max<int64_t>(ctx, 1 << 16));
    dacan::spec::DraftPolicy policy(Engine::kSpecMaxT);   // the windows' costs and the lookup's acceptance, kept across requests
    std::vector<float> rows, row;                          // a verify window's logits; one row of them for sample()
    // DSpark's confidence head calibrated against the verify, by draft slot: what it said and what was kept of the slots
    // the verify reached (decayed, kept across requests).  Measured 26.10 17:2x on code at t 0.9: it says 0.71 / 0.89 /
    // 0.82 / 0.66 for slots 1-4 where 0.78 / 0.97 / 0.84 / 0.82 were kept - too timid, so the windows came out short.
    std::array<double, Engine::kSpecMaxT> cal_said{}, cal_kept{};
    auto calibrated = [&](int i, float c) {
        const double k = (cal_kept[(size_t) i] + 8.0) / (cal_said[(size_t) i] + 8.0);   // prior: as said, worth 8 slots
        return std::clamp((double) c * k, 0.0, 0.995);
    };
#if defined(DACAN_M3_CUDA)
    const bool ds_loaded = eng.ds_ready();
#else
    const bool ds_loaded = false;
#endif
    const bool spec_on = spec_default_t > 1 && eng.on_gpu();
    // the web page's About (app.js): spec / mtp_max = the window with DSpark's drafts, lookup = the suffix drafts
    std::printf("INFO arch=minimax_m3 layers=%lld experts=%lld context=%lld kv=%s kv_resident=0 expert_slots=0 "
                "expert_cache_mib=0 spec=%d mtp_max=%d lookup=%d vram_free_mib=%lld cvec=0 pool_workers=%d chunk=%d "
                "experts_on=cpu msa=%d engine=" DACAN_VERSION "\n",
                (long long) g.n_layer, (long long) g.n_expert, (long long) ctx, eng.kv_name().c_str(),
                spec_on && ds_loaded ? spec_default_t : 0, spec_on && ds_loaded ? spec_default_t : 0,
                spec_on && !ds_loaded ? 1 : 0, (long long) eng.vram_free_mib(), g_pool ? g_pool->size() : 1, chunk,
                eng.msa() ? 1 : 0);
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
        // the request's drafts (see the decode loop below): decided before its prompt - DSpark's context ring is filled
        // while the prompt is read, and only for a request that drafts with it
        const int spec_t = std::min(Engine::kSpecMaxT, s.spec_t >= 0 ? s.spec_t : spec_default_t);
        const bool spec = spec_t > 1 && eng.on_gpu();
        const bool use_ds = spec && ds_loaded && s.spec_src != 1;
        eng.dbg_ = s.dbg;
#if defined(DACAN_M3_CUDA)
        eng.begin_request();                         // the expert cache will follow this prompt's picks (adapt_cache)
        eng.kv_fit((int64_t) ids.size());              // the K/V arrays to this request's size (kv_resize, 27.10)
        eng.ds_set_active(use_ds);                     // DSpark: capture and commit the target's states for this one
        if (keep == 0) eng.ds_forget();                // DSpark: a new text - the context ring's positions are another's
        eng.ds_prompt_end((int64_t) ids.size());       // DSpark: the prompt's rows its window can see at the end
#endif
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
#if defined(DACAN_M3_CUDA)
        eng.ds_prompt_end(0);                          // the answer's tokens: every row into the ring
        const double ds_t0 = eng.ds_seconds();
        double dp0 = 0.0, dm0 = 0.0, dc0 = 0.0;
        eng.ds_parts(dp0, dm0, dc0);
#endif
        eng.req_total = 0;
        const double prompt_ms = (now_s() - t0) * 1e3;
        const double t1 = now_s();
        long long gen = 0;
        std::mt19937_64 rng(s.seed ? s.seed : (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count());
        // Speculative decoding (26.10.2026, Vadim «может MTP сделать какой-то»): a window = the token just sampled and
        // the drafts after it, run in one forward (Engine::verify).  The drafts: DSpark's (the model's own draft head,
        // 7 tokens a pass, each with its acceptance estimate) when it is loaded, else the suffix lookup's (the tokens
        // that followed the last earlier occurrence of the text's end).  Every row is sampled by the same sample()
        // with the same rng, in order, as the plain loop samples; a draft is kept when it IS the token sampled for its
        // row (a point-mass draft: kept with probability p(draft), else a token of p without it), so the output is the
        // plain loop's token for token, for the same logits and seed (measured 26.10: the verify window's logits are
        // bitwise a single token's).  The window: DSpark's - the most expected tokens per measured round time from its
        // calibrated confidence head; the lookup's - the policy's by match length; spec_force takes every draft.
        // DSpark's pass costs 16-19 ms a round (26.10 17:4x), paid for nothing when the window comes out empty.  26.10
        // 22:0x (Vadim «да» on drafts by default): two empty windows in a row skipped 2, 4 .. 32 rounds and the first
        // used window reset that - chat at t 0.9 still ran 97 passes in 495 rounds, 77 of them empty, and lost 5 %
        // (19.84 -> 18.82 t/s) while editing gained 29 %.  Now the request's yield - the drafts kept a pass, averaged
        // over the passes (1/8 the newest) from 1.0 - decides: under 0.5 (a kept draft saves a ~50 ms step for ~22 ms
        // of verify, a pass costs ~18 ms) the next rounds run without a pass, 2, 4 .. 128 of them, doubling while the
        // yield stays low; at 0.5 and over the skip halves back.  One kept draft does not undo a long run of empty passes.
        // 27.10.2026 (Vadim «пробуй выжать еще скорость тогда из того что есть»): the 0.5 was a guess, and on the cards'
        // split (DACAN_M3_TP) it let a losing run go on - his chat 26.10 23:4x, 840 tokens at 17.1 t/s: 65 % of the
        // drafts kept, 0.85 a pass, so the passes never stopped, while a round with a pass took 73.6 ms (window 1), 102
        // (2: 1.58 tokens), 125 (3: 2.38) against ~45 ms a plain token - 9.5 s of the 57 lost.  Now the gate compares
        // measured rates: the passes' rounds (tokens out and their time with the pass, averaged 1/8 the newest) against
        // a plain token's time (the rounds without a pass, and a pass's empty window less the pass); the passes run
        // while their rounds come out at least as fast, else 2, 4 .. 128 rounds go without one.  The window after a pass
        // is priced by the verify's time alone (the policy observes the round less the pass): the pass is paid by then.
        // dbg 2: the old yield gate, for an A/B on one process.
        long long offered = 0, accepted = 0, rounds = 0, wrounds = 0, skipped = 0;
        int ds_skip = 0, ds_backoff = 2;
        double ds_yield = 1.0;
        constexpr double kDsBreakEven = 0.5;
        const bool ds_old_gate = (s.dbg & 2) != 0;
        double plain_ms = 0.0;                             // a token without a pass (EMA, 1/8 the newest); 0 = none yet
        double ds_tok = 0.0, ds_ms = 0.0;                  // the passes' rounds: tokens out, ms with the pass (EMA)
        bool ds_seen = false;
        auto plain_seen = [&](double ms) { plain_ms = plain_ms > 0.0 ? 0.875 * plain_ms + 0.125 * ms : ms; };
        // 27.10.2026 05:2x: on the rate gate the skips stop at 64 rounds (the old gate's 128 let one bad start shut an edit's
        // drafts for its whole answer: 11 passes in 759 rounds at 89 % of them kept)
        const int ds_backoff_max = ds_old_gate ? 128 : 64;
        int ds_passes = 0;                                 // the passes' rounds of the request (the rate gate waits for 6)
        auto ds_gate = [&](bool skip) {
            if (skip) {
                ds_skip = ds_backoff;
                ds_backoff = std::min(2 * ds_backoff, ds_backoff_max);
            } else {
                ds_backoff = std::max(2, ds_backoff / 2);
            }
        };
        auto ds_after_pass = [&](int kept) {               // the old gate (dbg 2)
            if (!ds_old_gate) return;
            ds_yield = 0.875 * ds_yield + 0.125 * (double) kept;
            ds_gate(ds_yield < kDsBreakEven);
        };
        auto ds_after_round = [&](int tokens, double ms) {   // a round with a pass: its tokens out and its whole time
            if (ds_old_gate) return;
            if (!ds_seen) {
                ds_tok = (double) tokens;
                ds_ms = ms;
                ds_seen = true;
            } else {
                ds_tok = 0.875 * ds_tok + 0.125 * (double) tokens;
                ds_ms = 0.875 * ds_ms + 0.125 * ms;
            }
            // before a plain token is timed: the policy's window of 1 (priced on verifies alone), once it has one.  Shut
            // only past 6 passes of the request and 5 % slower than plain tokens (a few short windows at the start of an
            // answer whose prompt was kept whole are no verdict)
            const double p = plain_ms > 0.0 ? plain_ms : policy.cost_ms(1);
            ++ds_passes;
            ds_gate(p > 2.0 && ds_passes >= 6 && ds_tok * p * 1.05 < ds_ms);
        };
        std::array<double, Engine::kSpecMaxT + 1> w_n{}, w_s{}, w_acc{};   // rounds, seconds, drafts kept by window
        std::array<double, Engine::kSpecMaxT> c_pred{}, c_hit{}, c_seen{};   // DSpark's confidence by draft slot vs the verify
        if (spec) {
            drafter.reset();
            drafter.append(ids.data(), ids.size());
        }
        if (std::strcmp(finish, "cancel") != 0) {
            int32_t next = sample(logits, s, session, rng);
            for (;;) {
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
                if (!spec) {
                    eng.run({next}, logits, nullptr);
                    session.push_back(next);
                    next = sample(logits, s, session, rng);
                    continue;
                }
#if defined(DACAN_M3_CUDA)
                const double r0 = now_s();
                drafter.append(next);
                if (use_ds && ds_skip > 0) {                  // DSpark's drafts unused lately: a round without one
                    --ds_skip;
                    ++skipped;
                    eng.run({next}, logits, nullptr);
                    session.push_back(next);
                    next = sample(logits, s, session, rng);
                    plain_seen((now_s() - r0) * 1e3);
                    continue;
                }
                int32_t d[Engine::kSpecMaxT];
                float conf[Engine::kSpecMaxT];
                int k = 0, match = 0, use = 0;
                double pass_ms = 0.0;                         // DSpark's pass of this round
                if (use_ds) {
                    k = std::min(eng.ds_draft(next, d, conf), spec_t - 1);
                    pass_ms = (now_s() - r0) * 1e3;
                    if (s.spec_force) {
                        use = k;
                    } else {                                  // the most expected tokens per measured round time
                        double surv = 1.0, e = 1.0, best = 1.0 / policy.cost_ms(1);
                        for (int n = 1; n <= k; ++n) {
                            surv *= calibrated(n - 1, conf[n - 1]);
                            e += surv;
                            const double r = e / policy.cost_ms(n + 1);
                            if (r > best) {
                                best = r;
                                use = n;
                            }
                        }
                        if (use == 0) ds_after_pass(0);     // an empty window; a used one's after its verify
                    }
                } else {
                    k = drafter.propose(spec_t - 1, d);
                    match = drafter.last_match();
                    use = k <= 0 ? 0 : s.spec_force ? k : policy.choose(1, k, match).t - 1;
                }
                use = (int) std::min<long long>(use, max_new - gen);
                ++rounds;
                if (use <= 0) {
                    eng.run({next}, logits, nullptr);
                    session.push_back(next);
                    next = sample(logits, s, session, rng);
                    const double sec = now_s() - r0;
                    policy.observe(false, 1, 0, 0, sec * 1e3 - pass_ms);
                    if (use_ds) {
                        plain_seen(sec * 1e3 - pass_ms);
                        if (!s.spec_force) ds_after_round(1, sec * 1e3);
                    }
                    w_n[1] += 1;
                    w_s[1] += sec;
                    continue;
                }
                ++wrounds;
                std::vector<int32_t> win((size_t) use + 1);
                win[0] = next;
                std::copy(d, d + use, win.begin() + 1);
                eng.verify(win, rows);
                session.push_back(next);
                const size_t V = (size_t) g.n_vocab;
                int acc = 0;
                bool done = false;
                int32_t x = 0;
                for (int i = 0;; ++i) {
                    row.assign(rows.begin() + (long) (i * V), rows.begin() + (long) ((i + 1) * V));
                    x = sample(row, s, session, rng);
                    if (i >= use || x != win[(size_t) i + 1]) break;   // the bonus token, or the first draft rejected
                    ++acc;                                              // the draft is the token: out, its K/V kept
                    std::printf("T %d\n", x);
                    std::fflush(stdout);
                    ++gen;
                    drafter.append(x);
                    session.push_back(x);
                    if (x == g.eos) {
                        finish = "stop";
                        done = true;
                    } else if (gen >= max_new) {
                        done = true;
                    } else if (stop_req.load()) {
                        finish = "cancel";
                        done = true;
                    }
                    if (done) break;
                }
                eng.reset((int64_t) session.size());                 // the rejected drafts' K/V dropped
                if (use_ds) {
                    if (!s.spec_force) ds_after_pass(acc);
                    eng.ds_commit(0, acc + 1);                        // the kept rows' states into the draft's context
                    for (int i = 0; i <= acc && i < use; ++i) {       // each reached slot: its estimate, and was it kept
                        c_pred[(size_t) i] += conf[i];
                        c_hit[(size_t) i] += i < acc ? 1.0 : 0.0;
                        c_seen[(size_t) i] += 1.0;
                        cal_said[(size_t) i] = 0.995 * cal_said[(size_t) i] + conf[i];
                        cal_kept[(size_t) i] = 0.995 * cal_kept[(size_t) i] + (i < acc ? 1.0 : 0.0);
                    }
                }
                offered += use;
                accepted += acc;
                const double sec = now_s() - r0;
                policy.observe(!use_ds, use + 1, acc, match, sec * 1e3 - pass_ms);
                if (use_ds && !s.spec_force) ds_after_round(acc + 1, sec * 1e3);
                w_n[(size_t) use + 1] += 1;
                w_s[(size_t) use + 1] += sec;
                w_acc[(size_t) use + 1] += acc;
                if (done) break;
                next = x;
#endif
            }
        }
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu\n", gen, ids.size(), prompt_ms, (now_s() - t1) * 1e3, finish,
                    accepted, offered, keep);
        std::fflush(stdout);
        std::fprintf(stderr, "dacan (minimax_m3): request: prompt %zu (kept %zu) in %.1f s, %lld generated in %.1f s, %s\n",
                     ids.size(), keep, prompt_ms / 1e3, gen, now_s() - t1, finish);
        if (spec) {
            std::string per;
            for (int t = 1; t <= Engine::kSpecMaxT; ++t)
                if (w_n[(size_t) t] > 0) {
                    char b[96];
                    std::snprintf(b, sizeof b, "%s%d: %.0f x %.1f ms, %.2f kept", per.empty() ? "" : "; ", t, w_n[(size_t) t],
                                  1e3 * w_s[(size_t) t] / w_n[(size_t) t], w_acc[(size_t) t] / w_n[(size_t) t]);
                    per += b;
                }
            std::fprintf(stderr, "dacan (minimax_m3): drafts (%s, window up to %d%s): %lld rounds (+%lld without a draft pass), "
                         "%lld with drafts, %lld drafts offered, %lld kept (%.0f%%), %.2f tokens a round; windows (tokens: rounds "
                         "x time, kept) %s; the passes' gate%s: a plain token %.1f ms, the passes' rounds %.1f ms a token\n",
                         use_ds ? "DSpark" : "suffix lookup", spec_t, s.spec_force ? ", forced" : "", rounds, skipped, wrounds,
                         offered, accepted, 100.0 * (double) accepted / (double) std::max(1LL, offered),
                         (double) (gen - 1) / (double) std::max(1LL, rounds + skipped), per.c_str(),
                         ds_old_gate ? " (dbg 2: the old yield gate)" : "", plain_ms, ds_tok > 0.0 ? ds_ms / ds_tok : 0.0);
#if defined(DACAN_M3_CUDA)
            if (use_ds) {                                // the confidence head against the verify, slot by slot
                std::string cal;
                for (int i = 0; i < Engine::kSpecMaxT; ++i)
                    if (c_seen[(size_t) i] > 0) {
                        char b[80];
                        std::snprintf(b, sizeof b, "%s%d: %.0f reached, said %.2f, kept %.2f", cal.empty() ? "" : "; ", i + 1,
                                      c_seen[(size_t) i], c_pred[(size_t) i] / c_seen[(size_t) i],
                                      c_hit[(size_t) i] / c_seen[(size_t) i]);
                        cal += b;
                    }
                double dp = 0.0, dm = 0.0, dc = 0.0;
                eng.ds_parts(dp, dm, dc);
                const double rn = (double) std::max(1LL, rounds);
                std::fprintf(stderr, "dacan (minimax_m3): DSpark: %.1f s in its passes and commits (%.1f ms a round: layers "
                             "and head %.1f, Markov steps %.1f, commits %.1f); by draft slot %s\n", eng.ds_seconds() - ds_t0,
                             1e3 * (eng.ds_seconds() - ds_t0) / rn, 1e3 * (dp - dp0) / rn, 1e3 * (dm - dm0) / rn,
                             1e3 * (dc - dc0) / rn, cal.c_str());
            }
#endif
        }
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
    bool show_cpu_isa = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) die("%s needs a value", a.c_str());
            return argv[++i];
        };
        if (a == "--native" || a == "--model") model_path = val();
        else if (a == "--serve") serve_mode = true;
        else if (a == "--cpu-isa") show_cpu_isa = true;
        else if (a == "--threads") threads = std::stoi(val());
        else if (a == "--avx512") {
            if (!dacan::kernels::cpu::set_expert_avx512_mode(val().c_str()))
                die("--avx512 expects auto or off");
        }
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
    if (show_cpu_isa) {
        dacan::kernels::cpu::print_cpu_isa();
        return 0;
    }
    if (model_path.empty() || (ids_s.empty() && !serve_mode))
        die("usage: dacan --native <shard of a minimax_m3 GGUF> (--serve | --ids 1,2,3 [--n N] [--dump f]) [--max-context C] "
            "[--threads T] [--chunk N] [--avx512 auto|off]");
    ggml_cpu_init();
    const bool wide = dacan::kernels::cpu::nvfp4_avx512_ok() && !std::getenv("DACAN_NO_NVFP4_512");
    const auto* nv = ggml_get_type_traits_cpu(GGML_TYPE_NVFP4);
    if (!wide && (!nv || !nv->vec_dot || nv->vec_dot_type != GGML_TYPE_Q8_0))
        die("ggml lacks NVFP4 x Q8_0 CPU expert dots");
    g_nvfp4_fallback = wide ? nullptr : nv->vec_dot;
    std::fprintf(stderr, "dacan (minimax_m3): CPU experts nvfp4=%s\n", wide ? "avx512-vnni" : "ggml");
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    g_avx512 = dacan::kernels::cpu::cpu_avx512bw_ok() && __builtin_cpu_supports("fma");
#endif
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
    if (layers == 0) eng.ds_init();                      // DSpark's draft head (DACAN_M3_DSPARK), before the expert cache
#else
    (void) cpu_only;
#endif
    if (layers == 0) eng.build_arena();                  // the experts in their NUMA nodes' memory (--layers: none read)
    if (const char* bv = std::getenv("DACAN_M3_BENCH_EXPERTS"))   // the decode's expert work timed (bench_experts)
        if (layers == 0) eng.bench_experts(std::atoi(bv));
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
