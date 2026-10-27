// include/dacan/m3/minimax_m3_gpu.hpp - DACAN (25.10.2026): the minimax_m3 path's own GPU kernels
// (src/m3/minimax_m3_gpu.cu).  Device pointers, an explicit stream, no allocation and no synchronization.
#pragma once

#include <cstddef>
#include <cstdint>

namespace dacan::m3 {

/// How a layer's K or V cache is kept on the card (26.10.2026): rows of 128 (one position, one KV head).
///   F32  4 bytes a value (the reference's numbers)       F16  2 bytes
///   I8   1 byte + a float scale per row (absmax / 127)   Q4   half a byte + a float scale per 32 values (absmax / 7)
/// The engine's --kv: f32 | fp16 | int8 (K and V I8) | k8v4 (K I8, V Q4) | q4_0 (K and V Q4).
enum class KvFmt : int { F32 = 0, F16 = 1, I8 = 2, Q4 = 3 };

/// bytes of one 128-wide row's values, and how many float scales it has, in format `f`
size_t kv_row_bytes(KvFmt f);
size_t kv_row_scales(KvFmt f);

/// h[i] = swigluoai(g[i], u[i]) - MiniMax-M3's activation: clamp(g, max limit) * sigmoid(alpha * clamped g) *
/// (clamp(u, -limit, limit) + 1).  h may be g.
void gpu_swigluoai(const float* g, const float* u, float* h, int64_t n, float alpha, float limit, void* stream);

/// The T new tokens' K (or V) rows, F32 [T][n_kv][head_dim], into the layer's cache at positions n_past .. in format
/// `f` (`scale`: the cache's scales, unused for F32 / F16).  false (nothing launched) for a head_dim other than 128.
bool gpu_kv_store(const float* src, int T, int n_kv, int head_dim, KvFmt f, void* data, float* scale, int64_t n_past,
                  void* stream);

/// Causal GQA attention of T query tokens at positions n_past .. n_past + T - 1 over the layer's cache
/// ([position][n_kv][head_dim], the T new tokens' K/V already stored at n_past ..), K and V each in its format:
/// q and out are [T][n_head][head_dim], `scale` 1/sqrt(head_dim).  false (nothing launched) for a head_dim other
/// than 128 or a pair of formats the engine does not run (f32/f32, fp16/fp16, int8/int8, int8/q4, q4/q4).
bool gpu_attention(const float* q, const void* kdata, const float* kscale, KvFmt kf, const void* vdata, const float* vscale,
                   KvFmt vf, float* out, int T, int n_head, int n_kv, int head_dim, int64_t n_past, float scale, void* stream);

/// MiniMax Sparse Attention (MSA, 26.10.2026), three steps a layer once a query sees more than k blocks:
///   gpu_index_scores  scores[(t * n_ih + r) * max_blocks + b] = max over the causally visible keys j of block b of
///                     iq[t][r] . k_idx[j] * scale (iq [T][n_ih][dim] normed and roped; the layer's index-key cache, one
///                     row of dim per position, in format f), for the blocks 0 .. (n_past + T - 1) / block
///   gpu_index_topk    per (t, r): the query's own block and the k - 1 best others (ties: the lower block), ascending,
///                     into sel[(t * n_ih + r) * k ..] (-1 past the last when it sees fewer than k blocks); the scores
///                     are scratch and come back changed
///   gpu_sparse_attention  the attention of gpu_attention over the selected blocks of each head's group (n_head / n_ih
///                     heads a group), causal inside them
/// block and dim 128, n_ih <= 4, k <= 32; false (nothing launched) otherwise.
bool gpu_index_scores(const float* iq, const void* ikdata, const float* ikscale, KvFmt f, float* scores, int T, int n_ih,
                      int dim, int block, int64_t n_past, int64_t max_blocks, float scale, void* stream);
bool gpu_index_topk(float* scores, int* sel, int T, int n_ih, int block, int64_t n_past, int64_t max_blocks, int k, void* stream);
bool gpu_sparse_attention(const float* q, const void* kdata, const float* kscale, KvFmt kf, const void* vdata,
                          const float* vscale, KvFmt vf, const int* sel, float* out, int T, int n_head, int n_kv, int n_ih,
                          int k, int head_dim, int block, int64_t n_past, float scale, void* stream);

/// 26.10.2026: the attention of a few query tokens (decode), up to split_max_t(): the group's heads together, the keys
/// in 16 splits of one 128-key block each - MSA's selected blocks (sel, k <= 16) or, dense (sel null), the first 16
/// blocks (a context of up to 2048) - each split's partial in `part` (split_scratch_floats(T max, n_kv) floats), then
/// merged into `out`.  false (nothing launched) outside that.
/// A cached routed expert's two elementwise steps (26.10.2026): h = swigluoai(gate * sg, up * su) over n values, and
/// y += a x over n (its down output times its global scale and routing weight, into the layer's sum).
void gpu_swigluoai_scaled(const float* g, const float* u, float* h, int64_t n, float sg, float su, float alpha, float limit,
                          void* stream);
void gpu_axpy(float* y, const float* x, float a, int64_t n, void* stream);
/// 27.10.2026: a layer's cached experts' down outputs into the layer's sum in one launch - out[t][i] += the sum over the
/// batch's experts p of token t, in order, of c[p] * cd[p][i] (the values of the zeroed sum, gpu_axpy per expert and
/// add_inplace: the same fused multiply-adds in the same order)
constexpr int kExpertBatch = 32;
struct ExpertCombine {
    int t[kExpertBatch];
    float c[kExpertBatch];
};
void gpu_expert_combine(float* out, const float* cd, const ExpertCombine& k, int n, int64_t n_embd, int T, void* stream);

size_t split_scratch_floats(int t_max, int n_kv);
int split_max_t();
bool gpu_attention_split(const float* q, const void* kdata, const float* kscale, KvFmt kf, const void* vdata,
                         const float* vscale, KvFmt vf, const int* sel, int n_ih, int k, float* part, float* out, int T,
                         int n_head, int n_kv, int head_dim, int64_t n_past, float scale, void* stream);

/// 26.10.2026: the attention of a chunk on the tensor cores (mma.sync m16n8k8, FP16 in, FP32 accumulate), one warp per
/// (query token, KV group of 16 heads), the softmax online in registers: the same keys as gpu_sparse_attention (sel:
/// the group's selected blocks, k of them, causal inside) or gpu_attention (sel null: dense, 0 .. n_past + t), Q, K,
/// P and V rounded to FP16.  false (nothing launched) for a head_dim other than 128, groups other than 16 heads or a
/// pair of formats the engine does not run.
bool gpu_attention_mma(const float* q, const void* kdata, const float* kscale, KvFmt kf, const void* vdata, const float* vscale,
                       KvFmt vf, const int* sel, int n_ih, int k, float* out, int T, int n_head, int n_kv, int head_dim,
                       int64_t n_past, float scale, void* stream);

/// 26.10.2026, a prompt's routed experts on the cards (the layer-major prompt path, Engine::moe_gpu):
///   gpu_router            the router of T tokens as the CPU path's moe(): lg[t][x] = W[x] . xn[t] in FP32 (W [X][E]),
///                         each token's top K of sigmoid + bias (ties: the lower expert) into sel [T][K], their weights
///                         (the sigmoids over their sum, x scale) into wt [T][K]; X <= 128, K <= 8, E a multiple of 64,
///                         false (nothing launched) otherwise
///   gpu_gather_rows_f16   dst row r = src row rows[r] (FP16, E a multiple of 8)
///   gpu_swigluoai_rows_f16  h[r][c] = swigluoai(gu[r][c], gu[r][F + c]) as FP16 (gate and up side by side in a row)
///   gpu_scatter_add_rows  x[rows[r]] += w[r] * y[r] (E a multiple of 4; a call's rows are distinct tokens)
bool gpu_router(const float* xn, const float* W, const float* bias, float* lg, int T, int X, int E, int K, float scale, int* sel,
                float* wt, void* stream);
/// 27.10.2026: gpu_router for a decode step (T <= 8): the logits a warp an expert over every SM (gpu_router's kernel is
/// one block per 16 tokens), the same top K; sel / wt may be mapped host memory (the picks handed to the CPU's experts).
/// E a multiple of 128; false (nothing launched) otherwise.
bool gpu_router_rows(const float* xn, const float* W, const float* bias, float* lg, int T, int X, int E, int K, float scale,
                     int* sel, float* wt, void* stream);
void gpu_gather_rows_f16(const uint16_t* src, const int* rows, int M, int E, uint16_t* dst, void* stream);
void gpu_swigluoai_rows_f16(const float* gu, int M, int F, float alpha, float limit, uint16_t* h, void* stream);
void gpu_scatter_add_rows(const float* y, const int* rows, const float* w, int M, int E, float* x, void* stream);

/// DSpark, the model's own draft head (26.10.2026, Vadim «может MTP сделать какой-то»):
///   gpu_ds_attention   nq block queries q [nq][n_head][128] at positions p .. p + nq - 1 over the context's K/V in a
///                      ring of W slots (kr / vr [W][n_kv][128]; rpos[slot] = the position the slot holds) - query i
///                      sees the positions max(0, p + i - W + 1) .. p - 1 whose slots still hold them - and over the
///                      whole block's K/V (kb / vb [nq][n_kv][128], no causal mask inside the block: DFlash's), into
///                      out [nq][n_head][128]; sc: scratch of ds_scores_floats(nq, n_kv, W).  16 heads a KV group and
///                      head_dim 128, false (nothing launched) otherwise
///   gpu_ds_ring_store  nr context rows of K and V ([nr][rowf] each) into the ring slots pos[r] % W; rpos (or null)
///                      takes the positions
///   gpu_argmax_bias    out[0] = the i < n with the largest a[i] + b[i] (b null: a alone; ties: the lower i)
size_t ds_scores_floats(int nq, int n_kv, int W);
bool gpu_ds_attention(const float* q, const float* kb, const float* vb, const float* kr, const float* vr, const int* rpos,
                      float* sc, float* out, int64_t p, int W, int nq, int n_head, int n_kv, int head_dim, float scale,
                      void* stream);
void gpu_ds_ring_store(const float* k, const float* v, float* kr, float* vr, int* rpos, const int* pos, int nr, int rowf, int W,
                       void* stream);
void gpu_argmax_bias(const float* a, const float* b, int n, int* out, void* stream);
///   gpu_ds_markov_step one Markov step of the draft on the card: with p = tok[0] (the token before the slot),
///                      tok[1] = argmax over v < n of logits[v] + W2[v] . W1[p] (W2 Q8_0 rows of 256, W1 BF16 rows of
///                      256; ties: the lower v) - the next step reads tok[1] as its own tok[0], no host in between;
///                      part: scratch of ds_markov_part_ints() ints
int ds_markov_part_ints();
void gpu_ds_markov_step(const float* logits, const void* w2, const uint16_t* w1, int n, int* tok, int* part, void* stream);

/// A decode step queued a layer ahead (26.10.2026, Vadim «Разбирайся дальше с движком»; Engine::forward_pipe), the card
/// and the CPU's experts handing over through pinned host memory mapped into the card's space instead of the host's
/// launches and event waits:
///   gpu_flag_wait  the stream holds until *flag reaches v (32-bit counter, wrap-safe compare) - the host's signal that
///                  a layer's experts are in its pinned buffer
///   gpu_flag_out   src [n] floats into the pinned dst, then *flag = v once every write is visible to the host
void gpu_flag_wait(const volatile unsigned* flag, unsigned v, void* stream);
void gpu_flag_out(const float* src, int64_t n, float* dst, volatile unsigned* flag, unsigned v, void* stream);
///   gpu_add_parts  x[i] = ((x[i] + a[i]) + b[i]) + c[i] over n floats, b / c optional (null): a layer's halves from the
///                  two cards (DACAN_M3_TP; b may be the other card's memory, read over NVLink) and the CPU's experts
void gpu_add_parts(float* x, const float* a, const float* b, const float* c, int64_t n, void* stream);

}  // namespace dacan::m3
