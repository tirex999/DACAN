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

size_t split_scratch_floats(int t_max, int n_kv);
int split_max_t();
bool gpu_attention_split(const float* q, const void* kdata, const float* kscale, KvFmt kf, const void* vdata,
                         const float* vscale, KvFmt vf, const int* sel, int n_ih, int k, float* part, float* out, int T,
                         int n_head, int n_kv, int head_dim, int64_t n_past, float scale, void* stream);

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
void gpu_gather_rows_f16(const uint16_t* src, const int* rows, int M, int E, uint16_t* dst, void* stream);
void gpu_swigluoai_rows_f16(const float* gu, int M, int F, float alpha, float limit, uint16_t* h, void* stream);
void gpu_scatter_add_rows(const float* y, const int* rows, const float* w, int M, int E, float* x, void* stream);

}  // namespace dacan::m3
