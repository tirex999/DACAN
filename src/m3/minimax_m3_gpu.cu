// src/m3/minimax_m3_gpu.cu - DACAN (25.10.2026): the kernels the minimax_m3 path needs on the GPU that the engine
// does not have; everything else it runs there is the engine's own (native_q8_0_mmvq / native_quantize_q8_1,
// rms_norm_weighted, native_qsa_rms_norm_rope, add_inplace).
//
//   m3_swigluoai  h = clamp(g, max limit) * sigmoid(alpha * clamped g) * (clamp(u, -limit, limit) + 1), elementwise
//   m3_kv_store   the T new tokens' K or V rows (F32 [T][n_kv][128]) into the layer's cache at n_past.., in the
//                 cache's format (26.10.2026, Vadim: «при 32-битном хранении 512K требует 120 ГБ, так пусть не
//                 хранит в этом формате»): f32, f16, int8 (a scale per 128-wide row, absmax / 127) or 4-bit (a scale
//                 per 32 values, absmax / 7, the value + 8 in a nibble: the even element low, the odd one high)
//   m3_attention  causal attention of T query tokens over the layer's K/V cache (positions 0 .. n_past + T - 1),
//                 GQA (n_head query heads share n_kv key/value heads), one block per (head, token), 128 threads = one
//                 per dimension of a 128-wide head; the keys are taken in tiles of 32 with an online softmax (running
//                 max and sum), so any context length runs in fixed shared memory; K and V read in their format.
//                 Dense - for a context of up to 17 x 128 tokens exactly the model's MSA, which picks every block.
#include "dacan/m3/minimax_m3_gpu.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

__global__ void swigluoai_kernel(const float* g, const float* u, float* h, int64_t n, float alpha, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gc = fminf(g[i], limit);
    const float uc = fmaxf(-limit, fminf(u[i], limit));
    h[i] = gc / (1.0f + expf(-alpha * gc)) * (uc + 1.0f);
}

// a cached routed expert (26.10.2026): its gate and up rows' results times the expert's global scales, then swigluoai -
// what the CPU path computes per row (swigluoai(gate * s_gate, up * s_up))
__global__ void swigluoai_scaled_kernel(const float* g, const float* u, float* h, int64_t n, float sg, float su, float alpha,
                                        float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gc = fminf(g[i] * sg, limit);
    const float uc = fmaxf(-limit, fminf(u[i] * su, limit));
    h[i] = gc / (1.0f + expf(-alpha * gc)) * (uc + 1.0f);
}

// y += a x (a cached expert's down rows times its global scale and its routing weight, into the layer's sum)
__global__ void axpy_kernel(float* y, const float* x, float a, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

constexpr int kHead = 128;   // threads per block = the head dimension
constexpr int kTile = 32;    // keys per tile
constexpr int kGroup = 32;   // values per scale of the 4-bit format

using dacan::m3::KvFmt;

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// one block per (kv head, token): thread d stores element d of that row
template <int F>
__global__ void kv_store_kernel(const float* src, void* data, float* scale, int n_kv, int64_t pos0) {
    const int kvh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const float x = src[((int64_t) t * n_kv + kvh) * kHead + d];
    const int64_t r = (pos0 + t) * n_kv + kvh;                       // the row in the cache
    if constexpr (F == (int) KvFmt::F32) {
        ((float*) data)[r * kHead + d] = x;
    } else if constexpr (F == (int) KvFmt::F16) {
        ((__half*) data)[r * kHead + d] = __float2half(x);
    } else if constexpr (F == (int) KvFmt::I8) {
        __shared__ float wm[kHead / 32];
        float m = warp_max(fabsf(x));
        if ((d & 31) == 0) wm[d >> 5] = m;
        __syncthreads();
        m = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        const float s = m > 0.0f ? m / 127.0f : 1.0f;
        ((int8_t*) data)[r * kHead + d] = (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(x / s)));
        if (d == 0) scale[r] = s;
    } else {                                                         // Q4: a warp = a group of 32
        const float m = warp_max(fabsf(x));
        const float s = m > 0.0f ? m / 7.0f : 1.0f;
        const int q = (int) fmaxf(-8.0f, fminf(7.0f, rintf(x / s))) + 8;
        const int hi = __shfl_down_sync(0xffffffffu, q, 1);
        if ((d & 1) == 0) ((uint8_t*) data)[r * (kHead / 2) + d / 2] = (uint8_t) (q | (hi << 4));
        if ((d & 31) == 0) scale[r * (kHead / kGroup) + d / kGroup] = s;
    }
}

// element e of cache row r, in its format (the row scale of int8 is left to the caller: one multiply per row)
template <int F>
__device__ __forceinline__ float kv_at(const void* data, const float* scale, int64_t r, int e) {
    if constexpr (F == (int) KvFmt::F32) return ((const float*) data)[r * kHead + e];
    else if constexpr (F == (int) KvFmt::F16) return __half2float(((const __half*) data)[r * kHead + e]);
    else if constexpr (F == (int) KvFmt::I8) return (float) ((const int8_t*) data)[r * kHead + e];
    else {
        const uint8_t b = ((const uint8_t*) data)[r * (kHead / 2) + e / 2];
        const int q = (e & 1) ? (b >> 4) : (b & 15);
        return (float) (q - 8) * scale[r * (kHead / kGroup) + e / kGroup];
    }
}

template <int KF, int VF>
__global__ void attention_kernel(const float* q, const void* kd, const float* ks, const void* vd, const float* vs,
                                 float* out, int n_head, int n_kv, int64_t n_past, float scale) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int lane = d & 31, warp = d >> 5;
    const int kvh = h / (n_head / n_kv);
    const int64_t last = n_past + t;                                 // causal: keys 0 .. last
    const float qd = q[((int64_t) t * n_head + h) * kHead + d] * scale;
    __shared__ float qs[kHead];
    __shared__ float sc[kTile];
    qs[d] = qd;
    __syncthreads();
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int64_t j0 = 0; j0 <= last; j0 += kTile) {
        const int nj = (int) min((int64_t) kTile, last + 1 - j0);
        // 4 warps x 8 keys: each lane takes 4 of the 128 dims of a key, the warp sums them
        for (int jj = warp; jj < nj; jj += 4) {
            const int64_t r = (j0 + jj) * n_kv + kvh;
            float s = 0.0f;
            for (int e = lane; e < kHead; e += 32) s += qs[e] * kv_at<KF>(kd, ks, r, e);
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if constexpr (KF == (int) KvFmt::I8) s *= ks[r];
            if (lane == 0) sc[jj] = s;
        }
        __syncthreads();
        float mt = m;
        for (int jj = 0; jj < nj; ++jj) mt = fmaxf(mt, sc[jj]);
        const float corr = expf(m - mt);                            // m = -inf on the first tile: corr = 0
        l *= corr;
        acc *= corr;
        for (int jj = 0; jj < nj; ++jj) {
            const float p = expf(sc[jj] - mt);
            const int64_t r = (j0 + jj) * n_kv + kvh;
            float v = kv_at<VF>(vd, vs, r, d);
            if constexpr (VF == (int) KvFmt::I8) v *= vs[r];
            l += p;
            acc += p * v;
        }
        m = mt;
        __syncthreads();                                             // sc is rewritten by the next tile
    }
    out[((int64_t) t * n_head + h) * kHead + d] = acc / l;
}

template <int KF, int VF>
void launch_attention(const float* q, const void* kd, const float* ks, const void* vd, const float* vs, float* out, int T,
                      int n_head, int n_kv, int64_t n_past, float scale, cudaStream_t s) {
    attention_kernel<KF, VF><<<dim3((unsigned) n_head, (unsigned) T), kHead, 0, s>>>(q, kd, ks, vd, vs, out, n_head, n_kv,
                                                                                     n_past, scale);
}

// ---------------------------------------------------------------------------------------------------------------- MSA
// MiniMax Sparse Attention (26.10.2026; MiniMax, «MiniMax Sparse Attention», arXiv 2606.13392, and the config's
// sparse_attention_config): an index query per GQA group (H_idx = n_kv heads of 128) and one index key per token,
// both RMS-normed per head and roped like q / k; S[i][j] = q_idx(i) . k_idx(j) / sqrt(128), no softmax; a key block's
// score is the max of S over its causally visible tokens; each query attends, per group, to its own block (always)
// and the top k - 1 others (k = 16 blocks of 128: 2048 tokens), causal inside them.
constexpr int kQt = 8;       // queries a CUDA block of the score kernel takes
constexpr int kMaxSel = 32;  // the most blocks a query may select (16 in MiniMax-M3)

// one CUDA block per (key block, tile of kQt queries), one thread per key of the block (block size = 128): thread j
// scores its key against the tile's queries of every index head, then the block takes the max per (query, head)
template <int IF>
__global__ void index_scores_kernel(const float* iq, const void* ikd, const float* iks, float* scores, int T, int n_ih,
                                    int64_t n_past, int64_t max_blocks, float scale) {
    const int64_t b = blockIdx.x;                                  // the key block
    const int t0 = blockIdx.y * kQt, j = threadIdx.x;              // the queries' tile, this thread's key in the block
    const int nt = min(kQt, T - t0);
    __shared__ float qs[kQt * 4 * kHead];                          // the tile's index queries (n_ih <= 4)
    for (int x = j; x < nt * n_ih * kHead; x += kHead) qs[x] = iq[(int64_t) t0 * n_ih * kHead + x];
    __syncthreads();
    const int64_t pos = b * kHead + j;                             // this thread's key position
    float acc[kQt * 4];
#pragma unroll
    for (int a = 0; a < kQt * 4; ++a) acc[a] = 0.0f;
    if (pos <= n_past + t0 + nt - 1) {                             // a key no query of the tile sees: -inf below
        for (int d = 0; d < kHead; ++d) {
            const float kv = kv_at<IF>(ikd, iks, pos, d);
#pragma unroll
            for (int a = 0; a < kQt * 4; ++a)
                if (a < nt * n_ih) acc[a] += qs[a * kHead + d] * kv;
        }
    }
    float rs = 1.0f;
    if constexpr (IF == (int) KvFmt::I8) rs = (pos <= n_past + t0 + nt - 1) ? iks[pos] : 0.0f;
    __shared__ float wm[4][kQt * 4];                               // the 4 warps' maxima
    const int lane = j & 31, warp = j >> 5;
    for (int a = 0; a < nt * n_ih; ++a) {
        const int t = a / n_ih;
        float v = (pos <= n_past + t0 + t) ? acc[a] * rs * scale : -INFINITY;   // causal: key j <= query i
        v = warp_max(v);
        if (lane == 0) wm[warp][a] = v;
    }
    __syncthreads();
    if (j < nt * n_ih) {
        const float v = fmaxf(fmaxf(wm[0][j], wm[1][j]), fmaxf(wm[2][j], wm[3][j]));
        const int t = j / n_ih, r = j % n_ih;
        scores[((int64_t) (t0 + t) * n_ih + r) * max_blocks + b] = v;
    }
}

// one warp per (query, index head): its own block, then the top k - 1 others by score (ties: the lower block), the
// chosen blocks ascending into sel[(t * n_ih + r) * k ..], -1 past the last when the query has fewer than k blocks
__global__ void index_topk_kernel(float* scores, int* sel, int T, int n_ih, int64_t n_past, int64_t max_blocks, int k) {
    const int w = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= T * n_ih) return;
    const int t = w / n_ih;
    const int64_t nb = (n_past + t) / kHead + 1;                   // blocks 0 .. nb - 1 are visible to query t
    float* sc = scores + (int64_t) w * max_blocks;
    int* out = sel + (int64_t) w * k;
    int chosen[kMaxSel];
    int n = 0;
    if (nb <= k) {
        for (int64_t b = 0; b < nb; ++b) chosen[n++] = (int) b;
    } else {
        chosen[n++] = (int) (nb - 1);                              // the local block, always
        for (int round = 1; round < k; ++round) {
            float best = -INFINITY;
            int bi = -1;
            for (int64_t b = lane; b < nb - 1; b += 32) {     // ascending: the first of equal scores stays
                const float v = sc[b];
                if (v > best) { best = v; bi = (int) b; }
            }
            for (int o = 16; o > 0; o >>= 1) {                     // the warp's best: higher score, then lower block
                const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (oi >= 0 && (bi < 0 || ov > best || (ov == best && oi < bi))) { best = ov; bi = oi; }
            }
            if (bi < 0) break;
            if (lane == 0) sc[bi] = -INFINITY;                     // taken (the scores are this request's scratch)
            __syncwarp();
            chosen[n++] = bi;
        }
    }
    if (lane == 0) {
        for (int a = 1; a < n; ++a)                                // ascending: the same keys in the same order always
            for (int c = a; c > 0 && chosen[c - 1] > chosen[c]; --c) {
                const int x = chosen[c];
                chosen[c] = chosen[c - 1];
                chosen[c - 1] = x;
            }
        for (int a = 0; a < k; ++a) out[a] = a < n ? chosen[a] : -1;
    }
}

// the attention kernel over the selected blocks only: head h reads its group's selection (n_head / n_ih heads a group)
template <int KF, int VF>
__global__ void sparse_attention_kernel(const float* q, const void* kd, const float* ks, const void* vd, const float* vs,
                                        const int* sel, float* out, int n_head, int n_kv, int n_ih, int k, int64_t n_past,
                                        float scale) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int lane = d & 31, warp = d >> 5;
    const int kvh = h / (n_head / n_kv), r = h / (n_head / n_ih);
    const int64_t last = n_past + t;
    const float qd = q[((int64_t) t * n_head + h) * kHead + d] * scale;
    __shared__ float qs[kHead];
    __shared__ float sc[kTile];
    qs[d] = qd;
    __syncthreads();
    const int* my = sel + ((int64_t) t * n_ih + r) * k;
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int s = 0; s < k; ++s) {
        const int b = my[s];
        if (b < 0) break;
        const int64_t first = (int64_t) b * kHead, end = min(first + kHead - 1, last);   // causal inside the block
        for (int64_t j0 = first; j0 <= end; j0 += kTile) {
            const int nj = (int) min((int64_t) kTile, end + 1 - j0);
            for (int jj = warp; jj < nj; jj += 4) {
                const int64_t rr = (j0 + jj) * n_kv + kvh;
                float x = 0.0f;
                for (int e = lane; e < kHead; e += 32) x += qs[e] * kv_at<KF>(kd, ks, rr, e);
                for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
                if constexpr (KF == (int) KvFmt::I8) x *= ks[rr];
                if (lane == 0) sc[jj] = x;
            }
            __syncthreads();
            float mt = m;
            for (int jj = 0; jj < nj; ++jj) mt = fmaxf(mt, sc[jj]);
            const float corr = expf(m - mt);
            l *= corr;
            acc *= corr;
            for (int jj = 0; jj < nj; ++jj) {
                const float p = expf(sc[jj] - mt);
                const int64_t rr = (j0 + jj) * n_kv + kvh;
                float v = kv_at<VF>(vd, vs, rr, d);
                if constexpr (VF == (int) KvFmt::I8) v *= vs[rr];
                l += p;
                acc += p * v;
            }
            m = mt;
            __syncthreads();
        }
    }
    out[((int64_t) t * n_head + h) * kHead + d] = acc / l;
}

template <int KF, int VF>
void launch_sparse(const float* q, const void* kd, const float* ks, const void* vd, const float* vs, const int* sel, float* out,
                   int T, int n_head, int n_kv, int n_ih, int k, int64_t n_past, float scale, cudaStream_t s) {
    sparse_attention_kernel<KF, VF><<<dim3((unsigned) n_head, (unsigned) T), kHead, 0, s>>>(q, kd, ks, vd, vs, sel, out, n_head,
                                                                                            n_kv, n_ih, k, n_past, scale);
}

// ------------------------------------------------------------------------------------------- the grouped attention
// 26.10.2026 (Vadim «Делай пока не получишь скорости как у 3.8 флеш»): the attention of a chunk, one CUDA block per
// (query token, KV head) with all the query heads of the group (16 in MiniMax-M3: 64 heads over 4 KV heads, one index
// head each).  A tile of 32 keys is read from the cache and dequantized ONCE into shared memory for the group's heads -
// the per-head kernels above read and dequantized it once per head, and each of their 128 threads ran the tile's max
// and exp on its own: a chunk of 512 at 4K positions waited 2.6 s of its 6.9 on the cards.  A warp takes two heads:
// lane j scores key j of the tile against both, the warp's online softmax (running max and sum), then lane l
// accumulates dimensions 4l .. 4l+3 of both heads.  Dense (sel null: keys 0 .. n_past + t) or MSA (the group's
// selected blocks, causal inside them).  The same keys in the same order as the per-head kernels: the sums differ in
// their float order only.
constexpr int kGt = 32;   // keys a tile (a warp's lanes)
constexpr int kGh = 16;   // the most heads a group

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int KF, int VF>
__global__ void grouped_attention_kernel(const float* q, const void* kd, const float* ks, const void* vd, const float* vs,
                                         const int* sel, int n_ih, int k, float* out, int n_head, int n_kv, int64_t n_past,
                                         float scale) {
    const int t = blockIdx.x, g = blockIdx.y;
    const int hpg = n_head / n_kv, h0 = g * hpg;                   // the group's heads: h0 .. h0 + hpg - 1
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nthr = blockDim.x;
    const int64_t last = n_past + t;                               // causal: keys 0 .. last
    __shared__ __align__(16) float qs[kGh][kHead];                 // the group's queries, scaled
    __shared__ __align__(16) float ksh[kGt][kHead + 1];            // the tile's keys (padded: lane j reads row j)
    __shared__ __align__(16) float vsh[kGt][kHead];                // the tile's values
    for (int x = threadIdx.x; x < hpg * kHead; x += nthr)
        qs[x / kHead][x % kHead] = q[((int64_t) t * n_head + h0) * kHead + x] * scale;
    const int ha = 2 * warp, hb = 2 * warp + 1;                    // this warp's heads (hpg = 2 x the warps)
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;
    float acca[4] = {0.0f, 0.0f, 0.0f, 0.0f}, accb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // MSA: the selection of the group's index head (n_head / n_ih heads an index head, the group inside one)
    const int* my = sel ? sel + ((int64_t) t * n_ih + h0 / (n_head / n_ih)) * k : nullptr;
    const int passes = sel ? k : 1;
    for (int s = 0; s < passes; ++s) {
        int64_t first = 0, end = last;                             // dense: the whole prefix in one pass
        if (my) {
            const int b = my[s];
            if (b < 0) break;
            first = (int64_t) b * kHead;
            end = min(first + kHead - 1, last);                    // causal inside the block
        }
        for (int64_t j0 = first; j0 <= end; j0 += kGt) {
            const int nj = (int) min((int64_t) kGt, end + 1 - j0);
            __syncthreads();                                       // qs written / the last tile read by every warp
            for (int x = threadIdx.x; x < kGt * kHead; x += nthr) {
                const int jj = x / kHead, e = x % kHead;
                float kv = 0.0f, vv = 0.0f;
                if (jj < nj) {
                    const int64_t r = (j0 + jj) * n_kv + g;
                    kv = kv_at<KF>(kd, ks, r, e);
                    if constexpr (KF == (int) KvFmt::I8) kv *= ks[r];
                    vv = kv_at<VF>(vd, vs, r, e);
                    if constexpr (VF == (int) KvFmt::I8) vv *= vs[r];
                }
                ksh[jj][e] = kv;
                vsh[jj][e] = vv;
            }
            __syncthreads();
            float sa = -INFINITY, sb = -INFINITY;
            if (lane < nj) {
                float xa = 0.0f, xb = 0.0f;
#pragma unroll 8
                for (int e = 0; e < kHead; ++e) {
                    const float kk = ksh[lane][e];
                    xa += qs[ha][e] * kk;
                    xb += qs[hb][e] * kk;
                }
                sa = xa;
                sb = xb;
            }
            const float na = fmaxf(ma, warp_max(sa)), nb = fmaxf(mb, warp_max(sb));
            const float ca = expf(ma - na), cb = expf(mb - nb);   // the first tile: exp(-inf) = 0
            const float pa = lane < nj ? expf(sa - na) : 0.0f, pb = lane < nj ? expf(sb - nb) : 0.0f;
            la = la * ca + warp_sum(pa);
            lb = lb * cb + warp_sum(pb);
            ma = na;
            mb = nb;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                acca[u] *= ca;
                accb[u] *= cb;
            }
            for (int jj = 0; jj < nj; ++jj) {
                const float wa = __shfl_sync(0xffffffffu, pa, jj), wb = __shfl_sync(0xffffffffu, pb, jj);
                const float4 v = *reinterpret_cast<const float4*>(&vsh[jj][4 * lane]);
                acca[0] += wa * v.x;
                acca[1] += wa * v.y;
                acca[2] += wa * v.z;
                acca[3] += wa * v.w;
                accb[0] += wb * v.x;
                accb[1] += wb * v.y;
                accb[2] += wb * v.z;
                accb[3] += wb * v.w;
            }
        }
    }
    float* oa = out + ((int64_t) t * n_head + h0 + ha) * kHead + 4 * lane;
    float* ob = out + ((int64_t) t * n_head + h0 + hb) * kHead + 4 * lane;
    const float ia = 1.0f / la, ib = 1.0f / lb;
    *reinterpret_cast<float4*>(oa) = make_float4(acca[0] * ia, acca[1] * ia, acca[2] * ia, acca[3] * ia);
    *reinterpret_cast<float4*>(ob) = make_float4(accb[0] * ib, accb[1] * ib, accb[2] * ib, accb[3] * ib);
}

// ----------------------------------------------------------------------------------- the split attention (decode)
// 26.10.2026: a few query tokens (decode: one) - the grouped kernel's work cut into kSplits pieces of at most one block
// of 128 keys each, so a token's attention runs as T x n_kv x 16 CUDA blocks instead of 64 per-head ones whose 128
// threads each ran the tile's max and exp (19 ms of a token's 36 on the cards at 1.1K positions).  Split s takes the
// group's selected block s (MSA) or the keys [128 s, 128 s + 127] (dense, up to 16 blocks = exactly MSA's case); each
// writes its partial running max, sum and accumulators per head, and split_combine_kernel merges them.
constexpr int kSplits = 16;   // = MSA's top-k blocks; dense attention goes up to 16 blocks of 128
constexpr int kPart = kHead + 4;   // a head's partial: 128 accumulators, its max and sum - 16-byte rows for the float4 stores

template <int KF, int VF>
__global__ void split_attention_kernel(const float* q, const void* kd, const float* ks, const void* vd, const float* vs,
                                       const int* sel, int n_ih, int k, float* part, int n_head, int n_kv, int64_t n_past,
                                       float scale) {
    const int t = blockIdx.x, g = blockIdx.y, sp = blockIdx.z;
    const int hpg = n_head / n_kv, h0 = g * hpg;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nthr = blockDim.x;
    const int64_t last = n_past + t;
    const int ha = 2 * warp, hb = 2 * warp + 1;
    float* pa = part + ((((int64_t) t * n_kv + g) * kSplits + sp) * kGh + ha) * kPart;
    float* pb = pa + kPart;
    int64_t first = (int64_t) sp * kHead, end = -1;               // this split's keys [first, end]
    if (sel) {
        const int b = sp < k ? sel[((int64_t) t * n_ih + h0 / (n_head / n_ih)) * k + sp] : -1;
        if (b >= 0) {
            first = (int64_t) b * kHead;
            end = min(first + kHead - 1, last);
        }
    } else if (first <= last) {
        end = min(first + kHead - 1, last);
    }
    if (end < first) {                                             // nothing here: an empty partial
        *reinterpret_cast<float4*>(pa + 4 * lane) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(pb + 4 * lane) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0) {
            pa[kHead] = pb[kHead] = -INFINITY;
            pa[kHead + 1] = pb[kHead + 1] = 0.0f;
        }
        return;
    }
    __shared__ __align__(16) float qs[kGh][kHead];
    __shared__ __align__(16) float ksh[kGt][kHead + 1];
    __shared__ __align__(16) float vsh[kGt][kHead];
    for (int x = threadIdx.x; x < hpg * kHead; x += nthr)
        qs[x / kHead][x % kHead] = q[((int64_t) t * n_head + h0) * kHead + x] * scale;
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;
    float acca[4] = {0.0f, 0.0f, 0.0f, 0.0f}, accb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int64_t j0 = first; j0 <= end; j0 += kGt) {
        const int nj = (int) min((int64_t) kGt, end + 1 - j0);
        __syncthreads();
        for (int x = threadIdx.x; x < kGt * kHead; x += nthr) {
            const int jj = x / kHead, e = x % kHead;
            float kv = 0.0f, vv = 0.0f;
            if (jj < nj) {
                const int64_t r = (j0 + jj) * n_kv + g;
                kv = kv_at<KF>(kd, ks, r, e);
                if constexpr (KF == (int) KvFmt::I8) kv *= ks[r];
                vv = kv_at<VF>(vd, vs, r, e);
                if constexpr (VF == (int) KvFmt::I8) vv *= vs[r];
            }
            ksh[jj][e] = kv;
            vsh[jj][e] = vv;
        }
        __syncthreads();
        float sa = -INFINITY, sb = -INFINITY;
        if (lane < nj) {
            float xa = 0.0f, xb = 0.0f;
#pragma unroll 8
            for (int e = 0; e < kHead; ++e) {
                const float kk = ksh[lane][e];
                xa += qs[ha][e] * kk;
                xb += qs[hb][e] * kk;
            }
            sa = xa;
            sb = xb;
        }
        const float na = fmaxf(ma, warp_max(sa)), nb = fmaxf(mb, warp_max(sb));
        const float ca = expf(ma - na), cb = expf(mb - nb);
        const float wa0 = lane < nj ? expf(sa - na) : 0.0f, wb0 = lane < nj ? expf(sb - nb) : 0.0f;
        la = la * ca + warp_sum(wa0);
        lb = lb * cb + warp_sum(wb0);
        ma = na;
        mb = nb;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            acca[u] *= ca;
            accb[u] *= cb;
        }
        for (int jj = 0; jj < nj; ++jj) {
            const float wa = __shfl_sync(0xffffffffu, wa0, jj), wb = __shfl_sync(0xffffffffu, wb0, jj);
            const float4 v = *reinterpret_cast<const float4*>(&vsh[jj][4 * lane]);
            acca[0] += wa * v.x;
            acca[1] += wa * v.y;
            acca[2] += wa * v.z;
            acca[3] += wa * v.w;
            accb[0] += wb * v.x;
            accb[1] += wb * v.y;
            accb[2] += wb * v.z;
            accb[3] += wb * v.w;
        }
    }
    *reinterpret_cast<float4*>(pa + 4 * lane) = make_float4(acca[0], acca[1], acca[2], acca[3]);
    *reinterpret_cast<float4*>(pb + 4 * lane) = make_float4(accb[0], accb[1], accb[2], accb[3]);
    if (lane == 0) {
        pa[kHead] = ma;
        pa[kHead + 1] = la;
        pb[kHead] = mb;
        pb[kHead + 1] = lb;
    }
}

// one block per (token, head), a thread per dimension: the splits' partials merged by their running maxima
__global__ void split_combine_kernel(const float* part, float* out, int n_head, int n_kv) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int hpg = n_head / n_kv, g = h / hpg, hh = h % hpg;
    const float* p0 = part + (((int64_t) t * n_kv + g) * kSplits * kGh + hh) * kPart;
    float m = -INFINITY;
    for (int s = 0; s < kSplits; ++s) m = fmaxf(m, p0[(int64_t) s * kGh * kPart + kHead]);
    float l = 0.0f, a = 0.0f;
    for (int s = 0; s < kSplits; ++s) {
        const float* p = p0 + (int64_t) s * kGh * kPart;
        const float ls = p[kHead + 1];
        if (ls == 0.0f) continue;
        const float w = expf(p[kHead] - m);
        l += w * ls;
        a += w * p[d];
    }
    out[((int64_t) t * n_head + h) * kHead + d] = a / l;
}

template <int KF, int VF>
void launch_split(const float* q, const void* kd, const float* ks, const void* vd, const float* vs, const int* sel, int n_ih,
                  int k, float* part, float* out, int T, int n_head, int n_kv, int64_t n_past, float scale, cudaStream_t s) {
    const int threads = (n_head / n_kv / 2) * 32;
    split_attention_kernel<KF, VF><<<dim3((unsigned) T, (unsigned) n_kv, (unsigned) kSplits), threads, 0, s>>>(
        q, kd, ks, vd, vs, sel, n_ih, k, part, n_head, n_kv, n_past, scale);
    split_combine_kernel<<<dim3((unsigned) T, (unsigned) n_head), kHead, 0, s>>>(part, out, n_head, n_kv);
}

/// the grouped kernel serves a chunk (T >= kGroupedMinT; a single token keeps the per-head kernels: one block per head)
/// when the group is an even number of heads up to 16 and, with MSA, one index head covers the group
constexpr int kGroupedMinT = 16;
bool grouped_ok(int T, int n_head, int n_kv, int n_ih) {
    if (T < kGroupedMinT || n_kv <= 0 || n_head % n_kv) return false;
    const int hpg = n_head / n_kv;
    if (hpg % 2 || hpg > kGh) return false;
    return n_ih <= 0 || (n_head % n_ih == 0 && (n_head / n_ih) % hpg == 0);
}

template <int KF, int VF>
void launch_grouped(const float* q, const void* kd, const float* ks, const void* vd, const float* vs, const int* sel, int n_ih,
                    int k, float* out, int T, int n_head, int n_kv, int64_t n_past, float scale, cudaStream_t s) {
    const int threads = (n_head / n_kv / 2) * 32;
    grouped_attention_kernel<KF, VF><<<dim3((unsigned) T, (unsigned) n_kv), threads, 0, s>>>(q, kd, ks, vd, vs, sel, n_ih, k, out,
                                                                                             n_head, n_kv, n_past, scale);
}

}  // namespace

namespace dacan::m3 {

size_t kv_row_bytes(KvFmt f) {
    switch (f) {
        case KvFmt::F32: return kHead * 4;
        case KvFmt::F16: return kHead * 2;
        case KvFmt::I8: return kHead;
        case KvFmt::Q4: return kHead / 2;
    }
    return 0;
}

size_t kv_row_scales(KvFmt f) { return f == KvFmt::I8 ? 1 : f == KvFmt::Q4 ? kHead / kGroup : 0; }

void gpu_swigluoai(const float* g, const float* u, float* h, int64_t n, float alpha, float limit, void* stream) {
    const int threads = 256;
    swigluoai_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, (cudaStream_t) stream>>>(g, u, h, n, alpha, limit);
}

void gpu_swigluoai_scaled(const float* g, const float* u, float* h, int64_t n, float sg, float su, float alpha, float limit,
                          void* stream) {
    const int threads = 256;
    swigluoai_scaled_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, (cudaStream_t) stream>>>(g, u, h, n, sg, su,
                                                                                                           alpha, limit);
}

void gpu_axpy(float* y, const float* x, float a, int64_t n, void* stream) {
    const int threads = 256;
    axpy_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, (cudaStream_t) stream>>>(y, x, a, n);
}

namespace {
// out[t][i] += (... (0 + c0 cd0[i]) + c1 cd1[i] ...) over the batch's experts of token t, as fused multiply-adds in
// order - what the zeroed o3, an axpy (y += a x, contracted) per expert and the add of o3 gave
__global__ void expert_combine_kernel(float* __restrict__ out, const float* __restrict__ cd, ExpertCombine k, int n,
                                      int64_t E, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = (int) (i / E);
    const int64_t e = i % E;
    float s = 0.0f;
    for (int p = 0; p < n; ++p)
        if (k.t[p] == t) s = fmaf(k.c[p], cd[(size_t) p * E + e], s);
    out[i] += s;
}
}  // namespace

void gpu_expert_combine(float* out, const float* cd, const ExpertCombine& k, int n, int64_t n_embd, int T, void* stream) {
    if (n <= 0) return;
    const int64_t total = (int64_t) T * n_embd;
    const int threads = 256;
    expert_combine_kernel<<<(unsigned) ((total + threads - 1) / threads), threads, 0, (cudaStream_t) stream>>>(out, cd, k, n,
                                                                                                             n_embd, total);
}

bool gpu_kv_store(const float* src, int T, int n_kv, int head_dim, KvFmt f, void* data, float* scale, int64_t n_past,
                  void* stream) {
    if (head_dim != kHead || T <= 0 || n_kv <= 0) return false;
    const dim3 grid((unsigned) n_kv, (unsigned) T);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (f) {
        case KvFmt::F32: kv_store_kernel<(int) KvFmt::F32><<<grid, kHead, 0, s>>>(src, data, scale, n_kv, n_past); break;
        case KvFmt::F16: kv_store_kernel<(int) KvFmt::F16><<<grid, kHead, 0, s>>>(src, data, scale, n_kv, n_past); break;
        case KvFmt::I8: kv_store_kernel<(int) KvFmt::I8><<<grid, kHead, 0, s>>>(src, data, scale, n_kv, n_past); break;
        case KvFmt::Q4: kv_store_kernel<(int) KvFmt::Q4><<<grid, kHead, 0, s>>>(src, data, scale, n_kv, n_past); break;
    }
    return true;
}

bool gpu_attention(const float* q, const void* kd, const float* ks, KvFmt kf, const void* vd, const float* vs, KvFmt vf,
                   float* out, int T, int n_head, int n_kv, int head_dim, int64_t n_past, float scale, void* stream) {
    if (head_dim != kHead || n_kv <= 0 || n_head % n_kv != 0 || T <= 0) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    constexpr int F32 = (int) KvFmt::F32, F16 = (int) KvFmt::F16, I8 = (int) KvFmt::I8, Q4 = (int) KvFmt::Q4;
    if (grouped_ok(T, n_head, n_kv, 0)) {             // a chunk: the group's heads together (the grouped kernel)
        if (kf == KvFmt::F32 && vf == KvFmt::F32) launch_grouped<F32, F32>(q, kd, ks, vd, vs, nullptr, 0, 0, out, T, n_head, n_kv, n_past, scale, s);
        else if (kf == KvFmt::F16 && vf == KvFmt::F16) launch_grouped<F16, F16>(q, kd, ks, vd, vs, nullptr, 0, 0, out, T, n_head, n_kv, n_past, scale, s);
        else if (kf == KvFmt::I8 && vf == KvFmt::I8) launch_grouped<I8, I8>(q, kd, ks, vd, vs, nullptr, 0, 0, out, T, n_head, n_kv, n_past, scale, s);
        else if (kf == KvFmt::I8 && vf == KvFmt::Q4) launch_grouped<I8, Q4>(q, kd, ks, vd, vs, nullptr, 0, 0, out, T, n_head, n_kv, n_past, scale, s);
        else if (kf == KvFmt::Q4 && vf == KvFmt::Q4) launch_grouped<Q4, Q4>(q, kd, ks, vd, vs, nullptr, 0, 0, out, T, n_head, n_kv, n_past, scale, s);
        else return false;
        return true;
    }
    if (kf == KvFmt::F32 && vf == KvFmt::F32) launch_attention<F32, F32>(q, kd, ks, vd, vs, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::F16 && vf == KvFmt::F16) launch_attention<F16, F16>(q, kd, ks, vd, vs, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::I8 && vf == KvFmt::I8) launch_attention<I8, I8>(q, kd, ks, vd, vs, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::I8 && vf == KvFmt::Q4) launch_attention<I8, Q4>(q, kd, ks, vd, vs, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::Q4 && vf == KvFmt::Q4) launch_attention<Q4, Q4>(q, kd, ks, vd, vs, out, T, n_head, n_kv, n_past, scale, s);
    else return false;
    return true;
}

size_t split_scratch_floats(int t_max, int n_kv) { return (size_t) t_max * n_kv * kSplits * kGh * kPart; }
int split_max_t() { return kGroupedMinT - 1; }

bool gpu_attention_split(const float* q, const void* kd, const float* ks, KvFmt kf, const void* vd, const float* vs, KvFmt vf,
                         const int* sel, int n_ih, int k, float* part, float* out, int T, int n_head, int n_kv, int head_dim,
                         int64_t n_past, float scale, void* stream) {
    if (head_dim != kHead || n_kv <= 0 || n_head % n_kv || T <= 0 || T >= kGroupedMinT) return false;
    const int hpg = n_head / n_kv;
    if (hpg % 2 || hpg > kGh) return false;
    if (sel && (k > kSplits || n_ih <= 0 || n_head % n_ih || (n_head / n_ih) % hpg)) return false;
    if (!sel && n_past + T > (int64_t) kSplits * kHead) return false;   // dense: up to 16 blocks of 128
    const cudaStream_t s = (cudaStream_t) stream;
    constexpr int F32 = (int) KvFmt::F32, F16 = (int) KvFmt::F16, I8 = (int) KvFmt::I8, Q4 = (int) KvFmt::Q4;
    if (kf == KvFmt::F32 && vf == KvFmt::F32) launch_split<F32, F32>(q, kd, ks, vd, vs, sel, n_ih, k, part, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::F16 && vf == KvFmt::F16) launch_split<F16, F16>(q, kd, ks, vd, vs, sel, n_ih, k, part, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::I8 && vf == KvFmt::I8) launch_split<I8, I8>(q, kd, ks, vd, vs, sel, n_ih, k, part, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::I8 && vf == KvFmt::Q4) launch_split<I8, Q4>(q, kd, ks, vd, vs, sel, n_ih, k, part, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::Q4 && vf == KvFmt::Q4) launch_split<Q4, Q4>(q, kd, ks, vd, vs, sel, n_ih, k, part, out, T, n_head, n_kv, n_past, scale, s);
    else return false;
    return true;
}

bool gpu_index_scores(const float* iq, const void* ikd, const float* iks, KvFmt f, float* scores, int T, int n_ih, int dim,
                      int block, int64_t n_past, int64_t max_blocks, float scale, void* stream) {
    if (dim != kHead || block != kHead || n_ih <= 0 || n_ih > 4 || T <= 0) return false;
    const int64_t nb = (n_past + T + kHead - 1) / kHead;           // the blocks any query of the chunk sees
    if (nb > max_blocks) return false;
    const dim3 grid((unsigned) nb, (unsigned) ((T + kQt - 1) / kQt));
    const cudaStream_t s = (cudaStream_t) stream;
    switch (f) {
        case KvFmt::F32: index_scores_kernel<(int) KvFmt::F32><<<grid, kHead, 0, s>>>(iq, ikd, iks, scores, T, n_ih, n_past, max_blocks, scale); break;
        case KvFmt::F16: index_scores_kernel<(int) KvFmt::F16><<<grid, kHead, 0, s>>>(iq, ikd, iks, scores, T, n_ih, n_past, max_blocks, scale); break;
        case KvFmt::I8: index_scores_kernel<(int) KvFmt::I8><<<grid, kHead, 0, s>>>(iq, ikd, iks, scores, T, n_ih, n_past, max_blocks, scale); break;
        case KvFmt::Q4: index_scores_kernel<(int) KvFmt::Q4><<<grid, kHead, 0, s>>>(iq, ikd, iks, scores, T, n_ih, n_past, max_blocks, scale); break;
    }
    return true;
}

bool gpu_index_topk(float* scores, int* sel, int T, int n_ih, int block, int64_t n_past, int64_t max_blocks, int k, void* stream) {
    if (block != kHead || k <= 0 || k > kMaxSel || T <= 0) return false;
    const int warps = T * n_ih, per = 4;                           // 4 warps a CUDA block
    index_topk_kernel<<<(unsigned) ((warps + per - 1) / per), per * 32, 0, (cudaStream_t) stream>>>(scores, sel, T, n_ih, n_past,
                                                                                                   max_blocks, k);
    return true;
}

bool gpu_sparse_attention(const float* q, const void* kd, const float* ks, KvFmt kf, const void* vd, const float* vs, KvFmt vf,
                          const int* sel, float* out, int T, int n_head, int n_kv, int n_ih, int k, int head_dim, int block,
                          int64_t n_past, float scale, void* stream) {
    if (head_dim != kHead || block != kHead || n_kv <= 0 || n_head % n_kv || n_ih <= 0 || n_head % n_ih || T <= 0 || k > kMaxSel)
        return false;
    const cudaStream_t s = (cudaStream_t) stream;
    constexpr int F32 = (int) KvFmt::F32, F16 = (int) KvFmt::F16, I8 = (int) KvFmt::I8, Q4 = (int) KvFmt::Q4;
    if (grouped_ok(T, n_head, n_kv, n_ih)) {          // a chunk: the group's heads together over the group's blocks
        if (kf == KvFmt::F32 && vf == KvFmt::F32) launch_grouped<F32, F32>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past, scale, s);
        else if (kf == KvFmt::F16 && vf == KvFmt::F16) launch_grouped<F16, F16>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past, scale, s);
        else if (kf == KvFmt::I8 && vf == KvFmt::I8) launch_grouped<I8, I8>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past, scale, s);
        else if (kf == KvFmt::I8 && vf == KvFmt::Q4) launch_grouped<I8, Q4>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past, scale, s);
        else if (kf == KvFmt::Q4 && vf == KvFmt::Q4) launch_grouped<Q4, Q4>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past, scale, s);
        else return false;
        return true;
    }
    if (kf == KvFmt::F32 && vf == KvFmt::F32) launch_sparse<F32, F32>(q, kd, ks, vd, vs, sel, out, T, n_head, n_kv, n_ih, k, n_past, scale, s);
    else if (kf == KvFmt::F16 && vf == KvFmt::F16) launch_sparse<F16, F16>(q, kd, ks, vd, vs, sel, out, T, n_head, n_kv, n_ih, k, n_past, scale, s);
    else if (kf == KvFmt::I8 && vf == KvFmt::I8) launch_sparse<I8, I8>(q, kd, ks, vd, vs, sel, out, T, n_head, n_kv, n_ih, k, n_past, scale, s);
    else if (kf == KvFmt::I8 && vf == KvFmt::Q4) launch_sparse<I8, Q4>(q, kd, ks, vd, vs, sel, out, T, n_head, n_kv, n_ih, k, n_past, scale, s);
    else if (kf == KvFmt::Q4 && vf == KvFmt::Q4) launch_sparse<Q4, Q4>(q, kd, ks, vd, vs, sel, out, T, n_head, n_kv, n_ih, k, n_past, scale, s);
    else return false;
    return true;
}

// ---- 26.10.2026: the attention of a chunk on the tensor cores (MSA or dense) -------------------------------------------
// The grouped kernel computed QK and PV in FP32 on the SIMT units (~1.8 TFLOPS: at 16K positions 1.14 s of a 512-token
// chunk's 1.42 on the cards).  Here one warp takes one (query token, KV group): the group's 16 heads are the 16 rows of
// Turing's mma.sync m16n8k8 (FP16 in, FP32 accumulate), the keys go in tiles of 16 - K row-major and V transposed in the
// warp's own shared memory, dequantized from the cache's format - and the softmax runs online in registers, the S tile's
// accumulators becoming P's A fragments as they are (FlashAttention-2's layout).  The same keys as the grouped kernel
// (the group's selected blocks, causal inside them; dense: 0 .. n_past + t); Q, K, P and V rounded to FP16.
namespace {

constexpr int kMmaHeads = 16;      // the rows of an mma tile = the heads of a group
constexpr int kMmaKeys = 16;       // keys a tile
constexpr int kKs = kHead + 8;     // a K row in shared memory (halves; 8 padding: conflict-free B-fragment reads)
constexpr int kVs = 24;            // a V^T row (one dimension, the tile's 16 keys; padded to 24 halves)
constexpr int kMmaWarps = 2;       // warps (pairs) a CUDA block: 21 KB of shared memory, three blocks an SM

__device__ __forceinline__ void mma_16816_8(float c[4], const uint32_t a[2], uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// value e of one cache row in its format, its scale applied (int8: the row's; 4-bit: kv_at's per 32 values)
template <int F>
__device__ __forceinline__ float kv_val(const void* data, const float* scale, int64_t r, int e) {
    if constexpr (F == (int) KvFmt::I8) return kv_at<F>(data, scale, r, e) * scale[r];
    else return kv_at<F>(data, scale, r, e);
}

// a lane's 64 values of one cache row (dimensions d0 .. d0 + 63) into FP16 at put(e, value): 16 bytes read at a time for
// int8 and 4-bit rows, no array of 64 held (registers: the warp keeps Q's fragments and O's accumulators)
template <int F, class Put>
__device__ __forceinline__ void row64(const void* data, const float* scale, int64_t r, int d0, Put put) {
    if constexpr (F == (int) KvFmt::I8) {
        const int4* p = reinterpret_cast<const int4*>((const int8_t*) data + r * kHead + d0);
        const float s = scale[r];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int4 w = p[i];
            const int8_t* b = reinterpret_cast<const int8_t*>(&w);
#pragma unroll
            for (int j = 0; j < 16; j += 2) put(16 * i + j, (float) b[j] * s, (float) b[j + 1] * s);
        }
    } else if constexpr (F == (int) KvFmt::Q4) {
        const int4* p = reinterpret_cast<const int4*>((const uint8_t*) data + r * (kHead / 2) + d0 / 2);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int4 w = p[i];
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&w);
            const float s = scale[r * (kHead / kGroup) + (d0 + 32 * i) / kGroup];
#pragma unroll
            for (int j = 0; j < 16; ++j)
                put(32 * i + 2 * j, (float) ((int) (b[j] & 15) - 8) * s, (float) ((int) (b[j] >> 4) - 8) * s);
        }
    } else {
        for (int e = 0; e < 64; e += 2) put(e, kv_val<F>(data, scale, r, d0 + e), kv_val<F>(data, scale, r, d0 + e + 1));
    }
}

template <int KF, int VF>
__global__ void __launch_bounds__(kMmaWarps * 32) mma_attention_kernel(const float* q, const void* kd, const float* ks,
                                                                        const void* vd, const float* vs, const int* sel, int n_ih,
                                                                        int k, float* out, int T, int n_head, int n_kv,
                                                                        int64_t n_past, float scale) {
    __shared__ __align__(16) __half ksm[kMmaWarps][kMmaKeys * kKs];
    __shared__ __align__(16) __half vsm[kMmaWarps][kHead * kVs];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pair = blockIdx.x * kMmaWarps + warp;
    if (pair >= T * n_kv) return;                                   // a whole warp leaves (no block-wide syncs below)
    const int t = pair / n_kv, g = pair % n_kv;
    const int h0 = g * kMmaHeads, gr = lane >> 2, qd = lane & 3;     // the mma's row group and its quad position
    const int64_t last = n_past + t;
    __half* K = ksm[warp];
    __half* V = vsm[warp];
    // Q's A fragments for the 16 k-steps of 8 dimensions: rows gr and gr + 8, dimensions 8 ks + 2 qd + {0, 1}
    uint32_t qa[kHead / 8][2];
    const float* q0 = q + ((int64_t) t * n_head + h0 + gr) * kHead;
    const float* q1 = q0 + (int64_t) 8 * kHead;
#pragma unroll
    for (int s = 0; s < kHead / 8; ++s) {
        const int d = 8 * s + 2 * qd;
        qa[s][0] = pack_h2(q0[d] * scale, q0[d + 1] * scale);
        qa[s][1] = pack_h2(q1[d] * scale, q1[d + 1] * scale);
    }
    float o[kHead / 8][4];
#pragma unroll
    for (int n = 0; n < kHead / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;     // rows gr and gr + 8
    const int* my = sel ? sel + ((int64_t) t * n_ih + h0 / (n_head / n_ih)) * k : nullptr;
    const int64_t n_blocks = sel ? k : last / kHead + 1;
    for (int64_t bi = 0; bi < n_blocks; ++bi) {
        const int64_t b = my ? my[bi] : bi;
        if (b < 0) break;
        const int64_t first = b * kHead, end = min(first + kHead - 1, last);   // causal inside the block
        for (int64_t j0 = first; j0 <= end; j0 += kMmaKeys) {
            // the tile's 16 keys: lane -> key lane / 2, dimensions 64 (lane & 1) .. + 63, K as rows, V transposed (a
            // dimension a row); past `end`: zeros (P is 0 there, and 0 x a stale value must not be a NaN)
            {
                const int jj = lane >> 1, d0 = 64 * (lane & 1);
                const int64_t pos = j0 + jj;
                __half* kr = K + jj * kKs + d0;
                __half* vc = V + d0 * kVs + jj;
                if (pos <= end) {
                    const int64_t r = pos * n_kv + g;
                    row64<KF>(kd, ks, r, d0, [&](int e, float a, float b) {
                        *reinterpret_cast<uint32_t*>(kr + e) = pack_h2(a, b);
                    });
                    row64<VF>(vd, vs, r, d0, [&](int e, float a, float b) {
                        vc[e * kVs] = __float2half(a);
                        vc[(e + 1) * kVs] = __float2half(b);
                    });
                } else {
                    for (int e = 0; e < 64; e += 2) {
                        *reinterpret_cast<uint32_t*>(kr + e) = 0u;
                        vc[e * kVs] = vc[(e + 1) * kVs] = __float2half(0.0f);
                    }
                }
            }
            __syncwarp();
            // S = Q K^T: two n-tiles of 8 keys
            float s[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
                const __half* kr = K + (8 * j + gr) * kKs + 2 * qd;
#pragma unroll
                for (int st = 0; st < kHead / 8; ++st)
                    mma_16816_8(s[j], qa[st], *reinterpret_cast<const uint32_t*>(kr + 8 * st));
            }
            // keys past `end` (and so past the causal edge) out
            float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    if (j0 + 8 * j + 2 * qd + u > end) s[j][u] = s[j][2 + u] = -INFINITY;
                    mx0 = fmaxf(mx0, s[j][u]);
                    mx1 = fmaxf(mx1, s[j][2 + u]);
                }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);   // a tile always has key j0 <= end: finite
            const float c0 = expf(m0 - n0), c1 = expf(m1 - n1);      // the first tile: exp(-inf) = 0
            float p[2][4], r0 = 0.0f, r1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    p[j][u] = expf(s[j][u] - n0);
                    p[j][2 + u] = expf(s[j][2 + u] - n1);
                    r0 += p[j][u];
                    r1 += p[j][2 + u];
                }
            r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
            r0 += __shfl_xor_sync(0xffffffffu, r0, 2);
            r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
            r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
            l0 = l0 * c0 + r0;
            l1 = l1 * c1 + r1;
            m0 = n0;
            m1 = n1;
            // O = O * c + P V: P's A fragment of keys 8 kk .. + 7 is the S tile kk's accumulators
            uint32_t pa[2][2];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                pa[kk][0] = pack_h2(p[kk][0], p[kk][1]);
                pa[kk][1] = pack_h2(p[kk][2], p[kk][3]);
            }
#pragma unroll
            for (int n = 0; n < kHead / 8; ++n) {
                o[n][0] *= c0;
                o[n][1] *= c0;
                o[n][2] *= c1;
                o[n][3] *= c1;
                const __half* vr = V + (8 * n + gr) * kVs + 2 * qd;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) mma_16816_8(o[n], pa[kk], *reinterpret_cast<const uint32_t*>(vr + 8 * kk));
            }
            __syncwarp();
        }
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    float* out0 = out + ((int64_t) t * n_head + h0 + gr) * kHead + 2 * qd;
    float* out1 = out0 + (int64_t) 8 * kHead;
#pragma unroll
    for (int n = 0; n < kHead / 8; ++n) {
        *reinterpret_cast<float2*>(out0 + 8 * n) = make_float2(o[n][0] * i0, o[n][1] * i0);
        *reinterpret_cast<float2*>(out1 + 8 * n) = make_float2(o[n][2] * i1, o[n][3] * i1);
    }
}

template <int KF, int VF>
void launch_mma(const float* q, const void* kd, const float* ks, const void* vd, const float* vs, const int* sel, int n_ih, int k,
                float* out, int T, int n_head, int n_kv, int64_t n_past, float scale, cudaStream_t s) {
    static const bool carve = [] {                      // shared memory over L1, so three blocks fit an SM
        cudaFuncSetAttribute(mma_attention_kernel<KF, VF>, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaGetLastError();
        return true;
    }();
    (void) carve;
    const unsigned blocks = (unsigned) (((int64_t) T * n_kv + kMmaWarps - 1) / kMmaWarps);
    mma_attention_kernel<KF, VF><<<blocks, kMmaWarps * 32, 0, s>>>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past,
                                                                    scale);
}

}  // namespace

bool gpu_attention_mma(const float* q, const void* kd, const float* ks, KvFmt kf, const void* vd, const float* vs, KvFmt vf,
                       const int* sel, int n_ih, int k, float* out, int T, int n_head, int n_kv, int head_dim, int64_t n_past,
                       float scale, void* stream) {
    if (head_dim != kHead || n_kv <= 0 || n_head != n_kv * kMmaHeads || T <= 0 || (sel && (n_ih <= 0 || n_head % n_ih || k <= 0)))
        return false;
    const cudaStream_t s = (cudaStream_t) stream;
    constexpr int F32 = (int) KvFmt::F32, F16 = (int) KvFmt::F16, I8 = (int) KvFmt::I8, Q4 = (int) KvFmt::Q4;
    if (kf == KvFmt::I8 && vf == KvFmt::Q4) launch_mma<I8, Q4>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::I8 && vf == KvFmt::I8) launch_mma<I8, I8>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::Q4 && vf == KvFmt::Q4) launch_mma<Q4, Q4>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::F16 && vf == KvFmt::F16) launch_mma<F16, F16>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past, scale, s);
    else if (kf == KvFmt::F32 && vf == KvFmt::F32) launch_mma<F32, F32>(q, kd, ks, vd, vs, sel, n_ih, k, out, T, n_head, n_kv, n_past, scale, s);
    else return false;
    return true;
}

// ---- 26.10.2026: a prompt's routed experts on the cards (Engine::moe_gpu, the layer-major prompt path) -------------------

namespace {

constexpr int kRtTok = 16;    // tokens a block of the router logits
constexpr int kRtK = 64;      // the inner dimension's tile
constexpr int kRtX = 128;     // experts a block (one thread each)

// lg[t][x] = W[x] . xn[t] in FP32 (the CPU path's dot_f32, other summation order), W [X][E], xn [T][E]
__global__ void router_logits_kernel(const float* __restrict__ xn, const float* __restrict__ W, float* __restrict__ lg, int T,
                                     int X, int E) {
    __shared__ float xs[kRtTok][kRtK];
    __shared__ float ws[kRtX][kRtK + 1];
    const int x = threadIdx.x, t0 = blockIdx.x * kRtTok;
    float acc[kRtTok];
    for (int i = 0; i < kRtTok; ++i) acc[i] = 0.0f;
    for (int k0 = 0; k0 < E; k0 += kRtK) {
        for (int i = threadIdx.x; i < kRtX * kRtK; i += blockDim.x) {
            const int r = i / kRtK, c = i % kRtK;
            ws[r][c] = r < X ? W[(size_t) r * E + k0 + c] : 0.0f;
        }
        for (int i = threadIdx.x; i < kRtTok * kRtK; i += blockDim.x) {
            const int r = i / kRtK, c = i % kRtK;
            xs[r][c] = t0 + r < T ? xn[(size_t) (t0 + r) * E + k0 + c] : 0.0f;
        }
        __syncthreads();
        for (int c = 0; c < kRtK; ++c) {
            const float w = ws[x][c];
            for (int i = 0; i < kRtTok; ++i) acc[i] = fmaf(w, xs[i][c], acc[i]);
        }
        __syncthreads();
    }
    if (x < X)
        for (int i = 0; i < kRtTok; ++i)
            if (t0 + i < T) lg[(size_t) (t0 + i) * X + x] = acc[i];
}

// a token's top K of sigmoid(logit) + bias (ties: the lower expert, as the CPU's partial_sort), the weights = the chosen
// sigmoids over their sum (in double) x scale; one warp a token, 4 experts a lane (X <= 128), K <= 8
__global__ void router_topk_kernel(const float* __restrict__ lg, const float* __restrict__ bias, int T, int X, int K, float scale,
                                   int* __restrict__ sel, float* __restrict__ wt) {
    const int tok = (int) ((blockIdx.x * (size_t) blockDim.x + threadIdx.x) / 32), lane = threadIdx.x % 32;
    if (tok >= T) return;
    float sg[4], key[4];
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        if (e < X) {
            sg[j] = 1.0f / (1.0f + expf(-lg[(size_t) tok * X + e]));
            key[j] = sg[j] + bias[e];
        } else {
            sg[j] = 0.0f;
            key[j] = -INFINITY;
        }
    }
    int pe[8];
    float ps[8];
    double s = 0.0;
    for (int k = 0; k < K; ++k) {
        float bk = -INFINITY;
        int be = 0x7fffffff;
        for (int j = 0; j < 4; ++j) {
            const int e = lane + 32 * j;
            if (key[j] > bk || (key[j] == bk && e < be)) {
                bk = key[j];
                be = e;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ok > bk || (ok == bk && oe < be)) {
                bk = ok;
                be = oe;
            }
        }
        float se = 0.0f;
        if (lane == (be & 31)) {
            se = sg[be >> 5];
            key[be >> 5] = -INFINITY;
        }
        se = __shfl_sync(0xffffffffu, se, be & 31);
        pe[k] = be;
        ps[k] = se;
        s += (double) se;
    }
    if (lane == 0)
        for (int k = 0; k < K; ++k) {
            sel[(size_t) tok * K + k] = pe[k];
            wt[(size_t) tok * K + k] = (float) ((double) ps[k] / s) * scale;
        }
}

// 27.10.2026: a decode step's router logits (T <= 8 tokens) - router_logits_kernel runs one block of 128 threads per
// 16 tokens, one SM reading the layer's 3 MB of f32 rows; here a warp an expert, its row in float4s over the lanes,
// every SM busy (lg [T][X] = W [X][E] . xn [T][E]; E a multiple of 128)
__global__ void router_rows_kernel(const float* __restrict__ xn, const float* __restrict__ W, float* __restrict__ lg, int T,
                                   int X, int E) {
    const int e = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (e >= X) return;
    const float4* w4 = (const float4*) (W + (size_t) e * E);
    for (int t = 0; t < T; ++t) {
        const float4* x4 = (const float4*) (xn + (size_t) t * E);
        float s = 0.0f;
        for (int i = lane; i < E / 4; i += 32) {
            const float4 a = w4[i], b = x4[i];
            s = fmaf(a.x, b.x, s);
            s = fmaf(a.y, b.y, s);
            s = fmaf(a.z, b.z, s);
            s = fmaf(a.w, b.w, s);
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) lg[(size_t) t * X + e] = s;
    }
}

// dst row r = src row rows[r] (FP16, E halves a row, E a multiple of 8)
__global__ void gather_rows_f16_kernel(const uint16_t* __restrict__ src, const int* __restrict__ rows, int E,
                                       uint16_t* __restrict__ dst) {
    const int r = blockIdx.x;
    const uint4* s = (const uint4*) (src + (size_t) rows[r] * E);
    uint4* d = (uint4*) (dst + (size_t) r * E);
    for (int i = threadIdx.x; i < E / 8; i += blockDim.x) d[i] = s[i];
}

// h[r][c] = swigluoai(gu[r][c], gu[r][F + c]) as FP16 - an expert's gate and up products side by side in a row
__global__ void swigluoai_rows_f16_kernel(const float* __restrict__ gu, int64_t n, int F, float alpha, float limit,
                                          __half* __restrict__ h) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / F, c = i % F;
    const float g = fminf(gu[r * 2 * F + c], limit);
    const float u = fmaxf(-limit, fminf(gu[r * 2 * F + F + c], limit));
    h[i] = __float2half(g / (1.0f + expf(-alpha * g)) * (u + 1.0f));
}

// x[rows[r]] += w[r] * y[r] (E floats a row, E a multiple of 4); the rows of one call are distinct tokens
__global__ void scatter_add_rows_kernel(const float* __restrict__ y, const int* __restrict__ rows, const float* __restrict__ w,
                                        int E, float* __restrict__ x) {
    const int r = blockIdx.x;
    const float a = w[r];
    const float4* s = (const float4*) (y + (size_t) r * E);
    float4* d = (float4*) (x + (size_t) rows[r] * E);
    for (int i = threadIdx.x; i < E / 4; i += blockDim.x) {
        float4 v = d[i];
        const float4 q = s[i];
        v.x = fmaf(a, q.x, v.x);
        v.y = fmaf(a, q.y, v.y);
        v.z = fmaf(a, q.z, v.z);
        v.w = fmaf(a, q.w, v.w);
        d[i] = v;
    }
}

}  // namespace

bool gpu_router(const float* xn, const float* W, const float* bias, float* lg, int T, int X, int E, int K, float scale, int* sel,
                float* wt, void* stream) {
    if (T <= 0 || X > kRtX || X < K || K > 8 || E % kRtK) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    router_logits_kernel<<<(unsigned) ((T + kRtTok - 1) / kRtTok), kRtX, 0, s>>>(xn, W, lg, T, X, E);
    router_topk_kernel<<<(unsigned) ((T * 32 + 127) / 128), 128, 0, s>>>(lg, bias, T, X, K, scale, sel, wt);
    return true;
}

bool gpu_router_rows(const float* xn, const float* W, const float* bias, float* lg, int T, int X, int E, int K, float scale,
                     int* sel, float* wt, void* stream) {
    if (T < 1 || T > 8 || X > 128 || K > 8 || E % 128) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    router_rows_kernel<<<(unsigned) ((X + 3) / 4), 128, 0, s>>>(xn, W, lg, T, X, E);
    router_topk_kernel<<<(unsigned) ((T * 32 + 127) / 128), 128, 0, s>>>(lg, bias, T, X, K, scale, sel, wt);
    return true;
}

void gpu_gather_rows_f16(const uint16_t* src, const int* rows, int M, int E, uint16_t* dst, void* stream) {
    if (M > 0) gather_rows_f16_kernel<<<(unsigned) M, 256, 0, (cudaStream_t) stream>>>(src, rows, E, dst);
}

void gpu_swigluoai_rows_f16(const float* gu, int M, int F, float alpha, float limit, uint16_t* h, void* stream) {
    const int64_t n = (int64_t) M * F;
    if (n > 0)
        swigluoai_rows_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gu, n, F, alpha, limit,
                                                                                                  (__half*) h);
}

void gpu_scatter_add_rows(const float* y, const int* rows, const float* w, int M, int E, float* x, void* stream) {
    if (M > 0) scatter_add_rows_kernel<<<(unsigned) M, 256, 0, (cudaStream_t) stream>>>(y, rows, w, E, x);
}

// ============================ DSpark, the model's own draft head (26.10.2026) ============================
namespace {

constexpr int kDsHd = 128, kDsHpg = 16, kDsChunk = 128;

// One CUDA block of 256 threads per (block query i, KV group g) and the group's 16 heads.  Phase 1: the scores of every
// key the query sees into S (a warp per key, a lane per 4 dimensions, the 16 heads' dots reduced across the warp; a
// ring slot that no longer holds its position scores -inf).  Phase 2: each head's softmax in place (a warp per head).
// Phase 3: P x V - a thread per dimension and 8 heads, the probabilities staged in shared memory 128 keys at a time.
__global__ void ds_attention_kernel(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                                    const float* __restrict__ kr, const float* __restrict__ vr, const int* __restrict__ rpos,
                                    float* __restrict__ sc, float* __restrict__ out, int64_t p, int W, int nq, int n_head,
                                    int n_kv, float scale) {
    const int i = blockIdx.x, g = blockIdx.y;
    const int64_t lo = max((int64_t) 0, p + i - (int64_t) (W - 1));
    const int n_ctx = (int) (p - lo), nk = n_ctx + nq, stride = W + nq;
    __shared__ __align__(16) float qs[kDsHpg][kDsHd];
    __shared__ float ps[kDsHpg][kDsChunk];
    __shared__ float inv[kDsHpg];
    for (int x = threadIdx.x; x < kDsHpg * kDsHd; x += blockDim.x)
        qs[x / kDsHd][x % kDsHd] = q[((int64_t) i * n_head + (int64_t) g * kDsHpg + x / kDsHd) * kDsHd + x % kDsHd];
    __syncthreads();
    float* S = sc + ((int64_t) i * n_kv + g) * kDsHpg * stride;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int j = warp; j < nk; j += nw) {
        const float* kp;
        bool ok = true;
        if (j < n_ctx) {
            const int64_t pos = lo + j;
            const int slot = (int) (pos % W);
            ok = rpos[slot] == (int) pos;
            kp = kr + ((int64_t) slot * n_kv + g) * kDsHd;
        } else {
            kp = kb + ((int64_t) (j - n_ctx) * n_kv + g) * kDsHd;
        }
        const float4 k4 = reinterpret_cast<const float4*>(kp)[lane];
#pragma unroll 4
        for (int h = 0; h < kDsHpg; ++h) {
            const float4 q4 = reinterpret_cast<const float4*>(&qs[h][0])[lane];
            float s = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
            for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) S[(int64_t) h * stride + j] = ok ? s * scale : -INFINITY;
        }
    }
    __syncthreads();
    for (int h = warp; h < kDsHpg; h += nw) {
        float* Sh = S + (int64_t) h * stride;
        float m = -INFINITY;
        for (int j = lane; j < nk; j += 32) m = fmaxf(m, Sh[j]);
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float sum = 0.0f;
        for (int j = lane; j < nk; j += 32) {
            const float e = Sh[j] == -INFINITY ? 0.0f : __expf(Sh[j] - m);
            Sh[j] = e;
            sum += e;
        }
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) inv[h] = sum > 0.0f ? 1.0f / sum : 0.0f;
    }
    __syncthreads();
    const int d = threadIdx.x & (kDsHd - 1), h0 = (threadIdx.x >> 7) * 8;   // two halves of 8 heads
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j0 = 0; j0 < nk; j0 += kDsChunk) {
        const int nc = min(kDsChunk, nk - j0);
        for (int x = threadIdx.x; x < kDsHpg * kDsChunk; x += blockDim.x) {
            const int h = x / kDsChunk, c = x % kDsChunk;
            ps[h][c] = c < nc ? S[(int64_t) h * stride + j0 + c] : 0.0f;
        }
        __syncthreads();
        for (int c = 0; c < nc; ++c) {
            const int j = j0 + c;
            const float* vp = j < n_ctx ? vr + ((int64_t) ((lo + j) % W) * n_kv + g) * kDsHd
                                        : vb + ((int64_t) (j - n_ctx) * n_kv + g) * kDsHd;
            const float v = vp[d];
#pragma unroll
            for (int hh = 0; hh < 8; ++hh) acc[hh] = fmaf(ps[h0 + hh][c], v, acc[hh]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < 8; ++hh)
        out[((int64_t) i * n_head + (int64_t) g * kDsHpg + h0 + hh) * kDsHd + d] = acc[hh] * inv[h0 + hh];
}

__global__ void ds_ring_store_kernel(const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ kr,
                                     float* __restrict__ vr, int* __restrict__ rpos, const int* __restrict__ pos, int rowf,
                                     int W) {
    const int r = blockIdx.x;
    const int slot = pos[r] % W;
    for (int x = threadIdx.x; x < rowf; x += blockDim.x) {
        kr[(int64_t) slot * rowf + x] = k[(int64_t) r * rowf + x];
        vr[(int64_t) slot * rowf + x] = v[(int64_t) r * rowf + x];
    }
    if (rpos != nullptr && threadIdx.x == 0) rpos[slot] = pos[r];
}

__device__ __forceinline__ void argmax_merge(float& best, int& bi, float ov, int oi) {
    if (ov > best || (ov == best && oi < bi)) {
        best = ov;
        bi = oi;
    }
}

__global__ void argmax_bias_kernel(const float* __restrict__ a, const float* __restrict__ b, int n, int* out) {
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {   // a thread's own indices ascend: its first maximum stays
        const float v = a[i] + (b != nullptr ? b[i] : 0.0f);
        if (v > best) {
            best = v;
            bi = i;
        }
    }
    for (int o = 16; o; o >>= 1) argmax_merge(best, bi, __shfl_xor_sync(0xffffffffu, best, o), __shfl_xor_sync(0xffffffffu, bi, o));
    __shared__ float wv[32];
    __shared__ int wi[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        wv[warp] = best;
        wi[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        best = lane < nw ? wv[lane] : -INFINITY;
        bi = lane < nw ? wi[lane] : 0x7fffffff;
        for (int o = 16; o; o >>= 1)
            argmax_merge(best, bi, __shfl_xor_sync(0xffffffffu, best, o), __shfl_xor_sync(0xffffffffu, bi, o));
        if (lane == 0) *out = bi < n ? bi : 0;   // every value NaN: token 0 (a draft only - the verify decides)
    }
}

// One Markov step: a warp per row v (its 8 Q8_0 blocks of W2 across the lanes, 8 values a lane), the row's bias added to
// the slot's logit, each block's best (value, index) into part [2 * blocks]; then one block reduces them into tok[1].
constexpr int kMkBlocks = 256, kMkThreads = 256;

__global__ void ds_markov_scan_kernel(const float* __restrict__ logits, const uint8_t* __restrict__ w2,
                                      const uint16_t* __restrict__ w1, int n, const int* __restrict__ tok,
                                      int* __restrict__ part) {
    __shared__ float e[256];
    __shared__ float wv[kMkThreads / 32];
    __shared__ int wi[kMkThreads / 32];
    const int p = tok[0];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) e[i] = __uint_as_float((uint32_t) w1[(size_t) p * 256 + i] << 16);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int blk = lane >> 2, q0 = (lane & 3) * 8;          // a lane: block blk's values q0 .. q0 + 7
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int v = blockIdx.x * nw + warp; v < n; v += gridDim.x * nw) {
        const uint8_t* b = w2 + (size_t) v * 272 + (size_t) blk * 34;   // 8 blocks of fp16 d + 32 int8
        const float d = __half2float(*reinterpret_cast<const __half*>(b));
        const int8_t* q = reinterpret_cast<const int8_t*>(b + 2) + q0;
        const float* x = e + blk * 32 + q0;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s = fmaf((float) q[j], x[j], s);
        s *= d;
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float val = logits[v] + s;
        if (val > best) {                                     // a warp's own rows ascend: its first maximum stays
            best = val;
            bi = v;
        }
    }
    if (lane == 0) {
        wv[warp] = best;
        wi[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < nw; ++w) argmax_merge(best, bi, wv[w], wi[w]);
        reinterpret_cast<float*>(part)[2 * blockIdx.x] = best;
        part[2 * blockIdx.x + 1] = bi;
    }
}

__global__ void ds_markov_finish_kernel(const int* __restrict__ part, int nb, int n, int* tok) {
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < nb; i += blockDim.x)
        argmax_merge(best, bi, reinterpret_cast<const float*>(part)[2 * i], part[2 * i + 1]);
    for (int o = 16; o; o >>= 1) argmax_merge(best, bi, __shfl_xor_sync(0xffffffffu, best, o), __shfl_xor_sync(0xffffffffu, bi, o));
    __shared__ float wv[32];
    __shared__ int wi[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        wv[warp] = best;
        wi[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        best = lane < nw ? wv[lane] : -INFINITY;
        bi = lane < nw ? wi[lane] : 0x7fffffff;
        for (int o = 16; o; o >>= 1)
            argmax_merge(best, bi, __shfl_xor_sync(0xffffffffu, best, o), __shfl_xor_sync(0xffffffffu, bi, o));
        if (lane == 0) tok[1] = bi < n ? bi : 0;
    }
}

}  // namespace

size_t ds_scores_floats(int nq, int n_kv, int W) { return (size_t) nq * n_kv * kDsHpg * (size_t) (W + nq); }

bool gpu_ds_attention(const float* q, const float* kb, const float* vb, const float* kr, const float* vr, const int* rpos,
                      float* sc, float* out, int64_t p, int W, int nq, int n_head, int n_kv, int head_dim, float scale,
                      void* stream) {
    if (head_dim != kDsHd || n_kv <= 0 || n_head != n_kv * kDsHpg || nq <= 0 || W <= 0) return false;
    ds_attention_kernel<<<dim3((unsigned) nq, (unsigned) n_kv), 256, 0, (cudaStream_t) stream>>>(q, kb, vb, kr, vr, rpos, sc,
                                                                                                 out, p, W, nq, n_head, n_kv,
                                                                                                 scale);
    return true;
}

void gpu_ds_ring_store(const float* k, const float* v, float* kr, float* vr, int* rpos, const int* pos, int nr, int rowf, int W,
                       void* stream) {
    if (nr > 0) ds_ring_store_kernel<<<(unsigned) nr, 256, 0, (cudaStream_t) stream>>>(k, v, kr, vr, rpos, pos, rowf, W);
}

void gpu_argmax_bias(const float* a, const float* b, int n, int* out, void* stream) {
    argmax_bias_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(a, b, n, out);
}

int ds_markov_part_ints() { return 2 * kMkBlocks; }

void gpu_ds_markov_step(const float* logits, const void* w2, const uint16_t* w1, int n, int* tok, int* part, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    ds_markov_scan_kernel<<<kMkBlocks, kMkThreads, 0, s>>>(logits, (const uint8_t*) w2, w1, n, tok, part);
    ds_markov_finish_kernel<<<1, 256, 0, s>>>(part, kMkBlocks, n, tok);
}

}  // namespace dacan::m3

namespace {

// the stream holds here until the host's counter reaches v (32-bit, wrap-safe): one thread polls the pinned word over
// the bus, a short sleep between reads
__global__ void flag_wait_kernel(const volatile unsigned* f, unsigned v) {
    while ((int) (*f - v) < 0) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(200);
#endif
    }
}

// x[i] = ((x[i] + a[i]) + b[i]) + c[i], b and c optional (null) - the halves of a layer's sums from the two cards (b may
// be the other card's memory, read over the bridge) and the CPU's experts (c: pinned host memory)
__global__ void add_parts_kernel(float* x, const float* a, const float* b, const float* c, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        float v = x[i] + a[i];
        if (b) v += b[i];
        if (c) v += c[i];
        x[i] = v;
    }
}

// src [n] into the host's pinned dst, every thread's writes fenced to the system, then the counter: the host that sees
// v reads the whole row
__global__ void flag_out_kernel(const float* __restrict__ src, int64_t n, float* dst, volatile unsigned* f, unsigned v) {
    if ((n & 3) == 0) {
        const float4* s4 = (const float4*) src;
        float4* d4 = (float4*) dst;
        for (int64_t i = threadIdx.x; i < n / 4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *f = v;
}

}  // namespace

namespace dacan::m3 {

void gpu_flag_wait(const volatile unsigned* flag, unsigned v, void* stream) {
    flag_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, v);
}

void gpu_flag_out(const float* src, int64_t n, float* dst, volatile unsigned* flag, unsigned v, void* stream) {
    flag_out_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(src, n, dst, flag, v);
}

void gpu_add_parts(float* x, const float* a, const float* b, const float* c, int64_t n, void* stream) {
    if (n <= 0) return;
    const int threads = 256;
    const int64_t blocks = std::min<int64_t>((n + threads - 1) / threads, 2048);
    add_parts_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(x, a, b, c, n);
}

}  // namespace dacan::m3
