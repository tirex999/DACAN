// src/m3/minimax_m3_gpu.cu - DACAN (25.10.2026): the two kernels the minimax_m3 path needs on the GPU that the engine
// does not have; everything else it runs there is the engine's own (native_q8_0_mmvq / native_quantize_q8_1,
// rms_norm_weighted, native_qsa_rms_norm_rope, add_inplace).
//
//   m3_swigluoai  h = clamp(g, max limit) * sigmoid(alpha * clamped g) * (clamp(u, -limit, limit) + 1), elementwise
//   m3_attention  causal attention of T query tokens over the layer's F32 K/V cache (positions 0 .. n_past + T - 1),
//                 GQA (n_head query heads share n_kv key/value heads), one block per (head, token), 128 threads = one
//                 per dimension of a 128-wide head; the keys are taken in tiles of 32 with an online softmax (running
//                 max and sum), so any context length runs in fixed shared memory.  Dense - for a context of up to
//                 17 x 128 tokens exactly the model's MSA, which picks every block there.
#include "dacan/m3/minimax_m3_gpu.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace {

__global__ void swigluoai_kernel(const float* g, const float* u, float* h, int64_t n, float alpha, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gc = fminf(g[i], limit);
    const float uc = fmaxf(-limit, fminf(u[i], limit));
    h[i] = gc / (1.0f + expf(-alpha * gc)) * (uc + 1.0f);
}

constexpr int kHead = 128;   // threads per block = the head dimension
constexpr int kTile = 32;    // keys per tile

__global__ void attention_kernel(const float* q, const float* kc, const float* vc, float* out, int n_head, int n_kv,
                                 int64_t n_past, float scale) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int lane = d & 31, warp = d >> 5;
    const int kvh = h / (n_head / n_kv);
    const int64_t kd = (int64_t) n_kv * kHead;                       // one position's K (or V) floats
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
            const float* kr = kc + (j0 + jj) * kd + (int64_t) kvh * kHead;
            float s = 0.0f;
            for (int e = lane; e < kHead; e += 32) s += qs[e] * kr[e];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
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
            l += p;
            acc += p * vc[(j0 + jj) * kd + (int64_t) kvh * kHead + d];
        }
        m = mt;
        __syncthreads();                                             // sc is rewritten by the next tile
    }
    out[((int64_t) t * n_head + h) * kHead + d] = acc / l;
}

}  // namespace

namespace dacan::m3 {

void gpu_swigluoai(const float* g, const float* u, float* h, int64_t n, float alpha, float limit, void* stream) {
    const int threads = 256;
    swigluoai_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, (cudaStream_t) stream>>>(g, u, h, n, alpha, limit);
}

bool gpu_attention(const float* q, const float* kcache, const float* vcache, float* out, int T, int n_head, int n_kv,
                   int head_dim, int64_t n_past, float scale, void* stream) {
    if (head_dim != kHead || n_kv <= 0 || n_head % n_kv != 0 || T <= 0) return false;
    attention_kernel<<<dim3((unsigned) n_head, (unsigned) T), kHead, 0, (cudaStream_t) stream>>>(q, kcache, vcache, out,
                                                                                                  n_head, n_kv, n_past, scale);
    return true;
}

}  // namespace dacan::m3
