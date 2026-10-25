// include/dacan/m3/minimax_m3_gpu.hpp - DACAN (25.10.2026): the minimax_m3 path's own GPU kernels
// (src/m3/minimax_m3_gpu.cu).  Device pointers, an explicit stream, no allocation and no synchronization.
#pragma once

#include <cstdint>

namespace dacan::m3 {

/// h[i] = swigluoai(g[i], u[i]) - MiniMax-M3's activation: clamp(g, max limit) * sigmoid(alpha * clamped g) *
/// (clamp(u, -limit, limit) + 1).  h may be g.
void gpu_swigluoai(const float* g, const float* u, float* h, int64_t n, float alpha, float limit, void* stream);

/// Causal GQA attention of T query tokens at positions n_past .. n_past + T - 1 over the layer's F32 cache
/// ([position][n_kv][head_dim], the T new tokens' K/V already written at n_past ..): q and out are
/// [T][n_head][head_dim], `scale` 1/sqrt(head_dim).  false (nothing launched) for a head_dim other than 128.
bool gpu_attention(const float* q, const float* kcache, const float* vcache, float* out, int T, int n_head, int n_kv,
                   int head_dim, int64_t n_past, float scale, void* stream);

}  // namespace dacan::m3
