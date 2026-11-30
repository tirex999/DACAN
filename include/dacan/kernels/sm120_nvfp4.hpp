#pragma once

#include "dacan/kernels/blackwell_mode.hpp"

#include <cstddef>
#include <cstdint>

namespace dacan::kernels {
struct NativeExpertLayout;

bool sm120_fp4_enabled(Sm120Phase phase);
bool sm120_fp4_shape(int64_t width, int64_t hidden);

// rows are grouped by expert. The two existing scratch arenas are GU (float)
// and workspace (bytes). Ordered on stream, including the final read of blob.
void sm120_fp4_prefill(const NativeExpertLayout& layout, const void* blob, const uint16_t* x,
                       int rows, float* gu, float* out, void* workspace, size_t workspace_bytes, void* stream);
void sm120_fp4_grouped(const NativeExpertLayout& layout, const unsigned long long* blobs,
                       const int32_t* starts, const int32_t* count, const int32_t* destinations,
                       const int32_t* tokens, int groups, int entries, const void* x_q8,
                       float* gu, void* workspace, float* out, void* stream);
} // namespace dacan::kernels
