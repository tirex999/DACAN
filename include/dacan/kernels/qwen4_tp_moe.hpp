#pragma once

#include "dacan/kernels/iq_kernels.hpp"
#include <cstdint>

namespace dacan::kernels {
// Opt-in SM75 two-rank routed FFN; ownership of attention, KV and residual stays with the stage.
struct Qwen4TpMoe;
Qwen4TpMoe* make_qwen4_tp_moe(int device, int layer, const uint8_t* cache, const int32_t* slots,
                              const uint64_t* offsets, int64_t stride, int64_t nslots, bool output_sharded,
                              bool reduce_on_rank);
void free_qwen4_tp_moe(Qwen4TpMoe* p) noexcept;
void run_qwen4_tp_moe(Qwen4TpMoe* p, const int32_t* ids, const float* weights, const void* xq,
                      const unsigned long long* owner_ptr, const int32_t* count, const int32_t* starts,
                      const int32_t* dst, const int32_t* tokens, float* full_rows, void* stream);
bool qwen4_tp_output_sharded(const Qwen4TpMoe* p);
bool qwen4_tp_reduces_rows(const Qwen4TpMoe* p);
void qwen4_tp_gu_q8(const NativeExpertLayout& layout, const unsigned long long* groups, const int32_t* starts,
                    const int32_t* ng, const int32_t* tok, const void* input_q, float* scratch,
                    void* hidden_q, void* stream);
void qwen4_tp_down_half(const NativeExpertLayout& layout, const unsigned long long* groups,
                        const int32_t* starts, const int32_t* ng, const int32_t* dst, const void* hidden_q,
                        float* output, void* stream);
void finish_qwen4_tp_moe(Qwen4TpMoe* p, const float* shared, const float* gate, float* out, void* stream);
} // namespace dacan::kernels
