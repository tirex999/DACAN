#pragma once

#include "dacan/kernels/iq_kernels.hpp"
#include <cstdint>
#include <string>

namespace dacan::kernels {
// Opt-in SM75 two-rank routed FFN; ownership of attention, KV and residual stays with the stage.
struct Qwen4TpMoe;
Qwen4TpMoe* make_qwen4_tp_moe(int device, int layer, const uint8_t* cache, const int32_t* slots,
                              const uint64_t* offsets, int64_t stride, int64_t nslots, int mode);
void free_qwen4_tp_moe(Qwen4TpMoe* p) noexcept;
void run_qwen4_tp_moe(Qwen4TpMoe* p, const int32_t* ids, const float* weights, const void* xq,
                      const unsigned long long* owner_ptr, const int32_t* count, const int32_t* starts,
                      const int32_t* dst, const int32_t* tokens, float* full_rows, void* stream);
// отладка: адреса q8-активации обеих ранок и счётчика групп последнего окна (копировать снаружи capture)
struct Qwen4TpMoeDump {
    const void* half_q[2];
    const void* in_q;   // xq, как его видит ранк0 (для сверки входа с базой)
    const int* count;
    void* helper;     // поток соседа (его контекст — копии половины соседа оттуда)
    int peer_dev;
    int layer;
};
void qwen4_tp_dump_info(Qwen4TpMoe* p, Qwen4TpMoeDump* out);
void qwen4_tp_gu_q8(const NativeExpertLayout& layout, const unsigned long long* groups, const int32_t* starts,
                    const int32_t* ng, const int32_t* tok, const void* input_q, float* scratch,
                    void* hidden_q, void* mirror_q, int rank, void* stream);
void qwen4_tp_down_half(const NativeExpertLayout& layout, const unsigned long long* groups,
                        const int32_t* starts, const int32_t* ng, const int32_t* dst, const void* hidden_q,
                        float* output, void* stream);

// TP of the LM head: each rank computes its vocabulary half of the logits (owner: [0, v/2), peer: [v/2, v)),
// greedy picks merge back on the owner.  The weights stay each rank's own device copy; only the quantized input
// (T*N q8_1 blocks) is mirrored to the peer each window.
struct Qwen4TpHead;
Qwen4TpHead* make_qwen4_tp_head(int owner, int n_in, int64_t v, int t_cap);
void free_qwen4_tp_head(Qwen4TpHead* p) noexcept;
// owner-device call; weights_peer is the peer's own device copy, xq lives on the owner (T*N q8_1).
// out receives the merged greedy pick per token.  full_logits != nullptr: the peer half is gathered into
// full_logits (T*v floats, row stride v) beside the owner's own half [0, v/2) and no pick is made — the old
// sample_tokens path follows.  Returns false (with *err) when the call cannot run.
bool run_qwen4_tp_head(Qwen4TpHead* p, int type, size_t row_bytes, const void* weights_owner, const void* weights_peer,
                       const void* xq, int T, int32_t* out, float* full_logits, void* stream, std::string* err);
} // namespace dacan::kernels
