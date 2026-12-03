#pragma once
#include "dacan/kernels/cpu/expert.hpp"

namespace dacan::kernels::cpu {
// Only the baseline dispatcher may enter the AVX-512 TU on an eligible CPU.
decltype(act_quant_q8_1) act_quant_q8_1_wide;
decltype(s2_expert_vnni_q) s2_expert_vnni_q_wide;
decltype(s2_expert_gu_rows) s2_expert_gu_rows_wide;
decltype(s2_expert_down_rows) s2_expert_down_rows_wide;
decltype(s2_expert_gu_rows_multi) s2_expert_gu_rows_multi_wide;
decltype(s2_expert_down_rows_multi) s2_expert_down_rows_multi_wide;
decltype(s2_expert_vnni_multi) s2_expert_vnni_multi_wide;

void quantize_oracle_q8_0_avx2(const float* x, int n, ActQ& a);
void canonical_gu_avx2(const uint8_t* blob, const ActQ& a, float* ff, int r0, int r1);
void canonical_down_avx2(const uint8_t* blob, const ActQ& a, float* out, int r0, int r1);
}  // namespace dacan::kernels::cpu
