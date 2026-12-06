#pragma once

// The Flash/Qwen4 CUDA graphs share operators, but their tiled kernels must be
// compiled with the same geometry as the host planner and expert pack reader.
namespace dacan::qwen {
#ifdef DACAN_QWEN4_35B
inline constexpr bool small = true;
#else
inline constexpr bool small = false;
#endif
inline constexpr int hidden = small ? 2048 : 2560;
inline constexpr int layers = small ? 40 : 48;
inline constexpr int experts = small ? 256 : 512;
inline constexpr int selected = small ? 8 : 10;
inline constexpr int expert_ff = small ? 512 : 640;
inline constexpr int hc_rank = hidden / 8;
inline constexpr int q_heads = small ? 16 : 24;
inline constexpr int kv_heads = 2;
inline constexpr int value_heads = small ? 32 : 48;
inline constexpr int value_width = 128 * value_heads;
inline constexpr int conv_width = 2 * 128 * 16 + value_width;
inline constexpr int ple_head = hidden / 16;
}  // namespace dacan::qwen
