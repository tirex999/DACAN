#pragma once

#include <cstring>

namespace dacan::kernels {

enum class BlackwellMode { automatic, off, prefill, decode, on, invalid };
enum class Sm120Phase : unsigned { prefill = 1, decode = 2 };

inline BlackwellMode parse_blackwell_mode(const char* value) {
    if (!value || std::strcmp(value, "auto") == 0) return BlackwellMode::automatic;
    if (std::strcmp(value, "off") == 0 || std::strcmp(value, "0") == 0) return BlackwellMode::off;
    if (std::strcmp(value, "on") == 0 || std::strcmp(value, "1") == 0) return BlackwellMode::on;
    if (std::strcmp(value, "prefill") == 0) return BlackwellMode::prefill;
    if (std::strcmp(value, "decode") == 0) return BlackwellMode::decode;
    return BlackwellMode::invalid;
}

inline const char* blackwell_mode_name(BlackwellMode mode) {
    switch (mode) {
        case BlackwellMode::automatic: return "auto";
        case BlackwellMode::off: return "off";
        case BlackwellMode::prefill: return "prefill";
        case BlackwellMode::decode: return "decode";
        case BlackwellMode::on: return "on";
        default: return "invalid";
    }
}

constexpr unsigned blackwell_requested_phases(BlackwellMode mode) {
    switch (mode) {
        // SM120 prefill and decode were benchmarked independently on RTX 5080.
        case BlackwellMode::automatic:
        case BlackwellMode::prefill: return static_cast<unsigned>(Sm120Phase::prefill);
        case BlackwellMode::decode: return static_cast<unsigned>(Sm120Phase::decode);
        case BlackwellMode::on: return static_cast<unsigned>(Sm120Phase::prefill) |
                                      static_cast<unsigned>(Sm120Phase::decode);
        default: return 0;
    }
}

// The architecture-specific image in this build is sm_120a. Check the CUDA
// capability of the individual device, including its minor version.
constexpr bool blackwell_has_sm120(int major, int minor, bool native_build) {
    return native_build && major == 12 && minor == 0;
}

} // namespace dacan::kernels
