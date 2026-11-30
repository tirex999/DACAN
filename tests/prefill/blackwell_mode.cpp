#include "dacan/kernels/blackwell_mode.hpp"

#include <cstdio>

using namespace dacan::kernels;

int main() {
    struct Case { const char* text; BlackwellMode mode; unsigned phases; };
    const Case cases[] = {
        {nullptr, BlackwellMode::automatic, 1}, {"auto", BlackwellMode::automatic, 1},
        {"0", BlackwellMode::off, 0}, {"off", BlackwellMode::off, 0},
        {"1", BlackwellMode::on, 3}, {"on", BlackwellMode::on, 3},
        {"prefill", BlackwellMode::prefill, 1}, {"decode", BlackwellMode::decode, 2},
        {"", BlackwellMode::invalid, 0}, {"yes", BlackwellMode::invalid, 0},
    };
    for (const Case& c : cases) {
        const auto mode = parse_blackwell_mode(c.text);
        if (mode != c.mode || blackwell_requested_phases(mode) != c.phases) {
            std::fprintf(stderr, "unexpected NVFP4 policy for '%s'\n", c.text ? c.text : "(unset)");
            return 1;
        }
    }
    static_assert(blackwell_has_sm120(12, 0, true));
    static_assert(!blackwell_has_sm120(12, 0, false));
    static_assert(!blackwell_has_sm120(12, 1, true));
    static_assert(!blackwell_has_sm120(10, 0, true));
    static_assert(!blackwell_has_sm120(8, 9, true));
    static_assert(!blackwell_has_sm120(7, 5, true));
    return 0;
}
