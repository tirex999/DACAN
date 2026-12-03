// The auto layer split's stage-size rule (#1616): no GPU, no model.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "dacan/program/split_rules.hpp"

using namespace dacan::program::split_rules;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    constexpr uint64_t gib = 1ull << 30;
    const GpuIdentity rtx5080{"NVIDIA GeForce RTX 5080", 24 * gib - (64ull << 20)};
    const GpuIdentity rtx4090{"NVIDIA GeForce RTX 4090", 48 * gib - (64ull << 20)};
    CHECK(flash_next_prefill_cut(rtx5080, rtx4090) == 12);
    CHECK(flash_next_prefill_cut(rtx4090, rtx5080) == 36);
    CHECK(flash_next_prefill_cut(rtx5080, rtx5080) == 0);
    CHECK(flash_next_prefill_cut({rtx5080.name, 16 * gib}, rtx4090) == 0);
    CHECK(flash_next_prefill_cut(rtx5080, {rtx4090.name, 24 * gib}) == 0);
    CHECK(flash_next_prefill_cut(rtx5080, {"NVIDIA GeForce RTX 4090 D", 48 * gib}) == 0);
    CHECK(flash_next_prefill_cut({"NVIDIA GeForce RTX 2080 Ti", 22 * gib}, rtx4090) == 0);
    // the reporter's 4-GPU pick on a 48-layer model: layers 0-1, 2, 3-19, 20-47 -> cuts 2,3,20
    CHECK(smallest_stage({2, 3, 20}, 48) == 1);
    CHECK(has_tiny_stage({2, 3, 20}, 48));
    // the manual split that fixed it: 4,8,24 is not a cut list of 4 stages; as cuts 4,8,24 -> 4,4,16,24
    CHECK(smallest_stage({4, 8, 24}, 48) == 4);
    CHECK(!has_tiny_stage({4, 8, 24}, 48));
    // identical cards: the balanced split has no tiny stage, so the rule never fires and the pick stays
    CHECK(!has_tiny_stage({12, 24, 36}, 48));
    CHECK(!has_tiny_stage({24}, 48));
    CHECK(has_tiny_stage({47}, 48));
    CHECK(has_tiny_stage({2}, 48));
    CHECK(!has_tiny_stage({3}, 48));
    CHECK(smallest_stage({}, 48) == 48);
    // the restriction needs the layers for it
    CHECK(restriction_possible(48, 4));
    CHECK(restriction_possible(12, 4));
    CHECK(!restriction_possible(11, 4));
    CHECK(!restriction_possible(48, 1));
    const std::vector<double> rates{150, 3, 130, 2, 2, 3};
    std::vector<int> partners{1, 2, 3, 4, 5};
    select_partners(partners, rates, 0, true);
    CHECK((partners == std::vector<int>{1, 5, 3, 4, 2}));
    select_partners(partners, rates, 2, true);
    CHECK((partners == std::vector<int>{2}));
    partners = {3, 1, 2};
    select_partners(partners, {}, 2, false);
    CHECK((partners == std::vector<int>{3}));
    select_partners(partners, rates, 1, true);
    CHECK(partners.empty());
    CHECK(pipeline_rows(8192, 8192, 6, -1, 1024) == 1408);
    CHECK(pipeline_rows(2048, 8192, 6, -1, 1024) == 1024);
    CHECK(pipeline_rows(101, 8192, 6, -1, 1024) == 8192);
    CHECK(pipeline_rows(32768, 2048, 6, -1, 1024) == 2048);
    CHECK(pipeline_rows(8192, 8192, 1, 1024, 1024) == 8192);
    CHECK(pipeline_rows(8192, 8192, 6, 0, 1024) == 8192);
    CHECK(pipeline_rows(8192, 8192, 6, 2048, 1024) == 2048);
    CHECK(refill_window_ms(3'000'000'000, 1'000'000'000, 2.0, 40) == 25.0);
    CHECK(refill_window_ms(1'000'000, 2'000'000, 2.0, 40) == 0.0);
    CHECK(refill_window_ms(1'000'000, 0, 0.0, 40) == 0.0);
    const auto ranges = [](int s, int64_t begin, int64_t end) {
        const int64_t max_layers[] = {4, 2, 3};
        return end - begin <= max_layers[s];
    };
    CHECK((full_resident_cuts(9, {1.0, 3.0, 1.5}, ranges) == std::vector<int64_t>{4, 6}));
    CHECK(full_resident_cuts(10, {1.0, 3.0, 1.5}, ranges).empty());
    CHECK((full_resident_cuts(8, {1.0, 1.0}, [](int, int64_t, int64_t) { return true; }) ==
           std::vector<int64_t>{4}));
    CHECK(full_resident_cuts(2, {1.0, 1.0}, ranges).empty());
    if (failed == 0) std::printf("split_rules_test: ok\n");
    return failed ? 1 : 0;
}
