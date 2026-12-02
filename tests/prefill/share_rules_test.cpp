// The default CPU share is not armed when every expert is resident (#1595): no GPU, no model.
#include <cstdio>
#include <string>

#include "dacan/prefill/share_rules.hpp"

using dacan::prefill::share_rules::default_share_has_work;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    using namespace dacan::prefill::share_rules;
    constexpr int width = 8;
    CHECK(staged_chunk_limit(nullptr, false) == 1024);
    CHECK(staged_chunk_limit(nullptr, true) == 3072);
    CHECK(staged_chunk_limit("8192", false) == 8192);
    CHECK(staged_chunk_limit("256", true) == 1024);
    CHECK(expert_token_limit(nullptr, width) == width);
    CHECK(expert_token_limit("8", width) == width);
    CHECK(expert_token_limit("32", width) == 32);
    CHECK(expert_token_limit("900", width) == 256);
    CHECK(expert_token_limit("32x", width) == width);
    CHECK(expert_token_limit("-1", width) == width);
    CHECK(cpu_row_budget(32768, 512, 32, width) == 16384);
    CHECK(cpu_row_budget(32768, 512, 64, width) == 16384);
    CHECK(cpu_row_budget(640, 512, 64, width) == 640);
    CHECK(cpu_row_budget(32768, 4096, width, width) == 32768);
    for (int count : {0, 1, 7, 8, 9, 23, 24, 31, 32, 63, 64, 255, 256}) {
        int next = 0, jobs = 0;
        for_each_expert_job<width>(count, [&](int first, int size) {
            CHECK(first == next && size > 0 && size <= width);
            next += size;
            ++jobs;
        });
        CHECK(next == count);
        CHECK(jobs == (count + width - 1) / width);
    }
    const long long pairs = 48 * 512;
    CHECK(default_share_has_work(pairs - 1, pairs));       // one expert streams: the share has something to take
    CHECK(default_share_has_work(1500, pairs));            // a 12 GB card: most of them stream
    CHECK(!default_share_has_work(pairs, pairs));          // every expert resident: nothing to take
    CHECK(!default_share_has_work(pairs + 100, pairs));    // a cache with spare slots
    CHECK(default_share_has_work(0, pairs));               // empty cache
    CHECK(default_share_has_work(100000, 0));              // total unknown: keep today's behaviour
    static_assert(!default_share_has_work(10, 10), "constexpr");

    // H11: memory verdicts
    using namespace dacan::prefill::share_rules;
    const uint64_t G = 1ull << 30;
    ShareMemory m;
    m.buffer_bytes = G / 3;
    CHECK(default_share_memory_verdict(m).arm);                                   // nothing known: today's behaviour
    m.avail_ram = 20 * G; m.avail_commit = 30 * G;
    CHECK(default_share_memory_verdict(m).arm);                                   // plenty of RAM and commit
    m.avail_ram = 3 * G;
    CHECK(!default_share_memory_verdict(m).arm);                                  // RAM below buffers + margin
    CHECK(default_share_memory_verdict(m).why.find("RAM is free") != std::string::npos);
    m.avail_ram = kShareRamMargin + m.buffer_bytes;
    CHECK(default_share_memory_verdict(m).arm);                                   // exactly enough
    m.avail_ram = kShareRamMargin + m.buffer_bytes - 1;
    CHECK(!default_share_memory_verdict(m).arm);                                  // one byte short
    m.avail_ram = 20 * G; m.avail_commit = 3 * G;
    {
        const ShareVerdict v = default_share_memory_verdict(m);
        CHECK(!v.arm);                                                            // Windows commit nearly used up
        CHECK(v.why.find("commit") != std::string::npos);
    }
    m.avail_commit = kUnknown;
    m.inplace_bytes = 18 * G;                                                     // file pages the RAM cannot keep
    {
        const ShareVerdict v = default_share_memory_verdict(m);
        CHECK(!v.arm);
        CHECK(v.why.find("file pages") != std::string::npos);
    }
    m.inplace_bytes = 10 * G;                                                     // they fit with the margin
    CHECK(default_share_memory_verdict(m).arm);
    m.avail_ram = kUnknown; m.inplace_bytes = 500 * G;
    CHECK(default_share_memory_verdict(m).arm);                                   // RAM unknown: never blocks
    if (failed == 0) std::printf("share_rules_test: ok\n");
    return failed ? 1 : 0;
}
