// Stress test for the thread pool: every task of every region must run exactly once, for
// region sizes from tiny to larger than one slot range, including oversubscribed pools, with
// and without read-ahead hints attached.
#include "threadpool.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace q4;

namespace {

uint64_t rng_state = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return uint32_t(rng_state >> 32);
}

bool check_regions(int threads, int regions, uint32_t max_tasks, bool uneven) {
    ThreadPool tp(threads);
    // read-ahead hints over a scratch buffer, attached to a random half of the regions
    static std::vector<uint8_t> scratch(8u << 20, 1);
    int hints[4];
    for (int i = 0; i < 4; i++) {
        ThreadPool::Span sp[3];
        for (int k = 0; k < 3; k++) {
            const size_t off = rnd() % (scratch.size() / 2), len = 1 + rnd() % (scratch.size() / 2 - 1);
            sp[k] = {scratch.data() + off, len};
        }
        hints[i] = tp.add_hint(sp, 1 + int(rnd() % 3));
        if (hints[i] <= 0) {
            std::fprintf(stderr, "FAIL: add_hint returned %d\n", hints[i]);
            return false;
        }
    }
    std::vector<std::atomic<uint8_t>> hits(max_tasks);
    std::atomic<uint64_t> sink{0};
    for (int r = 0; r < regions; r++) {
        uint32_t n;
        const uint32_t pick = rnd() % 10;
        if (pick < 3) n = rnd() % 4;                      // 0..3
        else if (pick < 6) n = 1 + rnd() % 40;            // around the thread count
        else if (pick < 9) n = 1 + rnd() % 2000;
        else n = 1 + rnd() % max_tasks;
        for (uint32_t i = 0; i < n; i++) hits[i].store(0, std::memory_order_relaxed);
        if (rnd() & 1) tp.hint_next(hints[rnd() % 4]);
        tp.parallel_for(n, [&](uint32_t t, int thread) {
            if (thread < 0 || thread >= tp.size()) std::abort();
            hits[t].fetch_add(1, std::memory_order_relaxed);
            if (uneven && (t & 63) == 0) {  // make some tasks much slower than others
                uint64_t x = t;
                for (int k = 0; k < 2000; k++) x = x * 6364136223846793005ull + 1442695040888963407ull;
                sink.fetch_add(x, std::memory_order_relaxed);
            }
        });
        for (uint32_t i = 0; i < n; i++) {
            if (hits[i].load(std::memory_order_relaxed) != 1) {
                std::fprintf(stderr, "FAIL: threads %d region %d (%u tasks): task %u ran %u times\n", threads, r, n, i,
                             unsigned(hits[i].load()));
                return false;
            }
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const int scale = argc > 1 ? std::atoi(argv[1]) : 1;
    bool ok = true;
    for (int threads : {1, 2, 3, 7, 16, 18, 40}) {
        const double t0 = now_sec();
        ok = ok && check_regions(threads, 60000 * scale, 5000, false);
        ok = ok && check_regions(threads, 3000 * scale, 5000, true);
        std::printf("threads %2d: %s (%.2f s)\n", threads, ok ? "ok" : "FAILED", now_sec() - t0);
        if (!ok) return 1;
    }
    {  // more tasks than one region can describe (2 threads: 120000 per region)
        ThreadPool tp(2);
        const uint32_t n = 300001;
        std::vector<std::atomic<uint8_t>> hits(n);
        for (auto& h : hits) h.store(0);
        tp.parallel_for(n, [&](uint32_t t, int) { hits[t].fetch_add(1, std::memory_order_relaxed); });
        for (uint32_t i = 0; i < n; i++)
            if (hits[i].load() != 1) { std::fprintf(stderr, "FAIL: split region, task %u\n", i); return 1; }
        std::printf("split region: ok\n");
    }
    {  // fork/join overhead of an (almost) empty region
        ThreadPool tp(0);
        std::atomic<uint32_t> c{0};
        for (int warm = 0; warm < 2; warm++) {
            const int reps = 200000;
            const double t0 = now_sec();
            for (int i = 0; i < reps; i++) tp.parallel_for(uint32_t(tp.size()), [&](uint32_t, int) { c.fetch_add(1, std::memory_order_relaxed); });
            const double dt = now_sec() - t0;
            if (warm) std::printf("region of %d trivial tasks on %d threads: %.2f us\n", tp.size(), tp.size(), dt / reps * 1e6);
        }
    }
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
