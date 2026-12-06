// Spinning fork/join thread pool with per-thread task ranges.
//
// A region of n tasks is split into one contiguous range per thread. A thread works through its
// own range front to back and, once that is empty, takes tasks from the back of the other
// threads' ranges. Callers order their tasks by memory address (rows of a weight matrix), so
// each thread reads one long sequential stream, which the hardware prefetchers follow, and
// claiming a task touches only the thread's own cache line: tasks can be small (which lets
// cores of different speed finish together) without 16 cores fighting over one counter.
//
// Words:
//   region = epoch << 32 | hint << 20 | n_tasks   published by the caller, one per region
//   slot   = epoch << 32 | end << 16 | next one per thread: the unclaimed part [next, end) of
//                                           its range, relative to the range's first task
// The caller writes only `region` (plus fn/ctx, which share its cache line); a slot is brought
// into the current epoch by whoever looks at it first (its owner or a thief) with a
// compare-and-swap from an older epoch. Every claim is a compare-and-swap on a slot word that
// carries the epoch, so a task is claimed exactly once and a thread with a stale view can never
// claim a task of another region:
//   * a slot whose range is non-empty must be initialised before the region can complete, and
//     epochs only move forward, so it can never be re-initialised for a finished region;
//   * a successful claim under epoch E therefore implies region E is still running, hence
//     fn/ctx (written before `region` was published) are those of E when read after the claim.
// Each thread adds the number of tasks it ran to `done` when it finds no more work, and the
// caller returns once done == n_tasks. Completion depends only on threads that actually ran
// tasks, never on every worker being scheduled: the range of a preempted worker is simply
// taken over by the others.
//
// Idle workers wait with WFE on the region word: the exclusive monitor armed by LDAXR is
// cleared when another core writes that cache line, which wakes the core, so a hot worker
// reacts within a cache-line transfer without busy-looping. After kSpinNs of idleness a worker
// blocks in the kernel (os_sync_wait_on_address on `wake_seq`).
//
// Read-ahead hints. Between two regions the caller usually has a few microseconds of serial
// work while every other core idles and the memory bus is unused. A region can carry the id of
// a registered hint: the memory the *next* region will read. A worker that runs out of tasks
// reads its share of that memory (one load per cache line, a bounded amount) until the region
// word changes. Hints are registered once and immutable, and the id travels in the region word,
// so using one costs the caller nothing.

#include "threadpool.h"

#include <mach/mach_time.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>

#include <atomic>
#include <thread>

namespace q4 {

namespace {

constexpr uint64_t kSpinNs = 2'000'000;  // idle time before a worker blocks in the kernel

// Cache lines are 128 bytes on Apple silicon; keep independently written words apart.
constexpr size_t kLine = 128;

// Most tasks one thread's range can hold (the slot word has 16 bits for each end of it).
constexpr uint32_t kMaxRange = 60000;

// The region word has 20 bits for the task count and 12 for the hint id.
constexpr uint32_t kTaskBits = 20, kMaxTasks = (1u << kTaskBits) - 1, kMaxHints = 1u << 12;
constexpr int kHintSpans = 6;  // address ranges per hint

// Most bytes one thread reads ahead per hint. Measured on the generation loop: 32 KB leaves
// time unused, 256 KB slows the caller's own (memory-bound) serial work.
constexpr size_t kReadAhead = 96u << 10;

uint64_t ns_to_ticks(uint64_t ns) {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    return ns * tb.denom / tb.numer;
}

// One low-power wait step: if *w still equals `seen`, sleep in WFE until an event (any write to
// w's cache line, or the OS's periodic event stream). Returns the value observed afterwards.
template <class T>
inline T wfe_wait(const std::atomic<T>& w, T seen) {
    auto* p = reinterpret_cast<const volatile T*>(&w);
    const T v = __builtin_arm_ldaex(p);
    if (v != seen) {
        __builtin_arm_clrex();
        return v;
    }
    __builtin_arm_wfe();
    return w.load(std::memory_order_acquire);
}

int sysctl_int(const char* name) {
    int v = 0;
    size_t len = sizeof(v);
    return sysctlbyname(name, &v, &len, nullptr, 0) == 0 ? v : 0;
}

}  // namespace

struct ThreadPool::Impl {
    int n = 1;
    std::vector<std::thread> workers;
    uint64_t spin_ticks = 0;

    struct alignas(kLine) Slot {
        std::atomic<uint64_t> w{0};
    };
    std::unique_ptr<Slot[]> slots;

    // Region description. fn/ctx are written before `region` is published; `stop` shares the
    // line so that setting it wakes WFE waiters.
    alignas(kLine) std::atomic<uint64_t> region{0};
    std::atomic<Fn> fn{nullptr};
    std::atomic<void*> ctx{nullptr};
    std::atomic<bool> stop{false};
    alignas(kLine) std::atomic<uint32_t> done{0};
    alignas(kLine) std::atomic<uint32_t> wake_seq{0};
    std::atomic<int> sleepers{0};
    alignas(kLine) uint32_t epoch = 0;  // caller only
    uint32_t next_hint = 0;             // caller only: hint id for the next region
    alignas(kLine) std::atomic<uint32_t> pf_sink{0};  // keeps the read-ahead loads alive

    // Registered hints; entry 0 means "none". Entries are written before their id is first
    // used in a region word and never change afterwards.
    struct Hint {
        const uint8_t* p[kHintSpans];
        size_t len[kHintSpans];
        size_t total = 0;
        int n = 0;
    };
    std::unique_ptr<Hint[]> hint_tab;
    uint32_t n_hints = 1;

    // First task of thread v's range in a region of nt tasks.
    uint32_t first_task(int v, uint32_t nt) const { return uint32_t(uint64_t(v) * nt / uint64_t(n)); }

    // Runs tasks until none are left, reports them in `done`, and returns the region word the
    // last scan was made for.
    uint64_t work(int thread) {
        uint32_t ran = 0;
        uint64_t rg = region.load(std::memory_order_acquire);
        for (;;) {
            const uint32_t E = uint32_t(rg >> 32), nt = uint32_t(rg) & kMaxTasks;
            bool moved_on = false;  // the region changed under us
            for (int k = 0; k < n && !moved_on; ++k) {
                int v = thread + k;
                if (v >= n) v -= n;
                std::atomic<uint64_t>& w = slots[v].w;
                const uint32_t begin = first_task(v, nt), len = first_task(v + 1, nt) - begin;
                uint64_t s = w.load(std::memory_order_acquire);
                for (;;) {
                    const uint32_t se = uint32_t(s >> 32);
                    if (se != E) {
                        if (int32_t(se - E) > 0) {
                            // the slot looks newer than our view: either the region moved on,
                            // or the tag is left over from 2^31 regions ago
                            const uint64_t now = region.load(std::memory_order_acquire);
                            if (now != rg) {
                                rg = now;
                                moved_on = true;
                                break;
                            }
                        }
                        const uint64_t fresh = uint64_t(E) << 32 | uint64_t(len) << 16;
                        if (!w.compare_exchange_weak(s, fresh, std::memory_order_acq_rel, std::memory_order_acquire))
                            continue;
                        s = fresh;
                    }
                    const uint32_t nx = uint32_t(s) & 0xFFFF, en = uint32_t(s >> 16) & 0xFFFF;
                    if (nx >= en) break;
                    uint32_t task;
                    if (k == 0) {  // own range: from the front
                        if (!w.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel, std::memory_order_acquire))
                            continue;
                        s += 1;
                        task = begin + nx;
                    } else {  // another thread's range: from the back
                        const uint64_t taken = s - (uint64_t(1) << 16);
                        if (!w.compare_exchange_weak(s, taken, std::memory_order_acq_rel, std::memory_order_acquire))
                            continue;
                        s = taken;
                        task = begin + en - 1;
                    }
                    fn.load(std::memory_order_acquire)(ctx.load(std::memory_order_acquire), task, thread);
                    ++ran;
                }
            }
            if (!moved_on) break;
            if (ran) {  // cannot happen (a region with uncounted tasks cannot end); stay consistent anyway
                done.fetch_add(ran, std::memory_order_release);
                ran = 0;
            }
        }
        if (ran) done.fetch_add(ran, std::memory_order_release);
        return rg;
    }

    // Reads this thread's share of hint `id` (one load per cache line) until the region word
    // moves on from `seen`.
    void read_ahead(uint32_t id, int thread, uint64_t seen) {
        const Hint& h = hint_tab[id];
        if (h.total == 0) return;
        // the same share of the bytes as this thread's share of the next region's tasks
        const size_t a = size_t(double(h.total) * thread / n);
        const size_t b = std::min(size_t(double(h.total) * (thread + 1) / n), a + kReadAhead);
        uint32_t acc = 0;
        size_t off = 0;
        for (int i = 0; i < h.n; off += h.len[i], ++i) {
            const size_t lo = std::max(a, off), hi = std::min(b, off + h.len[i]);
            if (lo >= hi) continue;
            const uint8_t* p = h.p[i] + (lo - off);
            const uint8_t* const e = h.p[i] + (hi - off);
            while (p < e) {
                const uint8_t* const lim = size_t(e - p) > 16 * kLine ? p + 16 * kLine : e;
                for (; p < lim; p += kLine) acc += *p;
                if (region.load(std::memory_order_relaxed) != seen) {
                    pf_sink.store(acc, std::memory_order_relaxed);
                    return;
                }
            }
        }
        pf_sink.store(acc, std::memory_order_relaxed);
    }

    // Blocks until the region word differs from `seen` (returns true) or the pool is stopping
    // (returns false).
    bool wait_region(uint64_t seen, int thread) {
        if (const uint32_t id = (uint32_t(seen) >> kTaskBits)) read_ahead(id, thread, seen);
        const uint64_t t0 = mach_absolute_time();
        uint64_t s = region.load(std::memory_order_acquire);
        for (;;) {
            for (int i = 0; i < 64; ++i) {
                if (s != seen) return true;
                if (stop.load(std::memory_order_relaxed)) return false;
                s = wfe_wait(region, s);
            }
            if (mach_absolute_time() - t0 > spin_ticks) break;
        }
        // Dekker-style handshake with run_region(): either the re-check below sees the new
        // region, or run_region() sees sleepers > 0 after publishing it and bumps wake_seq.
        for (;;) {
            const uint32_t w = wake_seq.load(std::memory_order_seq_cst);
            sleepers.fetch_add(1, std::memory_order_seq_cst);
            s = region.load(std::memory_order_seq_cst);
            const bool quit = stop.load(std::memory_order_seq_cst);
            if (s == seen && !quit)
                os_sync_wait_on_address(&wake_seq, w, sizeof(uint32_t), OS_SYNC_WAIT_ON_ADDRESS_NONE);
            sleepers.fetch_sub(1, std::memory_order_relaxed);
            if (quit) return false;
            s = region.load(std::memory_order_acquire);
            if (s != seen) return true;
            if (stop.load(std::memory_order_acquire)) return false;
        }
    }

    void worker_main(int thread) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        uint64_t seen = 0;  // the initial region word
        for (;;) {
            if (!wait_region(seen, thread)) return;
            seen = work(thread);
        }
    }

    void wake_sleepers() {
        if (sleepers.load(std::memory_order_seq_cst) > 0) {
            wake_seq.fetch_add(1, std::memory_order_seq_cst);
            os_sync_wake_by_address_all(&wake_seq, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
        }
    }

    void run_region(uint32_t n_tasks, Fn f, void* c, uint32_t hint) {
        fn.store(f, std::memory_order_relaxed);
        ctx.store(c, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        region.store(uint64_t(++epoch) << 32 | uint64_t(hint) << kTaskBits | n_tasks, std::memory_order_seq_cst);  // publishes fn / ctx
        wake_sleepers();
        work(0);
        for (uint32_t d = done.load(std::memory_order_acquire); d != n_tasks; d = wfe_wait(done, d)) {}
    }
};

ThreadPool::ThreadPool(int n_threads) : impl_(std::make_unique<Impl>()) {
    if (n_threads <= 0) {
        // Measured with tests/bench_kernels on M5 Pro (6 super + 12 performance cores):
        // throughput keeps scaling to 16 threads (Q8_0 ~210 GB/s, Q6_K ~115 GB/s, both still
        // partly compute-bound) but drops at 18: with every core spinning, any OS activity
        // preempts a thread holding a chunk and the whole region waits for it. Leave two cores.
        const int p0 = sysctl_int("hw.perflevel0.physicalcpu"), p1 = sysctl_int("hw.perflevel1.physicalcpu");
        n_threads = p0 + p1 > 2 ? p0 + p1 - 2 : int(std::thread::hardware_concurrency());
    }
    Impl& m = *impl_;
    m.n = std::max(1, n_threads);
    m.slots = std::make_unique<Impl::Slot[]>(m.n);
    m.hint_tab = std::make_unique<Impl::Hint[]>(kMaxHints);
    m.spin_ticks = ns_to_ticks(kSpinNs);
    // The caller participates in every region; give it the same scheduling class as the workers.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    m.workers.reserve(m.n - 1);
    for (int i = 1; i < m.n; ++i) m.workers.emplace_back([this, i] { impl_->worker_main(i); });
}

ThreadPool::~ThreadPool() {
    Impl& m = *impl_;
    m.stop.store(true, std::memory_order_seq_cst);
    m.wake_sleepers();
    for (auto& t : m.workers) t.join();
}

int ThreadPool::size() const { return impl_->n; }

int ThreadPool::add_hint(const Span* spans, int n) {
    Impl& m = *impl_;
    if (m.n_hints >= kMaxHints) return 0;
    Impl::Hint& h = m.hint_tab[m.n_hints];
    h.n = 0;
    h.total = 0;
    for (int i = 0; i < n && h.n < kHintSpans; ++i) {
        if (!spans[i].p || !spans[i].n) continue;
        h.p[h.n] = static_cast<const uint8_t*>(spans[i].p);
        h.len[h.n] = spans[i].n;
        h.total += spans[i].n;
        ++h.n;
    }
    return h.total ? int(m.n_hints++) : 0;
}

void ThreadPool::hint_next(int id) { impl_->next_hint = id > 0 && uint32_t(id) < impl_->n_hints ? uint32_t(id) : 0; }

void ThreadPool::run(uint32_t n_tasks, Fn fn, void* ctx) {
    Impl& m = *impl_;
    const uint32_t hint = m.next_hint;  // applies to this call only
    m.next_hint = 0;
    if (n_tasks == 0) return;
    if (m.n == 1 || n_tasks == 1) {
        for (uint32_t t = 0; t < n_tasks; ++t) fn(ctx, t, 0);
        return;
    }
    const uint64_t cap = std::min<uint64_t>(uint64_t(m.n) * kMaxRange, kMaxTasks);
    if (n_tasks <= cap) {
        m.run_region(n_tasks, fn, ctx, hint);
        return;
    }
    // more tasks than the slot words can describe: run them as consecutive regions
    struct Part {
        Fn fn;
        void* ctx;
        uint32_t base;
    };
    for (uint64_t base = 0; base < n_tasks; base += cap) {
        Part p{fn, ctx, uint32_t(base)};
        m.run_region(uint32_t(std::min<uint64_t>(cap, n_tasks - base)), [](void* c, uint32_t task, int thread) {
            const Part& q = *static_cast<const Part*>(c);
            q.fn(q.ctx, q.base + task, thread);
        }, &p, base + cap >= n_tasks ? hint : 0);
    }
}

}  // namespace q4
