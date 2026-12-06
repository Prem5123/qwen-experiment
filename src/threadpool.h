// A small spinning thread pool for fine-grained fork/join parallelism.
//
// Token generation executes ~400 short parallel regions per token (tens to hundreds of
// microseconds each), so workers busy-wait briefly between regions instead of sleeping, and
// fall back to blocking only after an idle period.
#pragma once

#include "common.h"

namespace q4 {

class ThreadPool {
public:
    // n_threads counts the calling thread too (n_threads == 1 means no worker threads).
    // n_threads <= 0 picks a default suited to the machine's performance cores.
    explicit ThreadPool(int n_threads = 0);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const;

    // Task callback: fn(ctx, task_index, thread_index) with thread_index in [0, size()).
    using Fn = void (*)(void* ctx, uint32_t task, int thread);

    // Runs fn for every task index in [0, n_tasks), distributing tasks dynamically over the
    // pool (the caller participates). Returns when all tasks have finished. Not reentrant.
    void run(uint32_t n_tasks, Fn fn, void* ctx);

    template <class F>
    void parallel_for(uint32_t n_tasks, F&& f) {
        auto thunk = [](void* ctx, uint32_t task, int thread) { (*static_cast<F*>(ctx))(task, thread); };
        run(n_tasks, thunk, const_cast<void*>(static_cast<const void*>(&f)));
    }

    // Read-ahead hints. add_hint() registers memory that some run() will read (for example the
    // weight matrix of a product), in task order, and returns an id (0 if the table is full).
    // hint_next(id) attaches the hint to the next run(): workers that run out of tasks in that
    // run() start pulling their share of the hinted memory into the cache, and stop when the
    // run() after it begins. Use it when the caller has serial work between the two. The
    // memory must stay readable for the lifetime of the pool. Up to 6 ranges per hint.
    struct Span {
        const void* p;
        size_t n;
    };
    int add_hint(const Span* spans, int n);
    void hint_next(int id);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4
