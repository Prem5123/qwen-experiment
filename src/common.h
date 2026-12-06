// q4 — a from-scratch inference engine for Qwen4-35B-A3B on Apple Silicon.
// Common small utilities shared by every translation unit.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace q4 {

// Print a formatted message to stderr and abort. Used for unrecoverable internal errors.
[[noreturn]] void fatal(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

// Monotonic wall clock in seconds.
double now_sec();

// 64-byte aligned, zero-initialised float buffer.
struct FBuf {
    float* p = nullptr;
    size_t n = 0;
    FBuf() = default;
    explicit FBuf(size_t count) { resize(count); }
    FBuf(const FBuf&) = delete;
    FBuf& operator=(const FBuf&) = delete;
    FBuf(FBuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    FBuf& operator=(FBuf&& o) noexcept {
        if (this != &o) { std::free(p); p = o.p; n = o.n; o.p = nullptr; o.n = 0; }
        return *this;
    }
    ~FBuf() { std::free(p); }
    void resize(size_t count) {
        std::free(p);
        n = count;
        size_t bytes = ((count * sizeof(float)) + 63) & ~size_t(63);
        if (bytes == 0) bytes = 64;
        p = static_cast<float*>(std::aligned_alloc(64, bytes));
        if (!p) fatal("out of memory allocating %zu floats", count);
        std::memset(p, 0, bytes);
    }
    void zero() { if (p) std::memset(p, 0, n * sizeof(float)); }
    float* data() { return p; }
    const float* data() const { return p; }
    float& operator[](size_t i) { return p[i]; }
    const float& operator[](size_t i) const { return p[i]; }
    size_t size() const { return n; }
};

}  // namespace q4
