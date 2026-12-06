// Inline NEON math used inside hot loops: exp, sigmoid, SiLU and a few fused vector updates.
// Accuracy target is float32 round-off (relative error ~1e-7), i.e. indistinguishable from
// libm for the purposes of the model.
#pragma once

#include <arm_neon.h>
#include <cmath>
#include <cstddef>

namespace q4 {

// exp(x) for four floats. Input is clamped to [-87, 88] so the result stays a normal float.
// Range reduction x = n*ln2 + r with |r| <= ln2/2, then a degree-7 Taylor polynomial
// (truncation error r^8/8! < 6e-9) evaluated with fused multiply-adds.
static inline float32x4_t vexpq(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    float32x4_t nf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t r = vfmsq_f32(x, nf, vdupq_n_f32(0.693145751953125f));   // ln2, high part
    r = vfmsq_f32(r, nf, vdupq_n_f32(1.42860682030941723e-6f));          // ln2, low part
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t n = vcvtq_s32_f32(nf);
    float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, scale);
}

static inline float32x4_t vsigmoidq(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, vexpq(vnegq_f32(x))));
}

// Applies a 4-wide function to n floats in place; the tail goes through a padded temporary.
template <class F>
static inline void map4_inplace(float* x, size_t n, F&& f) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, f(vld1q_f32(x + i)));
    if (i < n) {
        float tmp[4] = {0, 0, 0, 0};
        for (size_t j = i; j < n; j++) tmp[j - i] = x[j];
        vst1q_f32(tmp, f(vld1q_f32(tmp)));
        for (size_t j = i; j < n; j++) x[j] = tmp[j - i];
    }
}

static inline void exp_inplace(float* x, size_t n) {
    map4_inplace(x, n, [](float32x4_t v) { return vexpq(v); });
}
static inline void sigmoid_inplace(float* x, size_t n) {
    map4_inplace(x, n, [](float32x4_t v) { return vsigmoidq(v); });
}
static inline void silu_inplace(float* x, size_t n) {
    map4_inplace(x, n, [](float32x4_t v) { return vmulq_f32(v, vsigmoidq(v)); });
}

static inline float sigmoid1(float x) {
    float t[4] = {x, 0, 0, 0};
    vst1q_f32(t, vsigmoidq(vld1q_f32(t)));
    return t[0];
}

// log(1 + exp(x)); identity above 20 (same threshold as the reference implementation).
static inline float softplus1(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// out[d] = inv * sum_s m[s * stride + d] for d in [0, n)   (mean over the H residual streams)
static inline void stream_mean(float* out, const float* m, size_t n, size_t stride, size_t H, float inv) {
    size_t d = 0;
    for (; d + 4 <= n; d += 4) {
        float32x4_t a = vld1q_f32(m + d);
        for (size_t s = 1; s < H; s++) a = vaddq_f32(a, vld1q_f32(m + s * stride + d));
        vst1q_f32(out + d, vmulq_n_f32(a, inv));
    }
    for (; d < n; d++) {
        float a = m[d];
        for (size_t s = 1; s < H; s++) a += m[s * stride + d];
        out[d] = a * inv;
    }
}

// row = row * decay + k * delta;  out += q * row      (one row of a Gated DeltaNet state)
static inline void gdn_row_update(float* row, float decay, float k, const float* delta, float q, float* out,
                                  size_t n) {
    const float32x4_t vd = vdupq_n_f32(decay), vk = vdupq_n_f32(k), vq = vdupq_n_f32(q);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t r = vfmaq_f32(vmulq_f32(vld1q_f32(row + i), vd), vk, vld1q_f32(delta + i));
        vst1q_f32(row + i, r);
        vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), vq, r));
    }
    for (; i < n; i++) {
        float r = row[i] * decay + k * delta[i];
        row[i] = r;
        out[i] += q * r;
    }
}

}  // namespace q4
