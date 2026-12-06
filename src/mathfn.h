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

// Causal depthwise convolution over time for channels [c0, c1):
//   out[ch] = w[ch][K-1] * cur[ch] + sum_{j < K-1} w[ch][j] * hist[j][ch]
// (w holds K taps per channel; hist[j] is the input K-1-j steps back). Per channel: one product,
// then fused multiply-adds for j = 0 .. K-2.
static inline void conv_taps(float* out, const float* w, uint32_t K, const float* cur, const float* const* hist,
                             uint32_t c0, uint32_t c1) {
    uint32_t ch = c0;
    if (K == 4) {
        for (; ch + 4 <= c1; ch += 4) {
            const float32x4x4_t t = vld4q_f32(w + size_t(ch) * 4);  // t.val[j] = tap j of 4 channels
            float32x4_t a = vmulq_f32(t.val[3], vld1q_f32(cur + ch));
            a = vfmaq_f32(a, t.val[0], vld1q_f32(hist[0] + ch));
            a = vfmaq_f32(a, t.val[1], vld1q_f32(hist[1] + ch));
            a = vfmaq_f32(a, t.val[2], vld1q_f32(hist[2] + ch));
            vst1q_f32(out + ch, a);
        }
    } else if (K == 3) {
        for (; ch + 4 <= c1; ch += 4) {
            const float32x4x3_t t = vld3q_f32(w + size_t(ch) * 3);
            float32x4_t a = vmulq_f32(t.val[2], vld1q_f32(cur + ch));
            a = vfmaq_f32(a, t.val[0], vld1q_f32(hist[0] + ch));
            a = vfmaq_f32(a, t.val[1], vld1q_f32(hist[1] + ch));
            vst1q_f32(out + ch, a);
        }
    } else if (K == 2) {
        for (; ch + 4 <= c1; ch += 4) {
            const float32x4x2_t t = vld2q_f32(w + size_t(ch) * 2);
            float32x4_t a = vmulq_f32(t.val[1], vld1q_f32(cur + ch));
            a = vfmaq_f32(a, t.val[0], vld1q_f32(hist[0] + ch));
            vst1q_f32(out + ch, a);
        }
    }
    for (; ch < c1; ch++) {
        const float* wc = w + size_t(ch) * K;
        float a = wc[K - 1] * cur[ch];
        for (uint32_t j = 0; j + 1 < K; j++) a = std::fma(wc[j], hist[j][ch], a);
        out[ch] = a;
    }
}

// ---- Gated DeltaNet state (S: n rows of n floats; row i belongs to key element i) -----------
// For every output element the operations and their order are those of a plain row-by-row loop.

// mem = sum_i a[i] * S[i]. Row by row: this is the first touch of a state that is usually not
// in the cache, and a sequential pass is what the prefetchers follow best.
static inline void gdn_read(const float* S, size_t n, const float* a, float* mem) {
    for (size_t j = 0; j < n; j++) mem[j] = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float32x4_t va = vdupq_n_f32(a[i]);
        const float* s = S + i * n;
        size_t j = 0;
        for (; j + 4 <= n; j += 4) vst1q_f32(mem + j, vfmaq_f32(vld1q_f32(mem + j), vld1q_f32(s + j), va));
        for (; j < n; j++) mem[j] += a[i] * s[j];
    }
}

// The delta-rule write and the read with the query, in one pass:
//   S[i] = S[i] * decay + k[i] * delta;   out = sum_i q[i] * S[i]
// and, when `an` is given, what the next step will find for its key: nxt = sum_i an[i] * S[i]
// (gdn_read of the updated state). S is walked in blocks of 16 columns so that the sums stay
// in registers; it is in the cache by now.
static inline void gdn_step(float* S, size_t n, float decay, const float* k, const float* delta, const float* q,
                            float* out, const float* an, float* nxt) {
    const float32x4_t vd = vdupq_n_f32(decay);
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const float32x4_t d0 = vld1q_f32(delta + j), d1 = vld1q_f32(delta + j + 4), d2 = vld1q_f32(delta + j + 8),
                          d3 = vld1q_f32(delta + j + 12);
        float32x4_t o0 = vdupq_n_f32(0), o1 = o0, o2 = o0, o3 = o0;
        float* s = S + j;
        if (an) {
            float32x4_t m0 = o0, m1 = o0, m2 = o0, m3 = o0;
            for (size_t i = 0; i < n; i++, s += n) {
                const float32x4_t vk = vld1q_dup_f32(k + i), vq = vld1q_dup_f32(q + i), va = vld1q_dup_f32(an + i);
                const float32x4_t r0 = vfmaq_f32(vmulq_f32(vld1q_f32(s), vd), vk, d0);
                const float32x4_t r1 = vfmaq_f32(vmulq_f32(vld1q_f32(s + 4), vd), vk, d1);
                const float32x4_t r2 = vfmaq_f32(vmulq_f32(vld1q_f32(s + 8), vd), vk, d2);
                const float32x4_t r3 = vfmaq_f32(vmulq_f32(vld1q_f32(s + 12), vd), vk, d3);
                vst1q_f32(s, r0);
                vst1q_f32(s + 4, r1);
                vst1q_f32(s + 8, r2);
                vst1q_f32(s + 12, r3);
                o0 = vfmaq_f32(o0, vq, r0);
                o1 = vfmaq_f32(o1, vq, r1);
                o2 = vfmaq_f32(o2, vq, r2);
                o3 = vfmaq_f32(o3, vq, r3);
                m0 = vfmaq_f32(m0, r0, va);
                m1 = vfmaq_f32(m1, r1, va);
                m2 = vfmaq_f32(m2, r2, va);
                m3 = vfmaq_f32(m3, r3, va);
            }
            vst1q_f32(nxt + j, m0);
            vst1q_f32(nxt + j + 4, m1);
            vst1q_f32(nxt + j + 8, m2);
            vst1q_f32(nxt + j + 12, m3);
        } else {
            for (size_t i = 0; i < n; i++, s += n) {
                const float32x4_t vk = vld1q_dup_f32(k + i), vq = vld1q_dup_f32(q + i);
                const float32x4_t r0 = vfmaq_f32(vmulq_f32(vld1q_f32(s), vd), vk, d0);
                const float32x4_t r1 = vfmaq_f32(vmulq_f32(vld1q_f32(s + 4), vd), vk, d1);
                const float32x4_t r2 = vfmaq_f32(vmulq_f32(vld1q_f32(s + 8), vd), vk, d2);
                const float32x4_t r3 = vfmaq_f32(vmulq_f32(vld1q_f32(s + 12), vd), vk, d3);
                vst1q_f32(s, r0);
                vst1q_f32(s + 4, r1);
                vst1q_f32(s + 8, r2);
                vst1q_f32(s + 12, r3);
                o0 = vfmaq_f32(o0, vq, r0);
                o1 = vfmaq_f32(o1, vq, r1);
                o2 = vfmaq_f32(o2, vq, r2);
                o3 = vfmaq_f32(o3, vq, r3);
            }
        }
        vst1q_f32(out + j, o0);
        vst1q_f32(out + j + 4, o1);
        vst1q_f32(out + j + 8, o2);
        vst1q_f32(out + j + 12, o3);
    }
    for (; j + 4 <= n; j += 4) {
        const float32x4_t d0 = vld1q_f32(delta + j);
        float32x4_t o0 = vdupq_n_f32(0), m0 = o0;
        float* s = S + j;
        for (size_t i = 0; i < n; i++, s += n) {
            const float32x4_t r0 = vfmaq_f32(vmulq_f32(vld1q_f32(s), vd), vld1q_dup_f32(k + i), d0);
            vst1q_f32(s, r0);
            o0 = vfmaq_f32(o0, vld1q_dup_f32(q + i), r0);
            if (an) m0 = vfmaq_f32(m0, r0, vld1q_dup_f32(an + i));
        }
        vst1q_f32(out + j, o0);
        if (an) vst1q_f32(nxt + j, m0);
    }
    for (; j < n; j++) {
        float o = 0, m = 0;
        for (size_t i = 0; i < n; i++) {
            const float r = S[i * n + j] * decay + k[i] * delta[j];
            S[i * n + j] = r;
            o += q[i] * r;
            if (an) m += an[i] * r;
        }
        out[j] = o;
        if (an) nxt[j] = m;
    }
}

}  // namespace q4
