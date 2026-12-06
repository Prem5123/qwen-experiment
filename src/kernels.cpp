// Numerical kernels: quantized matrix-vector products, row decoding and vector helpers.
//
// Exactness model: every supported weight format dequantizes to float32 values that are exact
// products of small integers and f16 scales (all products fit in a 24-bit mantissa), so
// decode_row is bit-exact with the reference decoder and matvec differs from
// "decode row, then dot with x" only by float32 summation order.

#include "kernels.h"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>

namespace q4 {

namespace {

// ---- scalar format helpers ------------------------------------------------------------------

inline float f16_to_f32(const uint8_t* p) {
    __fp16 h;
    std::memcpy(&h, p, 2);
    return float(h);
}

inline uint32_t rd_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// Non-linear 4-bit codebook of IQ4_NL.
constexpr int8_t kIQ4NLValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                     1,    13,   25,  38,  53,  69,  89,  113};

// K-quant (Q4_K / Q5_K) packed 6-bit scales and mins: 12 bytes hold 8 scales and 8 mins.
//   bytes 0..3  : low 6 bits = scale[0..3],  top 2 bits = bits 4..5 of scale[4..7]
//   bytes 4..7  : low 6 bits = min[0..3],    top 2 bits = bits 4..5 of min[4..7]
//   bytes 8..11 : low nibble = bits 0..3 of scale[4..7], high nibble = bits 0..3 of min[4..7]
inline void kquant_scale_min(const uint8_t* s, int j, int& sc, int& mn) {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// ---- scalar block decoders (reference path, bit-exact) --------------------------------------
// Each decodes one block of the type into `out`. The float expression order mirrors the
// reference decoder; since all products are exact this only matters for the sign of zero and
// of NaN. FMA contraction is disabled where a product is added to a scale: FNMSUB negates its
// addend, which would flip the sign bit of a NaN (from an inf * 0 scale) relative to the
// reference.

void dec_q4_0(const uint8_t* b, float* out) {  // {f16 d; u8 qs[16]}  w = d * (q - 8)
    const float d = f16_to_f32(b);
    for (int i = 0; i < 16; ++i) {
        out[i] = d * float(int(b[2 + i] & 15) - 8);
        out[i + 16] = d * float(int(b[2 + i] >> 4) - 8);
    }
}

void dec_q4_1(const uint8_t* b, float* out) {  // {f16 d; f16 m; u8 qs[16]}  w = d * q + m
#pragma clang fp contract(off)
    const float d = f16_to_f32(b), m = f16_to_f32(b + 2);
    for (int i = 0; i < 16; ++i) {
        out[i] = d * float(b[4 + i] & 15) + m;
        out[i + 16] = d * float(b[4 + i] >> 4) + m;
    }
}

// Q5_0 / Q5_1: element j's 5th bit is bit j of the little-endian u32 qh.
void dec_q5_0(const uint8_t* b, float* out) {  // {f16 d; u8 qh[4]; u8 qs[16]}  w = d * (q - 16)
    const float d = f16_to_f32(b);
    const uint32_t qh = rd_u32(b + 2);
    const uint8_t* qs = b + 6;
    for (int i = 0; i < 16; ++i) {
        const int lo = (qs[i] & 15) | (((qh >> i) & 1) << 4);
        const int hi = (qs[i] >> 4) | (((qh >> (i + 16)) & 1) << 4);
        out[i] = d * float(lo - 16);
        out[i + 16] = d * float(hi - 16);
    }
}

void dec_q5_1(const uint8_t* b, float* out) {  // {f16 d; f16 m; u8 qh[4]; u8 qs[16]}  w = d*q + m
#pragma clang fp contract(off)
    const float d = f16_to_f32(b), m = f16_to_f32(b + 2);
    const uint32_t qh = rd_u32(b + 4);
    const uint8_t* qs = b + 8;
    for (int i = 0; i < 16; ++i) {
        const int lo = (qs[i] & 15) | (((qh >> i) & 1) << 4);
        const int hi = (qs[i] >> 4) | (((qh >> (i + 16)) & 1) << 4);
        out[i] = d * float(lo) + m;
        out[i + 16] = d * float(hi) + m;
    }
}

void dec_q8_0(const uint8_t* b, float* out) {  // {f16 d; i8 qs[32]}  w = q * d
    const float d = f16_to_f32(b);
    for (int i = 0; i < 32; ++i) out[i] = float(int8_t(b[2 + i])) * d;
}

void dec_iq4_nl(const uint8_t* b, float* out) {  // {f16 d; u8 qs[16]}  w = d * codebook[q]
    const float d = f16_to_f32(b);
    for (int i = 0; i < 16; ++i) {
        out[i] = d * float(kIQ4NLValues[b[2 + i] & 15]);
        out[i + 16] = d * float(kIQ4NLValues[b[2 + i] >> 4]);
    }
}

// Q4_K: {f16 d; f16 dmin; u8 scales[12]; u8 qs[128]}, 8 sub-blocks of 32.
// qs byte chunk c (32 bytes) holds sub-block 2c in its low nibbles and 2c+1 in its high nibbles.
// w = (d * sc) * q - dmin * m.
void dec_q4_k(const uint8_t* b, float* out) {
#pragma clang fp contract(off)
    const float d = f16_to_f32(b), dmin = f16_to_f32(b + 2);
    const uint8_t* qs = b + 16;
    for (int j = 0; j < 8; ++j) {
        int sc, mn;
        kquant_scale_min(b + 4, j, sc, mn);
        const float ds = d * float(sc), dm = dmin * float(mn);
        const uint8_t* q = qs + 32 * (j / 2);
        const int shift = 4 * (j & 1);
        for (int i = 0; i < 32; ++i) out[32 * j + i] = ds * float((q[i] >> shift) & 15) - dm;
    }
}

// Q5_K: {f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]}. Low nibbles as in Q4_K; the
// 5th bit of element i of sub-block j is bit j of qh[i].
void dec_q5_k(const uint8_t* b, float* out) {
#pragma clang fp contract(off)
    const float d = f16_to_f32(b), dmin = f16_to_f32(b + 2);
    const uint8_t* qh = b + 16;
    const uint8_t* qs = b + 48;
    for (int j = 0; j < 8; ++j) {
        int sc, mn;
        kquant_scale_min(b + 4, j, sc, mn);
        const float ds = d * float(sc), dm = dmin * float(mn);
        const uint8_t* q = qs + 32 * (j / 2);
        const int shift = 4 * (j & 1);
        for (int i = 0; i < 32; ++i) {
            const int v = ((q[i] >> shift) & 15) | (((qh[i] >> j) & 1) << 4);
            out[32 * j + i] = ds * float(v) - dm;
        }
    }
}

// Q6_K: {u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d}, 16 sub-blocks of 16, q in [0,63] - 32.
// The block is two halves of 128 elements (ql 64 bytes, qh 32 bytes each). Within a half,
// element 32*l + i (l = 0..3, i = 0..31) takes
//   low 4 bits : ql[32*(l&1) + i], low nibble for l < 2, high nibble for l >= 2
//   high 2 bits: bits 2l..2l+1 of qh[i]
// w = (d * scales[element / 16]) * q.
void dec_q6_k(const uint8_t* b, float* out) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = f16_to_f32(b + 208);
    for (int h = 0; h < 2; ++h) {
        for (int l = 0; l < 4; ++l) {
            for (int i = 0; i < 32; ++i) {
                const int e = 128 * h + 32 * l + i;
                const int lo = (ql[64 * h + 32 * (l & 1) + i] >> (4 * (l >> 1))) & 15;
                const int hi = (qh[32 * h + i] >> (2 * l)) & 3;
                out[e] = (d * float(sc[e / 16])) * float((lo | (hi << 4)) - 32);
            }
        }
    }
}

using BlockDecoder = void (*)(const uint8_t*, float*);

BlockDecoder block_decoder(GType t) {
    switch (t) {
        case GType::Q4_0: return dec_q4_0;
        case GType::Q4_1: return dec_q4_1;
        case GType::Q5_0: return dec_q5_0;
        case GType::Q5_1: return dec_q5_1;
        case GType::Q8_0: return dec_q8_0;
        case GType::Q4_K: return dec_q4_k;
        case GType::Q5_K: return dec_q5_k;
        case GType::Q6_K: return dec_q6_k;
        case GType::IQ4_NL: return dec_iq4_nl;
        default: return nullptr;
    }
}

bool supported(GType t) {
    return t == GType::F32 || t == GType::F16 || t == GType::BF16 || block_decoder(t) != nullptr;
}

void decode_bytes(GType t, const uint8_t* p, uint32_t n, float* out) {
    switch (t) {
        case GType::F32: std::memcpy(out, p, size_t(n) * 4); return;
        case GType::F16:
            for (uint32_t i = 0; i < n; ++i) out[i] = f16_to_f32(p + 2 * i);
            return;
        case GType::BF16:
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t bits = uint32_t(p[2 * i] | (p[2 * i + 1] << 8)) << 16;
                std::memcpy(out + i, &bits, 4);
            }
            return;
        default: break;
    }
    uint32_t epb, bpb;
    gtype_block(t, epb, bpb);
    const BlockDecoder dec = block_decoder(t);
    if (!dec) fatal("decode: unsupported tensor type %s", gtype_name(t));
    for (uint32_t i = 0; i < n / epb; ++i) dec(p + uint64_t(i) * bpb, out + uint64_t(i) * epb);
}

// ---- NEON building blocks -------------------------------------------------------------------

// vqtbl1q_u8(q, kSpread[k]) moves bytes 4k..4k+3 of q into the top byte of each 32-bit lane and
// zeroes the rest (index 0xFF is out of range -> 0), giving lanes int32(q) << 24. A fixed-point
// convert with 24 fraction bits then yields float(q) exactly. One TBL + one SCVTF per 4 values
// is cheaper than the SXTL/SXTL/SCVTF widening chain.
alignas(16) constexpr uint8_t kSpread[4][16] = {
    {0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 1, 0xFF, 0xFF, 0xFF, 2, 0xFF, 0xFF, 0xFF, 3},
    {0xFF, 0xFF, 0xFF, 4, 0xFF, 0xFF, 0xFF, 5, 0xFF, 0xFF, 0xFF, 6, 0xFF, 0xFF, 0xFF, 7},
    {0xFF, 0xFF, 0xFF, 8, 0xFF, 0xFF, 0xFF, 9, 0xFF, 0xFF, 0xFF, 10, 0xFF, 0xFF, 0xFF, 11},
    {0xFF, 0xFF, 0xFF, 12, 0xFF, 0xFF, 0xFF, 13, 0xFF, 0xFF, 0xFF, 14, 0xFF, 0xFF, 0xFF, 15},
};

struct Spread {
    uint8x16_t t0, t1, t2, t3;
    Spread()
        : t0(vld1q_u8(kSpread[0])), t1(vld1q_u8(kSpread[1])), t2(vld1q_u8(kSpread[2])),
          t3(vld1q_u8(kSpread[3])) {}
};

inline float32x4_t i8_lanes_to_f32(int8x16_t q, uint8x16_t idx) {
    return vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s8(q), idx)), 24);
}

// a + sum_i q[i] * x[i] over 16 int8 values, as 4-lane partial sums. One dependent chain (no
// final add): callers always have many independent groups in flight, so latency is hidden and
// the saved instruction matters more (these kernels are bound by NEON issue width).
inline float32x4_t dot16_i8_acc(float32x4_t a, int8x16_t q, const float* x, const Spread& s) {
    a = vfmaq_f32(a, i8_lanes_to_f32(q, s.t0), vld1q_f32(x));
    a = vfmaq_f32(a, i8_lanes_to_f32(q, s.t1), vld1q_f32(x + 4));
    a = vfmaq_f32(a, i8_lanes_to_f32(q, s.t2), vld1q_f32(x + 8));
    return vfmaq_f32(a, i8_lanes_to_f32(q, s.t3), vld1q_f32(x + 12));
}

inline float32x4_t dot16_i8(int8x16_t q, const float* x, const Spread& s) {
    float32x4_t a = vmulq_f32(i8_lanes_to_f32(q, s.t0), vld1q_f32(x));
    a = vfmaq_f32(a, i8_lanes_to_f32(q, s.t1), vld1q_f32(x + 4));
    a = vfmaq_f32(a, i8_lanes_to_f32(q, s.t2), vld1q_f32(x + 8));
    return vfmaq_f32(a, i8_lanes_to_f32(q, s.t3), vld1q_f32(x + 12));
}

// ---- Q8_0 -----------------------------------------------------------------------------------
// NR rows at once: x is loaded once per block for all rows and the NR accumulators form
// independent dependency chains, which matters for short rows (128-256 columns).
template <int NR>
void q8_0_rows(const Mat& W, const float* x, float* y, uint32_t r) {
    const Spread s;
    const uint32_t nb = W.cols / 32;
    const uint8_t* p[NR];
    float32x4_t acc[NR];
    for (int i = 0; i < NR; ++i) {
        p[i] = W.row(r + i);
        acc[i] = vdupq_n_f32(0.0f);
    }
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = x + 32 * b;
        for (int i = 0; i < NR; ++i) {
            const uint8_t* blk = p[i] + 34 * b;
            const int8x16_t q0 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 2));
            const int8x16_t q1 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 18));
            const float32x4_t sum = dot16_i8_acc(dot16_i8(q0, xb, s), q1, xb + 16, s);
            acc[i] = vfmaq_n_f32(acc[i], sum, f16_to_f32(blk));
        }
    }
    for (int i = 0; i < NR; ++i) y[r + i] = vaddvq_f32(acc[i]);
}

// ---- Q6_K -----------------------------------------------------------------------------------
// See dec_q6_k for the bit layout. Per half-block the eight 16-value groups are rebuilt with
// shift/mask/SLI into int8 vectors (q - 32), dotted with x, and each group's partial sum is
// scaled by d * scale[group] (lane-indexed FMA, so no per-group broadcast).
float q6_k_row(const uint8_t* row, uint32_t nsb, const float* x) {
    const Spread s;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t k32 = vdupq_n_s8(32);
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (uint32_t sb = 0; sb < nsb; ++sb, row += 210, x += 256) {
        const uint8_t* ql = row;
        const uint8_t* qh = row + 128;
        const float d = f16_to_f32(row + 208);
        // 16 int8 scales -> 4 float vectors of d * scale (exact: 11-bit x 8-bit mantissas).
        const int8x16_t sc8 = vld1q_s8(reinterpret_cast<const int8_t*>(row + 192));
        const int16x8_t sc_lo = vmovl_s8(vget_low_s8(sc8)), sc_hi = vmovl_high_s8(sc8);
        const float32x4_t sf0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(sc_lo))), d);
        const float32x4_t sf1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(sc_lo)), d);
        const float32x4_t sf2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(sc_hi))), d);
        const float32x4_t sf3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(sc_hi)), d);
        for (int h = 0; h < 2; ++h) {
            const uint8x16_t l0 = vld1q_u8(ql + 64 * h), l1 = vld1q_u8(ql + 64 * h + 16);
            const uint8x16_t l2 = vld1q_u8(ql + 64 * h + 32), l3 = vld1q_u8(ql + 64 * h + 48);
            const uint8x16_t h0 = vld1q_u8(qh + 32 * h), h1 = vld1q_u8(qh + 32 * h + 16);
            // vsliq_n_u8(a, b, 4) = (b << 4) | (a & 15)
            auto mk = [&](uint8x16_t lo, uint8x16_t hi2) {
                return vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(lo, hi2, 4)), k32);
            };
            const int8x16_t q0 = mk(l0, vandq_u8(h0, m3));
            const int8x16_t q1 = mk(l1, vandq_u8(h1, m3));
            const int8x16_t q2 = mk(l2, vandq_u8(vshrq_n_u8(h0, 2), m3));
            const int8x16_t q3 = mk(l3, vandq_u8(vshrq_n_u8(h1, 2), m3));
            const int8x16_t q4 = mk(vshrq_n_u8(l0, 4), vandq_u8(vshrq_n_u8(h0, 4), m3));
            const int8x16_t q5 = mk(vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(h1, 4), m3));
            const int8x16_t q6 = mk(vshrq_n_u8(l2, 4), vshrq_n_u8(h0, 6));
            const int8x16_t q7 = mk(vshrq_n_u8(l3, 4), vshrq_n_u8(h1, 6));
            const float* xh = x + 128 * h;
            // Group g of this half uses scale 8h + g: lanes of sf0/sf1 (h = 0) or sf2/sf3.
            const float32x4_t sa = h ? sf2 : sf0, sb2 = h ? sf3 : sf1;
            acc0 = vfmaq_laneq_f32(acc0, dot16_i8(q0, xh + 0, s), sa, 0);
            acc1 = vfmaq_laneq_f32(acc1, dot16_i8(q1, xh + 16, s), sa, 1);
            acc2 = vfmaq_laneq_f32(acc2, dot16_i8(q2, xh + 32, s), sa, 2);
            acc3 = vfmaq_laneq_f32(acc3, dot16_i8(q3, xh + 48, s), sa, 3);
            acc0 = vfmaq_laneq_f32(acc0, dot16_i8(q4, xh + 64, s), sb2, 0);
            acc1 = vfmaq_laneq_f32(acc1, dot16_i8(q5, xh + 80, s), sb2, 1);
            acc2 = vfmaq_laneq_f32(acc2, dot16_i8(q6, xh + 96, s), sb2, 2);
            acc3 = vfmaq_laneq_f32(acc3, dot16_i8(q7, xh + 112, s), sb2, 3);
        }
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
}

// ---- float rows -----------------------------------------------------------------------------

float f16_row_dot(const uint8_t* p, const float* x, uint32_t n) {
    const __fp16* h = reinterpret_cast<const __fp16*>(p);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float16x8_t v0 = vld1q_f16(h + i), v1 = vld1q_f16(h + i + 8);
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(v0)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vcvt_high_f32_f16(v0), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(v1)), vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vcvt_high_f32_f16(v1), vld1q_f32(x + i + 12));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; ++i) sum += float(h[i]) * x[i];
    return sum;
}

// bf16 -> f32 is a 16-bit left shift of the bit pattern (SHLL).
float bf16_row_dot(const uint8_t* p, const float* x, uint32_t n) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint16x8_t v0 = vld1q_u16(h + i), v1 = vld1q_u16(h + i + 8);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v0), 16)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_high_n_u16(v0, 16)), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v1), 16)), vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_high_n_u16(v1, 16)), vld1q_f32(x + i + 12));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; ++i) {
        const uint32_t bits = uint32_t(h[i]) << 16;
        float w;
        std::memcpy(&w, &bits, 4);
        sum += w * x[i];
    }
    return sum;
}

// Generic path for the less common quantizations: decode the row, then dot. The scratch row is
// per thread and only grows, so the steady state does not allocate.
void matvec_generic(const Mat& W, const float* x, float* y, uint32_t r0, uint32_t r1) {
    thread_local std::vector<float> buf;
    if (buf.size() < W.cols) buf.resize(W.cols);
    for (uint32_t r = r0; r < r1; ++r) {
        decode_bytes(W.type, W.row(r), W.cols, buf.data());
        y[r] = vdot(buf.data(), x, W.cols);
    }
}

// ---- vectorized exp ---------------------------------------------------------------------------
// exp(x) = 2^n * e^r with n = round(x / ln2), r = x - n*ln2 computed with a two-part ln2
// (Cody-Waite; n*ln2_hi is exact), |r| <= ln2/2. e^r uses the degree-7 Taylor polynomial
// (truncation error < 6e-9 relative, well under float epsilon). 2^n is applied as two exact
// power-of-two factors so results in the subnormal range round only once.
inline float32x4_t vexpq(float32x4_t x) {
    const float32x4_t xc = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-104.0f)), vdupq_n_f32(89.0f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(xc, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(xc, n, vdupq_n_f32(0.693145751953125f));  // ln2 hi (16 bits)
    r = vfmsq_f32(r, n, vdupq_n_f32(1.428606765330187045e-06f));          // ln2 - ln2_hi
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    // n in [-150, 129]: split into n1 = n >> 1 and n2 = n - n1, both within normal exponents.
    const int32x4_t ni = vcvtq_s32_f32(n);
    const int32x4_t n1 = vshrq_n_s32(ni, 1), n2 = vsubq_s32(ni, n1);
    const float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
    const float32x4_t s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
    float32x4_t res = vmulq_f32(vmulq_f32(p, s1), s2);
    // Saturate exactly like expf beyond the clamp range, and keep NaN inputs NaN.
    res = vbslq_f32(vcgtq_f32(x, vdupq_n_f32(88.72283935546875f)), vdupq_n_f32(INFINITY), res);
    res = vbslq_f32(vcltq_f32(x, vdupq_n_f32(-103.972084045410156f)), vdupq_n_f32(0.0f), res);
    return vbslq_f32(vceqq_f32(x, x), res, x);
}

// sigmoid(x) = 1 / (1 + e) for x >= 0 and e / (1 + e) for x < 0, with e = exp(-|x|) <= 1, so
// exp never overflows and tiny results for very negative x keep full relative precision.
inline float32x4_t vsigmoidq(float32x4_t x) {
    const float32x4_t e = vexpq(vnegq_f32(vabsq_f32(x)));
    const float32x4_t num = vbslq_f32(vcltq_f32(x, vdupq_n_f32(0.0f)), e, vdupq_n_f32(1.0f));
    return vdivq_f32(num, vaddq_f32(vdupq_n_f32(1.0f), e));
}

}  // namespace

// ---- matrices -----------------------------------------------------------------------------------

Mat mat_from(const Tensor& t, uint64_t slice) {
    uint32_t epb, bpb;
    if (!supported(t.type) || !gtype_block(t.type, epb, bpb))
        fatal("tensor %s: unsupported type %s", t.name.c_str(), gtype_name(t.type));
    if (t.dim[0] % epb != 0)
        fatal("tensor %s: %llu columns is not a multiple of the %s block size %u", t.name.c_str(),
              (unsigned long long)t.dim[0], gtype_name(t.type), epb);
    if (t.ndim > 3 || t.dim[3] != 1) fatal("tensor %s: cannot view a 4-D tensor as a matrix", t.name.c_str());
    if (slice >= t.dim[2]) fatal("tensor %s: slice %llu out of range", t.name.c_str(), (unsigned long long)slice);
    Mat m;
    m.type = t.type;
    m.cols = uint32_t(t.dim[0]);
    m.rows = uint32_t(t.dim[1]);
    m.row_bytes = t.dim[0] / epb * bpb;
    m.data = t.data + slice * m.nbytes();
    return m;
}

Mat mat_rows(const Mat& m, uint32_t r0, uint32_t nrows) {
    Mat s = m;
    s.data = m.row(r0);
    s.rows = nrows;
    return s;
}

void decode_row(const Mat& W, uint32_t r, float* out) { decode_bytes(W.type, W.row(r), W.cols, out); }

std::vector<float> tensor_to_f32(const Tensor& t) {
    uint32_t epb, bpb;
    if (!supported(t.type) || !gtype_block(t.type, epb, bpb))
        fatal("tensor %s: unsupported type %s", t.name.c_str(), gtype_name(t.type));
    if (t.dim[0] % epb != 0) fatal("tensor %s: row length not a multiple of the block size", t.name.c_str());
    std::vector<float> out(t.nelem());
    const uint64_t rows = t.nelem() / t.dim[0], row_bytes = t.dim[0] / epb * bpb;
    for (uint64_t r = 0; r < rows; ++r)
        decode_bytes(t.type, t.data + r * row_bytes, uint32_t(t.dim[0]), out.data() + r * t.dim[0]);
    return out;
}

void matvec(const Mat& W, const float* x, float* y, uint32_t r0, uint32_t r1) {
    switch (W.type) {
        case GType::Q8_0: {
            uint32_t r = r0;
            for (; r + 4 <= r1; r += 4) q8_0_rows<4>(W, x, y, r);
            for (; r < r1; ++r) q8_0_rows<1>(W, x, y, r);
            return;
        }
        case GType::Q6_K:
            for (uint32_t r = r0; r < r1; ++r) y[r] = q6_k_row(W.row(r), W.cols / 256, x);
            return;
        case GType::F32:
            for (uint32_t r = r0; r < r1; ++r)
                y[r] = vdot(reinterpret_cast<const float*>(W.row(r)), x, W.cols);
            return;
        case GType::F16:
            for (uint32_t r = r0; r < r1; ++r) y[r] = f16_row_dot(W.row(r), x, W.cols);
            return;
        case GType::BF16:
            for (uint32_t r = r0; r < r1; ++r) y[r] = bf16_row_dot(W.row(r), x, W.cols);
            return;
        default:
            if (!block_decoder(W.type)) fatal("matvec: unsupported tensor type %s", gtype_name(W.type));
            matvec_generic(W, x, y, r0, r1);
            return;
    }
}

// ---- batched, multi-threaded matvec ---------------------------------------------------------------

namespace {

// Rows of every job are cut into tasks of roughly kChunkBytes of weights; tasks are numbered
// consecutively across jobs and claimed dynamically by the pool's atomic counter.
struct JobPlan {
    uint32_t first_task;  // index of the job's first task
    uint32_t rows_per_task;
};

struct MultiCtx {
    const MatVecJob* jobs;
    const JobPlan* plan;
    int n_jobs;
};

void multi_task(void* c, uint32_t task, int) {
    const MultiCtx& m = *static_cast<const MultiCtx*>(c);
    // Last job whose first task is <= task.
    const JobPlan* it = std::upper_bound(m.plan, m.plan + m.n_jobs, task,
                                         [](uint32_t t, const JobPlan& p) { return t < p.first_task; }) - 1;
    const MatVecJob& j = m.jobs[it - m.plan];
    const uint32_t r0 = (task - it->first_task) * it->rows_per_task;
    const uint32_t r1 = std::min(j.W.rows, r0 + it->rows_per_task);
    matvec(j.W, j.x, j.y, r0, r1);
}

// Chunk size: small enough that every thread gets several chunks (load balance across the
// heterogeneous cores), large enough that the per-task claim cost is negligible.
constexpr uint64_t kMinChunkBytes = 32 << 10, kMaxChunkBytes = 256 << 10;
// Below this total size a parallel region costs more than it saves.
constexpr uint64_t kSerialBytes = 48 << 10;

}  // namespace

void matvec_multi(ThreadPool& tp, const MatVecJob* jobs, int n_jobs) {
    uint64_t total = 0;
    for (int i = 0; i < n_jobs; ++i) total += jobs[i].W.nbytes();
    if (total <= kSerialBytes || tp.size() == 1) {
        for (int i = 0; i < n_jobs; ++i) matvec(jobs[i].W, jobs[i].x, jobs[i].y, 0, jobs[i].W.rows);
        return;
    }
    const uint64_t chunk = std::clamp<uint64_t>(total / (uint64_t(tp.size()) * 4), kMinChunkBytes, kMaxChunkBytes);
    thread_local std::vector<JobPlan> plan;
    if (plan.size() < size_t(n_jobs)) plan.resize(n_jobs);
    uint32_t n_tasks = 0;
    for (int i = 0; i < n_jobs; ++i) {
        const Mat& W = jobs[i].W;
        uint32_t rpt = uint32_t(std::max<uint64_t>(1, chunk / std::max<uint64_t>(1, W.row_bytes)));
        if (rpt >= 4) rpt &= ~3u;  // keep the 4-row Q8_0 kernel busy
        rpt = std::min(rpt, std::max<uint32_t>(W.rows, 1));
        plan[i] = {n_tasks, rpt};
        n_tasks += (W.rows + rpt - 1) / rpt;
    }
    MultiCtx ctx{jobs, plan.data(), n_jobs};
    tp.run(n_tasks, multi_task, &ctx);
}

// ---- fixed-point activations ----------------------------------------------------------------------------
// Activation format (see QAct in kernels.h): x ~= s * v per 32-element sub-block, with
//   2 planes: v = 256 * p1 + p0,                |v| <= 32639
//   3 planes: v = 65536 * p2 + 256 * p1 + p0,   |v| <= 2^23 - 1
// With 2 planes the digits are balanced (p1 in [-127, 127], p0 in [-128, 127]); with 3 planes
// they are the bytes of the int32 v: p0, p1 unsigned in [0, 255], p2 signed in [-128, 127], so
// splitting is a byte shuffle; the kernels use UDOT / USDOT (i8mm) for the unsigned planes.
// s = sblk * m with m an integer in 1..32 and sblk the 256-element block's base scale.
// The integer kernels compute exact int32 dot products of the raw weight integers with every
// plane (SDOT) and apply the weight sub-block scales and m in the integer domain.
//  2 planes: the per-plane int32 sums are converted to float once per Q6_K super-block / four
//   Q8_0 blocks (the 16-bit activations dominate the error anyway).
//  3 planes: the planes are combined exactly in int64 (65536 a2 + 256 a1 + a0), multiplied by
//   the block scale in double (d * sblk * m has <= 40 significant bits, so the product with the
//   integer is the only rounding) and accumulated in double; the row result is rounded to float
//   once. The only error left is the 24-bit rounding of the activations.
//
// Overflow bounds (all int32, per plane):
//  Q6_K: weights enter SDOT as u = q in [0, 63]; the -32 offset is applied after the pairwise
//   adds as a precomputed per-sub-block bias (-32 * sum of its activations). |sum u * a| over a
//   16-element sub-block <= 16 * 63 * 128; with the bias the value is sum (u - 32) * a, so
//   |.| <= 16 * 32 * 128 = 65536; times |sc * m| <= 128 * 32; each output lane accumulates 4
//   sub-blocks per super-block: <= 4 * 65536 * 4096 = 2^30 (2 planes; plane 2 of 3).
//   3 planes: planes 1, 0 (unsigned bytes) are folded per lane as (u . p1) << 8 + u . p0
//   (<= 4 * 63 * 65535 per lane); the sub-block value sum (u - 32) (256 p1 + p0) is < 2^25 and
//   its products with sc * m are accumulated in int64.
//  Q8_0: per 32-element block and lane, |sum q * a| <= 8 * 128 * 255; (p1 part << 8) plus the
//   p0 part <= 6.7e7 and its 4-lane sum <= 2.7e8; the p2 part's 4-lane sum <= 5.3e5 (combined
//   with the others in int64).

namespace {

constexpr int kVMax2 = 32639;             // 2 planes: |256 p1 + p0| <= kVMax2
constexpr int kVMax3 = (1 << 23) - 1;     // 3 planes: |65536 p2 + 256 p1 + p0| <= kVMax3
constexpr int kActMMax = 32;              // sub-block multipliers 1..32
constexpr float kTinyBlock = 0x1p-90f;    // blocks with max below this quantize to zero
constexpr float kTinyVector = 0x1p-60f;   // vectors with max below this use the exact path

inline uint64_t rd_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

// Rebuild half h of a Q6_K super-block as 8 vectors of unsigned q in [0, 63] (see dec_q6_k for
// the layout; 2 vector ops each).
inline void q6_unpack_u(const uint8_t* row, int h, uint8x16_t q[8]) {
    const uint8x16_t m3f = vdupq_n_u8(0x3F), m30 = vdupq_n_u8(0x30);
    const uint8_t* ql = row + 64 * h;
    const uint8_t* qh = row + 128 + 32 * h;
    const uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16), l2 = vld1q_u8(ql + 32), l3 = vld1q_u8(ql + 48);
    const uint8x16_t h0 = vld1q_u8(qh), h1 = vld1q_u8(qh + 16);
    const uint8x16_t h0s = vshrq_n_u8(h0, 2), h1s = vshrq_n_u8(h1, 2);
    q[0] = vandq_u8(vsliq_n_u8(l0, h0, 4), m3f);   // low nibbles | qh bits 0-1
    q[1] = vandq_u8(vsliq_n_u8(l1, h1, 4), m3f);
    q[2] = vandq_u8(vsliq_n_u8(l2, h0s, 4), m3f);  // low nibbles | qh bits 2-3
    q[3] = vandq_u8(vsliq_n_u8(l3, h1s, 4), m3f);
    q[4] = vsraq_n_u8(vandq_u8(h0, m30), l0, 4);   // high nibbles + qh bits 4-5
    q[5] = vsraq_n_u8(vandq_u8(h1, m30), l1, 4);
    q[6] = vsriq_n_u8(h0s, l2, 4);                 // high nibbles | qh bits 6-7
    q[7] = vsriq_n_u8(h1s, l3, 4);
}

// Sub-block scales times the activation multipliers, as int32 (4 sub-blocks per vector).
inline void q6_scales(const uint8_t* row, const int16_t* mm, int32x4_t sc[4]) {
    const int8x16_t sc8 = vld1q_s8(reinterpret_cast<const int8_t*>(row + 192));
    const int16x8_t s0 = vmulq_s16(vmovl_s8(vget_low_s8(sc8)), vld1q_s16(mm));
    const int16x8_t s1 = vmulq_s16(vmovl_high_s8(sc8), vld1q_s16(mm + 8));
    sc[0] = vmovl_s16(vget_low_s16(s0));
    sc[1] = vmovl_high_s16(s0);
    sc[2] = vmovl_s16(vget_low_s16(s1));
    sc[3] = vmovl_high_s16(s1);
}

// One signed plane x 4 sub-blocks of 16: lane k = sum (q - 32) * a over sub-block k (q <= 63 is
// a valid int8 for SDOT).
inline int32x4_t q6_group(const uint8x16_t* q, const int8_t* a, const int32_t* bias) {
    int32x4_t d[4];
    for (int k = 0; k < 4; ++k) d[k] = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(q[k]), vld1q_s8(a + 16 * k));
    return vaddq_s32(vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3])), vld1q_s32(bias));
}

// acc + a0 . w0 + a1 . w1 with unsigned activation bytes a and signed weights w (USDOT, i8mm).
inline int32x4_t usdot2(int32x4_t acc, int8x16_t a0, int8x16_t w0, int8x16_t a1, int8x16_t w1) {
    return vusdotq_s32(vusdotq_s32(acc, vreinterpretq_u8_s8(a0), w0), vreinterpretq_u8_s8(a1), w1);
}

// Plane pointers of a QAct, low plane first.
struct Planes {
    const int8_t* p[3];
    const int32_t* bias[3];
    explicit Planes(const QAct& a)
        : p{a.p0.data(), a.p1.data(), a.p2.data()}, bias{a.bias0.data(), a.bias1.data(), a.bias2.data()} {}
};

// 3 planes, per super-block: planes 1 and 0 are folded into one int32 dot chain per sub-block,
// c = sum (q - 32) * (256 p1 + p0) (|c| <= 16 * 32 * 65535 < 2^25; bias1 holds the combined
// bias), whose product with sc * m (<= 2^12) is accumulated in int64; plane 2 as before in int32.
struct Q6Acc3 {
    int64x2_t lo, hi;
    int32x4_t a2;
    void clear() {
        lo = hi = vdupq_n_s64(0);
        a2 = vdupq_n_s32(0);
    }
    int64x2_t total() const {  // lanes to add: 65536 * a2 + c
        const int64x2_t t = vaddq_s64(vshll_n_s32(vget_low_s32(a2), 16), vshll_high_n_s32(a2, 16));
        return vaddq_s64(t, vaddq_s64(lo, hi));
    }
};

inline void q6_group3(Q6Acc3& acc, const uint8x16_t* q, const Planes& pl, size_t off, int32x4_t sc) {
    const uint8_t* a0 = reinterpret_cast<const uint8_t*>(pl.p[0]) + off;
    const uint8_t* a1 = reinterpret_cast<const uint8_t*>(pl.p[1]) + off;
    int32x4_t c[4];
    for (int k = 0; k < 4; ++k) {
        const uint32x4_t d1 = vdotq_u32(vdupq_n_u32(0), q[k], vld1q_u8(a1 + 16 * k));
        c[k] = vreinterpretq_s32_u32(vdotq_u32(vshlq_n_u32(d1, 8), q[k], vld1q_u8(a0 + 16 * k)));
    }
    const int32x4_t t = vaddq_s32(vpaddq_s32(vpaddq_s32(c[0], c[1]), vpaddq_s32(c[2], c[3])), vld1q_s32(pl.bias[1] + off / 16));
    acc.lo = vmlal_s32(acc.lo, vget_low_s32(t), vget_low_s32(sc));
    acc.hi = vmlal_high_s32(acc.hi, t, sc);
    acc.a2 = vmlaq_s32(acc.a2, q6_group(q, pl.p[2] + off, pl.bias[2] + off / 16), sc);
}

// One Q6_K row against fixed-point activations with P planes.
template <int P>
float q6_k_row_q(const uint8_t* row, uint32_t nsb, const QAct& a) {
    const Planes pl(a);
    const int16_t* mm = a.m16.data();
    const float* sblk = a.sblk.data();
    float32x4_t facc = vdupq_n_f32(0.0f);
    float64x2_t dacc = vdupq_n_f64(0.0);
    for (uint32_t sb = 0; sb < nsb; ++sb, row += 210) {
        int32x4_t sc[4];
        q6_scales(row, mm + 16 * sb, sc);
        int32x4_t acc[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
        Q6Acc3 acc3;
        acc3.clear();
        for (int h = 0; h < 2; ++h) {
            uint8x16_t q[8];
            q6_unpack_u(row, h, q);
            for (int g = 0; g < 2; ++g) {
                const int m = 2 * h + g;  // sub-blocks 4m .. 4m + 3
                if constexpr (P == 3) {
                    q6_group3(acc3, q + 4 * g, pl, 256 * sb + 64 * m, sc[m]);
                } else {
                    for (int p = 0; p < 2; ++p)
                        acc[p] = vmlaq_s32(acc[p], q6_group(q + 4 * g, pl.p[p] + 256 * sb + 64 * m, pl.bias[p] + 16 * sb + 4 * m),
                                           sc[m]);
                }
            }
        }
        if constexpr (P == 2) {
            const float ds = f16_to_f32(row + 208) * sblk[sb];
            const float32x4_t f = vfmaq_n_f32(vcvtq_f32_s32(acc[0]), vcvtq_f32_s32(acc[1]), 256.0f);
            facc = vfmaq_n_f32(facc, f, ds);
        } else {
            const double ds = double(f16_to_f32(row + 208)) * double(sblk[sb]);
            dacc = vfmaq_n_f64(dacc, vcvtq_f64_s64(acc3.total()), ds);
        }
    }
    if constexpr (P == 2) return vaddvq_f32(facc);
    else return float(vaddvq_f64(dacc));
}

// NR Q8_0 rows against fixed-point activations, 4 blocks (128 columns) per step. The per-row
// arithmetic does not depend on NR, so results are independent of the row grouping.
template <int NR, int P>
void q8_0_rows_q(const Mat& W, const QAct& a, float* y, uint32_t r) {
    const uint32_t ng = W.cols / 128;
    const uint8_t* p[NR];
    float32x4_t acc[NR];
    float64x2_t dacc[NR][2];
    for (int i = 0; i < NR; ++i) {
        p[i] = W.row(r + i);
        acc[i] = vdupq_n_f32(0.0f);
        dacc[i][0] = dacc[i][1] = vdupq_n_f64(0.0);
    }
    const int32x4_t zero = vdupq_n_s32(0);
    for (uint32_t g = 0; g < ng; ++g) {
        const int8_t* a0 = a.p0.data() + 128 * g;
        const int8_t* a1 = a.p1.data() + 128 * g;
        const int8_t* a2 = a.p2.data() + 128 * g;
        int32x4_t c[NR][4], c2[NR][4];
        for (int b = 0; b < 4; ++b) {
            const int8x16_t h0 = vld1q_s8(a1 + 32 * b), h1 = vld1q_s8(a1 + 32 * b + 16);
            const int8x16_t l0 = vld1q_s8(a0 + 32 * b), l1 = vld1q_s8(a0 + 32 * b + 16);
            int8x16_t t0, t1;
            if constexpr (P == 3) t0 = vld1q_s8(a2 + 32 * b), t1 = vld1q_s8(a2 + 32 * b + 16);
            for (int i = 0; i < NR; ++i) {
                const uint8_t* blk = p[i] + 136 * g + 34 * b;
                const int8x16_t q0 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 2));
                const int8x16_t q1 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 18));
                if constexpr (P == 2) {
                    const int32x4_t dh = vdotq_s32(vdotq_s32(zero, q0, h0), q1, h1);
                    c[i][b] = vdotq_s32(vdotq_s32(vshlq_n_s32(dh, 8), q0, l0), q1, l1);
                } else {
                    const int32x4_t dh = usdot2(zero, h0, q0, h1, q1);
                    c[i][b] = usdot2(vshlq_n_s32(dh, 8), l0, q0, l1, q1);
                    c2[i][b] = vdotq_s32(vdotq_s32(zero, q0, t0), q1, t1);
                }
            }
        }
        for (int i = 0; i < NR; ++i) {
            const int32x4_t pc = vpaddq_s32(vpaddq_s32(c[i][0], c[i][1]), vpaddq_s32(c[i][2], c[i][3]));
            const uint8_t* blk = p[i] + 136 * g;
            const uint64_t u = rd_u16(blk) | rd_u16(blk + 34) << 16 | rd_u16(blk + 68) << 32 | rd_u16(blk + 102) << 48;
            const float32x4_t d4 = vcvt_f32_f16(vreinterpret_f16_u64(vcreate_u64(u)));
            if constexpr (P == 2) {
                acc[i] = vfmaq_f32(acc[i], vcvtq_f32_s32(pc), vmulq_f32(d4, vld1q_f32(a.s32.data() + 4 * g)));
            } else {
                const int32x4_t p2 = vpaddq_s32(vpaddq_s32(c2[i][0], c2[i][1]), vpaddq_s32(c2[i][2], c2[i][3]));
                const int64x2_t tlo = vaddw_s32(vshll_n_s32(vget_low_s32(p2), 16), vget_low_s32(pc));
                const int64x2_t thi = vaddw_high_s32(vshll_high_n_s32(p2, 16), pc);
                const double* s = a.s32d.data() + 4 * g;
                dacc[i][0] = vfmaq_f64(dacc[i][0], vcvtq_f64_s64(tlo), vmulq_f64(vcvt_f64_f32(vget_low_f32(d4)), vld1q_f64(s)));
                dacc[i][1] = vfmaq_f64(dacc[i][1], vcvtq_f64_s64(thi), vmulq_f64(vcvt_high_f64_f32(d4), vld1q_f64(s + 2)));
            }
        }
    }
    for (int i = 0; i < NR; ++i) {
        if constexpr (P == 2) y[r + i] = vaddvq_f32(acc[i]);
        else y[r + i] = float(vaddvq_f64(vaddq_f64(dacc[i][0], dacc[i][1])));
    }
}

// ---- quantization of one 256-element block ----

// Max |x| per 32 elements (NaN propagates through FMAX), copying the block to xf on the way.
inline void block_amax_copy(const float* x, float* xf, float am[8]) {
    for (int k = 0; k < 8; ++k) {
        float32x4_t v[8];
        for (int j = 0; j < 8; ++j) {
            v[j] = vld1q_f32(x + 32 * k + 4 * j);
            vst1q_f32(xf + 32 * k + 4 * j, v[j]);
        }
        const float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v[0]), vabsq_f32(v[1])), vmaxq_f32(vabsq_f32(v[2]), vabsq_f32(v[3])));
        const float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v[4]), vabsq_f32(v[5])), vmaxq_f32(vabsq_f32(v[6]), vabsq_f32(v[7])));
        am[k] = vmaxvq_f32(vmaxq_f32(m0, m1));
    }
}

inline int8x16_t narrow_s32_s8(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) {
    const int16x8_t ab = vuzp1q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
    const int16x8_t cd = vuzp1q_s16(vreinterpretq_s16_s32(c), vreinterpretq_s16_s32(d));
    return vuzp1q_s8(vreinterpretq_s8_s16(ab), vreinterpretq_s8_s16(cd));
}

inline int32x4_t sum4_s8(int8x16_t b) { return vdotq_s32(vdupq_n_s32(0), b, vdupq_n_s8(1)); }
inline int32x4_t sum4_u8(uint8x16_t b) {
    return vreinterpretq_s32_u32(vdotq_u32(vdupq_n_u32(0), b, vdupq_n_u8(1)));
}

// Store 16 values v (|v| <= kVMax{P}) as planes; part[p] gets 4 partial sums of plane p.
template <int P>
inline void store_planes16(QAct& q, size_t off, const int32x4_t v[4], int32x4_t part[3]) {
    if constexpr (P == 3) {
        // Bytes 0, 1 (unsigned) and 2 (signed) of the int32 values.
        const uint8x16_t a = vreinterpretq_u8_s32(v[0]), b = vreinterpretq_u8_s32(v[1]);
        const uint8x16_t c = vreinterpretq_u8_s32(v[2]), d = vreinterpretq_u8_s32(v[3]);
        const uint8x16_t e0 = vuzp1q_u8(a, b), e1 = vuzp1q_u8(c, d);  // bytes 0, 2 of each value
        const uint8x16_t o0 = vuzp2q_u8(a, b), o1 = vuzp2q_u8(c, d);  // bytes 1, 3
        const uint8x16_t b0 = vuzp1q_u8(e0, e1), b2 = vuzp2q_u8(e0, e1), b1 = vuzp1q_u8(o0, o1);
        vst1q_u8(reinterpret_cast<uint8_t*>(q.p0.data()) + off, b0);
        vst1q_u8(reinterpret_cast<uint8_t*>(q.p1.data()) + off, b1);
        vst1q_u8(reinterpret_cast<uint8_t*>(q.p2.data()) + off, b2);
        part[0] = sum4_u8(b0);
        part[1] = sum4_u8(b1);
        part[2] = sum4_s8(vreinterpretq_s8_u8(b2));
    } else {
        // Balanced digits: p1 = floor((v + 128) / 256), p0 = v - 256 p1 in [-128, 127].
        int32x4_t s1[4], s0[4];
        for (int j = 0; j < 4; ++j) {
            s1[j] = vshrq_n_s32(vaddq_s32(v[j], vdupq_n_s32(128)), 8);
            s0[j] = vsubq_s32(v[j], vshlq_n_s32(s1[j], 8));
        }
        const int8x16_t b0 = narrow_s32_s8(s0[0], s0[1], s0[2], s0[3]);
        const int8x16_t b1 = narrow_s32_s8(s1[0], s1[1], s1[2], s1[3]);
        vst1q_s8(q.p0.data() + off, b0);
        vst1q_s8(q.p1.data() + off, b1);
        part[0] = sum4_s8(b0);
        part[1] = sum4_s8(b1);
    }
}

// Biases (-32 * sum of each 16-element sub-block, the Q6_K weight offset) of 64 elements from
// the partial sums of their four 16-element pieces.
template <int P>
inline void store_bias64(QAct& q, size_t off, const int32x4_t part[4][3]) {
    int32_t* bias[3] = {q.bias0.data(), q.bias1.data(), q.bias2.data()};
    int32x4_t t[3];
    for (int p = 0; p < P; ++p)
        t[p] = vpaddq_s32(vpaddq_s32(part[0][p], part[1][p]), vpaddq_s32(part[2][p], part[3][p]));
    // 3 planes: bias1 holds the bias of the folded planes 1 and 0 (256 p1 + p0).
    if constexpr (P == 3) t[1] = vaddq_s32(vshlq_n_s32(t[1], 8), t[0]);
    for (int p = 0; p < P; ++p) vst1q_s32(bias[p] + off / 16, vmulq_n_s32(t[p], -32));
}

void zero_block(QAct& q, size_t b) {
    std::memset(q.p0.data() + 256 * b, 0, 256);
    std::memset(q.p1.data() + 256 * b, 0, 256);
    std::memset(q.bias0.data() + 16 * b, 0, 16 * 4);
    std::memset(q.bias1.data() + 16 * b, 0, 16 * 4);
    if (q.planes == 3) {
        std::memset(q.p2.data() + 256 * b, 0, 256);
        std::memset(q.bias2.data() + 16 * b, 0, 16 * 4);
        for (int k = 0; k < 8; ++k) q.s32d[8 * b + k] = 0.0;
    }
    for (int k = 0; k < 8; ++k) q.s32[8 * b + k] = 0.0f;
    for (int j = 0; j < 16; ++j) q.m16[16 * b + j] = 1;
    q.sblk[b] = 0.0f;
}

// m16 entries (pairs equal) from 8 multipliers.
inline void store_m16(int16_t* dst, int32x4_t m0, int32x4_t m1) {
    const int16x8_t m = vcombine_s16(vmovn_s32(m0), vmovn_s32(m1));
    vst1q_s16(dst, vzip1q_s16(m, m));
    vst1q_s16(dst + 8, vzip2q_s16(m, m));
}

// 2 planes: base scale amax / (32639 * 32), per 32 elements the smallest integer multiplier
// whose range covers the sub-block (rounding overshoot is clamped); float math.
void quant_block2(const float* x, QAct& q, size_t b, const float am[8], float bm) {
    const float sb = bm / float(kVMax2 * kActMMax);
    const float ib = 1.0f / sb;
    q.sblk[b] = sb;
    float inv[8];
    {
        int32x4_t m[2];
        for (int h = 0; h < 2; ++h) {
            const float32x4_t t = vmulq_n_f32(vmulq_n_f32(vld1q_f32(am + 4 * h), ib), 1.0f / float(kVMax2));
            m[h] = vminq_s32(vmaxq_s32(vcvtpq_s32_f32(t), vdupq_n_s32(1)), vdupq_n_s32(kActMMax));
            const float32x4_t sv = vmulq_n_f32(vcvtq_f32_s32(m[h]), sb);
            vst1q_f32(q.s32.data() + 8 * b + 4 * h, sv);
            vst1q_f32(inv + 4 * h, vdivq_f32(vdupq_n_f32(1.0f), sv));
        }
        store_m16(q.m16.data() + 16 * b, m[0], m[1]);
    }
    const int32x4_t vmax = vdupq_n_s32(kVMax2), vmin = vdupq_n_s32(-kVMax2);
    for (int c = 0; c < 4; ++c) {  // 64 elements: sub-blocks 2c, 2c + 1
        int32x4_t part[4][3];
        for (int g = 0; g < 4; ++g) {
            const float* xp = x + 64 * c + 16 * g;
            const float iv = inv[2 * c + g / 2];
            int32x4_t v[4];
            for (int j = 0; j < 4; ++j)
                v[j] = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xp + 4 * j), iv)), vmin), vmax);
            store_planes16<2>(q, 256 * b + 64 * c + 16 * g, v, part[g]);
        }
        store_bias64<2>(q, 256 * b + 64 * c, part);
    }
}

// 3 planes: base scale amax / ((2^23 - 1) * 32) with integer multipliers per 32 elements as
// for 2 planes; x / s is rounded in double (exact product), so the error is <= s / 2.
void quant_block3(const float* x, QAct& q, size_t b, const float am[8], float bm) {
    const float sb = bm / float(double(kVMax3) * kActMMax);  // >= 2^-118 for bm >= 2^-90: normal
    q.sblk[b] = sb;
    const double ib = 1.0 / double(sb);
    double inv[8];
    {
        int32x4_t m[2];
        for (int h = 0; h < 2; ++h) {
            const float32x4_t a = vld1q_f32(am + 4 * h);
            float64x2_t md[2];
            for (int e = 0; e < 2; ++e) {
                const float64x2_t ad = e ? vcvt_high_f64_f32(a) : vcvt_f64_f32(vget_low_f32(a));
                const float64x2_t t = vmulq_n_f64(vmulq_n_f64(ad, ib), 1.0 / double(kVMax3));
                md[e] = vrndpq_f64(vminq_f64(vmaxq_f64(t, vdupq_n_f64(1.0)), vdupq_n_f64(kActMMax)));
                const float64x2_t sv = vmulq_n_f64(md[e], double(sb));  // exact
                vst1q_f64(q.s32d.data() + 8 * b + 4 * h + 2 * e, sv);
                vst1q_f64(inv + 4 * h + 2 * e, vdivq_f64(vdupq_n_f64(1.0), sv));
                vst1_f32(q.s32.data() + 8 * b + 4 * h + 2 * e, vcvt_f32_f64(sv));
            }
            m[h] = vcombine_s32(vmovn_s64(vcvtq_s64_f64(md[0])), vmovn_s64(vcvtq_s64_f64(md[1])));
        }
        store_m16(q.m16.data() + 16 * b, m[0], m[1]);
    }
    const int32x4_t vmax = vdupq_n_s32(kVMax3), vmin = vdupq_n_s32(-kVMax3);
    for (int c = 0; c < 4; ++c) {
        int32x4_t part[4][3];
        for (int g = 0; g < 4; ++g) {
            const float* xp = x + 64 * c + 16 * g;
            const double iv = inv[2 * c + g / 2];
            int32x4_t v[4];
            for (int j = 0; j < 4; ++j) {
                const float32x4_t xv = vld1q_f32(xp + 4 * j);
                const int64x2_t lo = vcvtnq_s64_f64(vmulq_n_f64(vcvt_f64_f32(vget_low_f32(xv)), iv));
                const int64x2_t hi = vcvtnq_s64_f64(vmulq_n_f64(vcvt_high_f64_f32(xv), iv));
                const int32x4_t t = vuzp1q_s32(vreinterpretq_s32_s64(lo), vreinterpretq_s32_s64(hi));
                v[j] = vminq_s32(vmaxq_s32(t, vmin), vmax);
            }
            store_planes16<3>(q, 256 * b + 64 * c + 16 * g, v, part[g]);
        }
        store_bias64<3>(q, 256 * b + 64 * c, part);
    }
}

}  // namespace

void quantize_act_begin(QAct& q, size_t n, int planes) {
    if (n % 256) fatal("quantize_act: n = %zu is not a multiple of 256", n);
    if (planes != 2 && planes != 3) fatal("quantize_act: planes = %d (must be 2 or 3)", planes);
    q.n = n;
    q.planes = planes;
    q.exact = false;
    q.xf.resize(n);
    q.p0.resize(n);
    q.p1.resize(n);
    q.bias0.resize(n / 16);
    q.bias1.resize(n / 16);
    if (planes == 3) {
        q.p2.resize(n);
        q.bias2.resize(n / 16);
        q.s32d.resize(n / 32);
    }
    q.sblk.resize(n / 256);
    q.bmax.resize(n / 256);
    q.s32.resize(n / 32);
    q.m16.resize(n / 16);
}

void quantize_act_range(const float* x, QAct& q, size_t i0, size_t i1) {
    if (i0 % 256 || i1 % 256 || i1 > q.n || i0 > i1) fatal("quantize_act_range: bad range [%zu, %zu)", i0, i1);
    for (size_t b = i0 / 256; b < i1 / 256; ++b) {
        const float* xb = x + 256 * b;
        float am[8];
        block_amax_copy(xb, q.xf.data() + 256 * b, am);
        float bm = 0.0f;
        bool finite = true;
        for (int k = 0; k < 8; ++k) {
            finite &= am[k] <= 3.4028234663852886e38f;  // false for NaN and inf
            bm = std::max(bm, am[k]);
        }
        q.bmax[b] = finite ? bm : INFINITY;
        if (!finite || bm < kTinyBlock) zero_block(q, b);  // non-finite: the vector takes the exact path
        else if (q.planes == 2) quant_block2(xb, q, b, am, bm);
        else quant_block3(xb, q, b, am, bm);
    }
}

void quantize_act_end(QAct& q) {
    float gmax = 0.0f;
    bool finite = true;
    for (size_t b = 0; b < q.n / 256; ++b) {
        finite &= q.bmax[b] <= 3.4028234663852886e38f;
        gmax = std::max(gmax, q.bmax[b]);
    }
    q.exact = !finite || (gmax > 0.0f && gmax < kTinyVector);
}

void quantize_act(const float* x, size_t n, QAct& q, int planes) {
    quantize_act_begin(q, n, planes);
    quantize_act_range(x, q, 0, n);
    quantize_act_end(q);
}

bool matvec_q_supported(GType t) { return t == GType::Q6_K || t == GType::Q8_0; }

void matvec_q(const Mat& W, const QAct& x, float* y, uint32_t r0, uint32_t r1) {
    if (x.n != W.cols) fatal("matvec_q: activation length %zu != %u columns", x.n, W.cols);
    if (x.exact || !matvec_q_supported(W.type)) {
        matvec(W, x.xf.data(), y, r0, r1);
        return;
    }
    const bool p3 = x.planes == 3;
    if (W.type == GType::Q6_K) {
        const uint32_t nsb = W.cols / 256;
        if (p3) for (uint32_t r = r0; r < r1; ++r) y[r] = q6_k_row_q<3>(W.row(r), nsb, x);
        else for (uint32_t r = r0; r < r1; ++r) y[r] = q6_k_row_q<2>(W.row(r), nsb, x);
    } else {
        uint32_t r = r0;
        if (p3) {
            for (; r + 4 <= r1; r += 4) q8_0_rows_q<4, 3>(W, x, y, r);
            for (; r < r1; ++r) q8_0_rows_q<1, 3>(W, x, y, r);
        } else {
            for (; r + 4 <= r1; r += 4) q8_0_rows_q<4, 2>(W, x, y, r);
            for (; r < r1; ++r) q8_0_rows_q<1, 2>(W, x, y, r);
        }
    }
}

namespace {

// Generic "split the rows of every job into work-balanced tasks" driver (same policy as
// matvec_multi). Job must have a member W; mult(job) is the work per weight byte (number of
// vectors for batched jobs); run(job, r0, r1) computes a row range. min_rows: lower bound on
// rows per task (batched kernels amortize per-task activation traffic over more rows).
template <class Job, class Mult, class Run>
void run_row_jobs(ThreadPool& tp, const Job* jobs, int n_jobs, Mult mult, uint64_t max_chunk, uint32_t min_rows,
                  Run run) {
    uint64_t total = 0;
    for (int i = 0; i < n_jobs; ++i) total += jobs[i].W.nbytes() * std::max<uint64_t>(1, mult(jobs[i]));
    if (total <= kSerialBytes || tp.size() == 1) {
        for (int i = 0; i < n_jobs; ++i) run(jobs[i], 0, jobs[i].W.rows);
        return;
    }
    const uint64_t chunk = std::clamp<uint64_t>(total / (uint64_t(tp.size()) * 4), kMinChunkBytes, max_chunk);
    thread_local std::vector<JobPlan> plan;
    if (plan.size() < size_t(n_jobs)) plan.resize(n_jobs);
    uint32_t n_tasks = 0;
    for (int i = 0; i < n_jobs; ++i) {
        const Mat& W = jobs[i].W;
        const uint64_t row_cost = std::max<uint64_t>(1, W.row_bytes) * std::max<uint64_t>(1, mult(jobs[i]));
        uint32_t rpt = uint32_t(std::max<uint64_t>(1, chunk / row_cost));
        // Keep at least ~2 tasks per thread when raising the floor.
        const uint32_t floor_rows = std::min<uint32_t>(min_rows, std::max<uint32_t>(4, W.rows / (2 * tp.size())));
        rpt = std::max(rpt, floor_rows);
        if (rpt >= 4) rpt &= ~3u;
        rpt = std::min(rpt, std::max<uint32_t>(W.rows, 1));
        plan[i] = {n_tasks, rpt};
        n_tasks += (W.rows + rpt - 1) / rpt;
    }
    struct Ctx {
        const Job* jobs;
        const JobPlan* plan;
        int n_jobs;
        Run* run;
    } ctx{jobs, plan.data(), n_jobs, &run};
    tp.run(n_tasks, [](void* c, uint32_t task, int) {
        const Ctx& m = *static_cast<const Ctx*>(c);
        const JobPlan* it = std::upper_bound(m.plan, m.plan + m.n_jobs, task,
                                             [](uint32_t t, const JobPlan& p) { return t < p.first_task; }) - 1;
        const Job& j = m.jobs[it - m.plan];
        const uint32_t r0 = (task - it->first_task) * it->rows_per_task;
        (*m.run)(j, r0, std::min(j.W.rows, r0 + it->rows_per_task));
    }, &ctx);
}

}  // namespace

void matvec_q_multi(ThreadPool& tp, const MatVecQJob* jobs, int n_jobs) {
    run_row_jobs(
        tp, jobs, n_jobs, [](const MatVecQJob&) { return 1u; }, kMaxChunkBytes, 1,
        [](const MatVecQJob& j, uint32_t r0, uint32_t r1) { matvec_q(j.W, *j.x, j.y, r0, r1); });
}

// ---- batched fixed-point products ------------------------------------------------------------------------
// Same per-(row, vector) arithmetic as q6_k_row_q / q8_0_rows_q (bit-identical results), but the
// weights of a row are loaded and unpacked once for up to 4 vectors.

namespace {

template <int NV, int P>
void q6_k_row_q_multi(const uint8_t* row, uint32_t nsb, const QAct* const xa[], float* const yv[], uint32_t r) {
    float32x4_t facc[NV];
    float64x2_t dacc[NV];
    for (int v = 0; v < NV; ++v) {
        facc[v] = vdupq_n_f32(0.0f);
        dacc[v] = vdupq_n_f64(0.0);
    }
    for (uint32_t sb = 0; sb < nsb; ++sb, row += 210) {
        int32x4_t sc[NV][4], acc[NV][2];
        Q6Acc3 acc3[NV];
        for (int v = 0; v < NV; ++v) {
            q6_scales(row, xa[v]->m16.data() + 16 * sb, sc[v]);
            for (int p = 0; p < 2; ++p) acc[v][p] = vdupq_n_s32(0);
            acc3[v].clear();
        }
        for (int h = 0; h < 2; ++h) {
            uint8x16_t q[8];
            q6_unpack_u(row, h, q);
            for (int g = 0; g < 2; ++g) {
                const int m = 2 * h + g;
                for (int v = 0; v < NV; ++v) {
                    const Planes pl(*xa[v]);
                    if constexpr (P == 3) {
                        q6_group3(acc3[v], q + 4 * g, pl, 256 * sb + 64 * m, sc[v][m]);
                    } else {
                        for (int p = 0; p < 2; ++p)
                            acc[v][p] = vmlaq_s32(acc[v][p],
                                                  q6_group(q + 4 * g, pl.p[p] + 256 * sb + 64 * m, pl.bias[p] + 16 * sb + 4 * m),
                                                  sc[v][m]);
                    }
                }
            }
        }
        const float d = f16_to_f32(row + 208);
        for (int v = 0; v < NV; ++v) {
            if constexpr (P == 2) {
                const float ds = d * xa[v]->sblk[sb];
                const float32x4_t f = vfmaq_n_f32(vcvtq_f32_s32(acc[v][0]), vcvtq_f32_s32(acc[v][1]), 256.0f);
                facc[v] = vfmaq_n_f32(facc[v], f, ds);
            } else {
                const double ds = double(d) * double(xa[v]->sblk[sb]);
                dacc[v] = vfmaq_n_f64(dacc[v], vcvtq_f64_s64(acc3[v].total()), ds);
            }
        }
    }
    for (int v = 0; v < NV; ++v) {
        if constexpr (P == 2) yv[v][r] = vaddvq_f32(facc[v]);
        else yv[v][r] = float(vaddvq_f64(dacc[v]));
    }
}

template <int NV, int P>
void q8_0_row_q_multi(const uint8_t* row, uint32_t cols, const QAct* const xa[], float* const yv[], uint32_t r) {
    const uint32_t ng = cols / 128;
    const int32x4_t zero = vdupq_n_s32(0);
    float32x4_t acc[NV];
    float64x2_t dacc[NV][2];
    for (int v = 0; v < NV; ++v) {
        acc[v] = vdupq_n_f32(0.0f);
        dacc[v][0] = dacc[v][1] = vdupq_n_f64(0.0);
    }
    for (uint32_t g = 0; g < ng; ++g) {
        const uint8_t* blk = row + 136 * g;
        int8x16_t q0[4], q1[4];
        for (int b = 0; b < 4; ++b) {
            q0[b] = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 34 * b + 2));
            q1[b] = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 34 * b + 18));
        }
        const uint64_t u = rd_u16(blk) | rd_u16(blk + 34) << 16 | rd_u16(blk + 68) << 32 | rd_u16(blk + 102) << 48;
        const float32x4_t d4 = vcvt_f32_f16(vreinterpret_f16_u64(vcreate_u64(u)));
        for (int v = 0; v < NV; ++v) {
            const int8_t* a0 = xa[v]->p0.data() + 128 * g;
            const int8_t* a1 = xa[v]->p1.data() + 128 * g;
            int32x4_t c[4], c2[4];
            for (int b = 0; b < 4; ++b) {
                if constexpr (P == 2) {
                    const int32x4_t dh =
                        vdotq_s32(vdotq_s32(zero, q0[b], vld1q_s8(a1 + 32 * b)), q1[b], vld1q_s8(a1 + 32 * b + 16));
                    c[b] = vdotq_s32(vdotq_s32(vshlq_n_s32(dh, 8), q0[b], vld1q_s8(a0 + 32 * b)), q1[b],
                                     vld1q_s8(a0 + 32 * b + 16));
                } else {
                    const int32x4_t dh = usdot2(zero, vld1q_s8(a1 + 32 * b), q0[b], vld1q_s8(a1 + 32 * b + 16), q1[b]);
                    c[b] = usdot2(vshlq_n_s32(dh, 8), vld1q_s8(a0 + 32 * b), q0[b], vld1q_s8(a0 + 32 * b + 16), q1[b]);
                }
                if constexpr (P == 3) {
                    const int8_t* a2 = xa[v]->p2.data() + 128 * g;
                    c2[b] = vdotq_s32(vdotq_s32(zero, q0[b], vld1q_s8(a2 + 32 * b)), q1[b], vld1q_s8(a2 + 32 * b + 16));
                }
            }
            const int32x4_t pc = vpaddq_s32(vpaddq_s32(c[0], c[1]), vpaddq_s32(c[2], c[3]));
            if constexpr (P == 2) {
                acc[v] = vfmaq_f32(acc[v], vcvtq_f32_s32(pc), vmulq_f32(d4, vld1q_f32(xa[v]->s32.data() + 4 * g)));
            } else {
                const int32x4_t p2 = vpaddq_s32(vpaddq_s32(c2[0], c2[1]), vpaddq_s32(c2[2], c2[3]));
                const int64x2_t tlo = vaddw_s32(vshll_n_s32(vget_low_s32(p2), 16), vget_low_s32(pc));
                const int64x2_t thi = vaddw_high_s32(vshll_high_n_s32(p2, 16), pc);
                const double* s = xa[v]->s32d.data() + 4 * g;
                dacc[v][0] = vfmaq_f64(dacc[v][0], vcvtq_f64_s64(tlo), vmulq_f64(vcvt_f64_f32(vget_low_f32(d4)), vld1q_f64(s)));
                dacc[v][1] = vfmaq_f64(dacc[v][1], vcvtq_f64_s64(thi), vmulq_f64(vcvt_high_f64_f32(d4), vld1q_f64(s + 2)));
            }
        }
    }
    for (int v = 0; v < NV; ++v) {
        if constexpr (P == 2) yv[v][r] = vaddvq_f32(acc[v]);
        else yv[v][r] = float(vaddvq_f64(vaddq_f64(dacc[v][0], dacc[v][1])));
    }
}

template <int NV, int P>
void matmat_q_row(const Mat& W, const QAct* const xa[], float* const yv[], uint32_t r) {
    if (W.type == GType::Q6_K) q6_k_row_q_multi<NV, P>(W.row(r), W.cols / 256, xa, yv, r);
    else q8_0_row_q_multi<NV, P>(W.row(r), W.cols, xa, yv, r);
}

template <int P>
void matmat_q_rows(const Mat& W, const QAct* const xa[], float* const yv[], uint32_t nq, uint32_t r0, uint32_t r1) {
    // Rows outer, vector groups inner: a row's weights stay in L1 across the groups.
    for (uint32_t r = r0; r < r1; ++r) {
        for (uint32_t b = 0; b < nq; b += 4) {
            switch (std::min(4u, nq - b)) {
                case 4: matmat_q_row<4, P>(W, xa + b, yv + b, r); break;
                case 3: matmat_q_row<3, P>(W, xa + b, yv + b, r); break;
                case 2: matmat_q_row<2, P>(W, xa + b, yv + b, r); break;
                default: matmat_q_row<1, P>(W, xa + b, yv + b, r); break;
            }
        }
    }
}

}  // namespace

void matmat_q(const Mat& W, const QAct* X, float* Y, size_t ys, uint32_t nb, uint32_t r0, uint32_t r1) {
    if (nb == 0 || r0 >= r1) return;
    for (uint32_t b = 0; b < nb; ++b)
        if (X[b].n != W.cols) fatal("matmat_q: activation length %zu != %u columns", X[b].n, W.cols);
    if (nb == 1) {
        matvec_q(W, X[0], Y, r0, r1);
        return;
    }
    for (uint32_t b0 = 0; b0 < nb; b0 += 64) {
        // Vectors that need the exact path (all of them for types without an integer kernel) go
        // through matvec_q; the rest are batched by plane count.
        const QAct* xa[2][64];
        float* yv[2][64];
        uint32_t nq[2] = {0, 0};
        for (uint32_t b = b0; b < std::min(nb, b0 + 64); ++b) {
            if (X[b].exact || !matvec_q_supported(W.type)) {
                matvec_q(W, X[b], Y + size_t(b) * ys, r0, r1);
            } else {
                const int k = X[b].planes == 3;
                xa[k][nq[k]] = &X[b];
                yv[k][nq[k]++] = Y + size_t(b) * ys;
            }
        }
        if (nq[0]) matmat_q_rows<2>(W, xa[0], yv[0], nq[0], r0, r1);
        if (nq[1]) matmat_q_rows<3>(W, xa[1], yv[1], nq[1], r0, r1);
    }
}

void matmat_q_multi(ThreadPool& tp, const MatMatQJob* jobs, int n_jobs) {
    run_row_jobs(
        tp, jobs, n_jobs, [](const MatMatQJob& j) { return j.nb; }, kMaxChunkBytes * 4, 4,
        [](const MatMatQJob& j, uint32_t r0, uint32_t r1) { matmat_q(j.W, j.X, j.Y, j.ys, j.nb, r0, r1); });
}


// ---- batched products ---------------------------------------------------------------------------------
// Rows are processed in tiles of 4: the tile's columns [k0, k0 + kc) are decoded once to float
// (exactly the decode_row values; F32 rows are used in place) and then dotted against every
// activation vector, 4 vectors at a time, with a 4x4 tile of float32x4 accumulators in
// registers. Columns are blocked so the nb x kc slice of activations stays in L1 while all row
// tiles of the range stream past it. Result = per-vector matvec up to float summation order.

namespace {

void dec_q8_0_neon(const uint8_t* b, uint32_t nblocks, float* out) {
    const Spread s;
    for (uint32_t i = 0; i < nblocks; ++i, b += 34, out += 32) {
        const float d = f16_to_f32(b);
        const int8x16_t q0 = vld1q_s8(reinterpret_cast<const int8_t*>(b + 2));
        const int8x16_t q1 = vld1q_s8(reinterpret_cast<const int8_t*>(b + 18));
        vst1q_f32(out + 0, vmulq_n_f32(i8_lanes_to_f32(q0, s.t0), d));
        vst1q_f32(out + 4, vmulq_n_f32(i8_lanes_to_f32(q0, s.t1), d));
        vst1q_f32(out + 8, vmulq_n_f32(i8_lanes_to_f32(q0, s.t2), d));
        vst1q_f32(out + 12, vmulq_n_f32(i8_lanes_to_f32(q0, s.t3), d));
        vst1q_f32(out + 16, vmulq_n_f32(i8_lanes_to_f32(q1, s.t0), d));
        vst1q_f32(out + 20, vmulq_n_f32(i8_lanes_to_f32(q1, s.t1), d));
        vst1q_f32(out + 24, vmulq_n_f32(i8_lanes_to_f32(q1, s.t2), d));
        vst1q_f32(out + 28, vmulq_n_f32(i8_lanes_to_f32(q1, s.t3), d));
    }
}

// Same values as dec_q6_k: (d * sc) * (q - 32), one rounding.
void dec_q6_k_neon(const uint8_t* row, uint32_t nsb, float* out) {
    const Spread s;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t k32 = vdupq_n_s8(32);
    for (uint32_t sb = 0; sb < nsb; ++sb, row += 210, out += 256) {
        const uint8_t* ql = row;
        const uint8_t* qh = row + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(row + 192);
        const float d = f16_to_f32(row + 208);
        float sf[16];
        for (int j = 0; j < 16; ++j) sf[j] = d * float(sc[j]);
        for (int h = 0; h < 2; ++h) {
            const uint8x16_t l0 = vld1q_u8(ql + 64 * h), l1 = vld1q_u8(ql + 64 * h + 16);
            const uint8x16_t l2 = vld1q_u8(ql + 64 * h + 32), l3 = vld1q_u8(ql + 64 * h + 48);
            const uint8x16_t h0 = vld1q_u8(qh + 32 * h), h1 = vld1q_u8(qh + 32 * h + 16);
            auto mk = [&](uint8x16_t lo, uint8x16_t hi2) {
                return vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(lo, hi2, 4)), k32);
            };
            int8x16_t q[8];
            q[0] = mk(l0, vandq_u8(h0, m3));
            q[1] = mk(l1, vandq_u8(h1, m3));
            q[2] = mk(l2, vandq_u8(vshrq_n_u8(h0, 2), m3));
            q[3] = mk(l3, vandq_u8(vshrq_n_u8(h1, 2), m3));
            q[4] = mk(vshrq_n_u8(l0, 4), vandq_u8(vshrq_n_u8(h0, 4), m3));
            q[5] = mk(vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(h1, 4), m3));
            q[6] = mk(vshrq_n_u8(l2, 4), vshrq_n_u8(h0, 6));
            q[7] = mk(vshrq_n_u8(l3, 4), vshrq_n_u8(h1, 6));
            for (int k = 0; k < 8; ++k) {
                const float f = sf[8 * h + k];
                float* o = out + 128 * h + 16 * k;
                vst1q_f32(o + 0, vmulq_n_f32(i8_lanes_to_f32(q[k], s.t0), f));
                vst1q_f32(o + 4, vmulq_n_f32(i8_lanes_to_f32(q[k], s.t1), f));
                vst1q_f32(o + 8, vmulq_n_f32(i8_lanes_to_f32(q[k], s.t2), f));
                vst1q_f32(o + 12, vmulq_n_f32(i8_lanes_to_f32(q[k], s.t3), f));
            }
        }
    }
}

void dec_bf16_neon(const uint8_t* p, uint32_t n, float* out) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint16x8_t v = vld1q_u16(h + i);
        vst1q_f32(out + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)));
        vst1q_f32(out + i + 4, vreinterpretq_f32_u32(vshll_high_n_u16(v, 16)));
    }
    for (; i < n; ++i) {
        const uint32_t bits = uint32_t(h[i]) << 16;
        std::memcpy(out + i, &bits, 4);
    }
}

void dec_f16_neon(const uint8_t* p, uint32_t n, float* out) {
    const __fp16* h = reinterpret_cast<const __fp16*>(p);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float16x8_t v = vld1q_f16(h + i);
        vst1q_f32(out + i, vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(out + i + 4, vcvt_high_f32_f16(v));
    }
    for (; i < n; ++i) out[i] = float(h[i]);
}

// Decode columns [k0, k0 + n) of row r (k0 and n multiples of the block size).
void decode_cols(const Mat& W, uint32_t r, uint32_t k0, uint32_t n, float* out) {
    const uint8_t* row = W.row(r);
    switch (W.type) {
        case GType::Q8_0: dec_q8_0_neon(row + k0 / 32 * 34, n / 32, out); return;
        case GType::Q6_K: dec_q6_k_neon(row + k0 / 256 * 210, n / 256, out); return;
        case GType::BF16: dec_bf16_neon(row + 2 * uint64_t(k0), n, out); return;
        case GType::F16: dec_f16_neon(row + 2 * uint64_t(k0), n, out); return;
        default: {
            uint32_t epb, bpb;
            gtype_block(W.type, epb, bpb);
            decode_bytes(W.type, row + uint64_t(k0 / epb) * bpb, n, out);
            return;
        }
    }
}

}  // namespace

void decode_row_range(const Mat& W, uint32_t r, uint32_t k0, uint32_t n, float* out) { decode_cols(W, r, k0, n, out); }

namespace {

// res[v] lane i = sum_k w[i][k] * x[v][k] over k in [0, n). 4 rows x V vectors; KU independent
// accumulator sets so that every configuration keeps >= 12 FMA chains in flight.
template <int V, int KU>
inline void tile_dot(const float* const w[4], const float* const x[], uint32_t n, float32x4_t res[]) {
    float32x4_t acc[KU][4][V];
    for (int u = 0; u < KU; ++u)
        for (int i = 0; i < 4; ++i)
            for (int v = 0; v < V; ++v) acc[u][i][v] = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 4 * KU <= n; k += 4 * KU) {
        for (int u = 0; u < KU; ++u) {
            float32x4_t wv[4];
            for (int i = 0; i < 4; ++i) wv[i] = vld1q_f32(w[i] + k + 4 * u);
            for (int v = 0; v < V; ++v) {
                const float32x4_t xv = vld1q_f32(x[v] + k + 4 * u);
                for (int i = 0; i < 4; ++i) acc[u][i][v] = vfmaq_f32(acc[u][i][v], wv[i], xv);
            }
        }
    }
    for (; k + 4 <= n; k += 4) {
        float32x4_t wv[4];
        for (int i = 0; i < 4; ++i) wv[i] = vld1q_f32(w[i] + k);
        for (int v = 0; v < V; ++v) {
            const float32x4_t xv = vld1q_f32(x[v] + k);
            for (int i = 0; i < 4; ++i) acc[0][i][v] = vfmaq_f32(acc[0][i][v], wv[i], xv);
        }
    }
    for (int u = 1; u < KU; ++u)
        for (int i = 0; i < 4; ++i)
            for (int v = 0; v < V; ++v) acc[0][i][v] = vaddq_f32(acc[0][i][v], acc[u][i][v]);
    for (int v = 0; v < V; ++v)
        res[v] = vpaddq_f32(vpaddq_f32(acc[0][0][v], acc[0][1][v]), vpaddq_f32(acc[0][2][v], acc[0][3][v]));
    if (k < n) {
        float t[V][4] = {};
        for (; k < n; ++k)
            for (int v = 0; v < V; ++v)
                for (int i = 0; i < 4; ++i) t[v][i] += w[i][k] * x[v][k];
        for (int v = 0; v < V; ++v) res[v] = vaddq_f32(res[v], vld1q_f32(t[v]));
    }
}

// ---- small-nb fused kernels: decode each weight block into registers once and dot it with up
// to 4 vectors. Same formulation as matvec (raw integers dotted with x, block / sub-block scale
// applied per partial sum), without the scratch round trip of the tiled path.

// R rows x NV vectors of Q8_0, one block (32 columns) per step.
template <int R, int NV>
void q8_0_fused(const Mat& W, const float* const xv[], float* const yv[], uint32_t r) {
    const Spread s;
    const uint32_t nblk = W.cols / 32;
    const uint8_t* p[R];
    float32x4_t acc[R][NV];
    for (int i = 0; i < R; ++i) {
        p[i] = W.row(r + i);
        for (int v = 0; v < NV; ++v) acc[i][v] = vdupq_n_f32(0.0f);
    }
    for (uint32_t b = 0; b < nblk; ++b) {
        float32x4_t t[R][NV];
        for (int hh = 0; hh < 2; ++hh) {
            float32x4_t wq[R][4];
            for (int i = 0; i < R; ++i) {
                const int8x16_t q = vld1q_s8(reinterpret_cast<const int8_t*>(p[i] + 34 * b + 2 + 16 * hh));
                wq[i][0] = i8_lanes_to_f32(q, s.t0);
                wq[i][1] = i8_lanes_to_f32(q, s.t1);
                wq[i][2] = i8_lanes_to_f32(q, s.t2);
                wq[i][3] = i8_lanes_to_f32(q, s.t3);
            }
            for (int v = 0; v < NV; ++v) {
                const float* x = xv[v] + 32 * b + 16 * hh;
                const float32x4_t x0 = vld1q_f32(x), x1 = vld1q_f32(x + 4), x2 = vld1q_f32(x + 8), x3 = vld1q_f32(x + 12);
                for (int i = 0; i < R; ++i) {
                    float32x4_t a = hh ? vfmaq_f32(t[i][v], wq[i][0], x0) : vmulq_f32(wq[i][0], x0);
                    a = vfmaq_f32(a, wq[i][1], x1);
                    a = vfmaq_f32(a, wq[i][2], x2);
                    t[i][v] = vfmaq_f32(a, wq[i][3], x3);
                }
            }
        }
        for (int i = 0; i < R; ++i) {
            const float d = f16_to_f32(p[i] + 34 * b);
            for (int v = 0; v < NV; ++v) acc[i][v] = vfmaq_n_f32(acc[i][v], t[i][v], d);
        }
    }
    for (int i = 0; i < R; ++i)
        for (int v = 0; v < NV; ++v) yv[v][r + i] = vaddvq_f32(acc[i][v]);
}

// One Q6_K row x NV vectors (see q6_k_row for the formulation).
template <int NV>
void q6_k_fused(const uint8_t* row, uint32_t nsb, const float* const xv[], float* const yv[], uint32_t r) {
    const Spread s;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t k32 = vdupq_n_s8(32);
    float32x4_t acc[NV][2];
    for (int v = 0; v < NV; ++v) acc[v][0] = acc[v][1] = vdupq_n_f32(0.0f);
    for (uint32_t sb = 0; sb < nsb; ++sb, row += 210) {
        const uint8_t* ql = row;
        const uint8_t* qh = row + 128;
        const float d = f16_to_f32(row + 208);
        const int8x16_t sc8 = vld1q_s8(reinterpret_cast<const int8_t*>(row + 192));
        const int16x8_t sc_lo = vmovl_s8(vget_low_s8(sc8)), sc_hi = vmovl_high_s8(sc8);
        float32x4_t sf[4];
        sf[0] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(sc_lo))), d);
        sf[1] = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(sc_lo)), d);
        sf[2] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(sc_hi))), d);
        sf[3] = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(sc_hi)), d);
        for (int h = 0; h < 2; ++h) {
            const uint8x16_t l0 = vld1q_u8(ql + 64 * h), l1 = vld1q_u8(ql + 64 * h + 16);
            const uint8x16_t l2 = vld1q_u8(ql + 64 * h + 32), l3 = vld1q_u8(ql + 64 * h + 48);
            const uint8x16_t h0 = vld1q_u8(qh + 32 * h), h1 = vld1q_u8(qh + 32 * h + 16);
            auto mk = [&](uint8x16_t lo, uint8x16_t hi2) {
                return vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(lo, hi2, 4)), k32);
            };
            int8x16_t q[8];
            q[0] = mk(l0, vandq_u8(h0, m3));
            q[1] = mk(l1, vandq_u8(h1, m3));
            q[2] = mk(l2, vandq_u8(vshrq_n_u8(h0, 2), m3));
            q[3] = mk(l3, vandq_u8(vshrq_n_u8(h1, 2), m3));
            q[4] = mk(vshrq_n_u8(l0, 4), vandq_u8(vshrq_n_u8(h0, 4), m3));
            q[5] = mk(vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(h1, 4), m3));
            q[6] = mk(vshrq_n_u8(l2, 4), vshrq_n_u8(h0, 6));
            q[7] = mk(vshrq_n_u8(l3, 4), vshrq_n_u8(h1, 6));
            for (int k = 0; k < 8; ++k) {
                const float32x4_t w0 = i8_lanes_to_f32(q[k], s.t0), w1 = i8_lanes_to_f32(q[k], s.t1);
                const float32x4_t w2 = i8_lanes_to_f32(q[k], s.t2), w3 = i8_lanes_to_f32(q[k], s.t3);
                for (int v = 0; v < NV; ++v) {
                    const float* x = xv[v] + 256 * sb + 128 * h + 16 * k;
                    float32x4_t a = vmulq_f32(w0, vld1q_f32(x));
                    a = vfmaq_f32(a, w1, vld1q_f32(x + 4));
                    a = vfmaq_f32(a, w2, vld1q_f32(x + 8));
                    a = vfmaq_f32(a, w3, vld1q_f32(x + 12));
                    const int j = 8 * h + k;
                    float32x4_t& A = acc[v][k & 1];
                    switch (j & 3) {
                        case 0: A = vfmaq_laneq_f32(A, a, sf[j >> 2], 0); break;
                        case 1: A = vfmaq_laneq_f32(A, a, sf[j >> 2], 1); break;
                        case 2: A = vfmaq_laneq_f32(A, a, sf[j >> 2], 2); break;
                        default: A = vfmaq_laneq_f32(A, a, sf[j >> 2], 3); break;
                    }
                }
            }
        }
    }
    for (int v = 0; v < NV; ++v) yv[v][r] = vaddvq_f32(vaddq_f32(acc[v][0], acc[v][1]));
}

// Float weight rows (F32 / BF16 / F16) x NV vectors, 16 columns per step, conversion inline.
template <GType T>
inline void load16(const uint8_t* p, uint32_t i, float32x4_t w[4]) {
    if constexpr (T == GType::F32) {
        const float* f = reinterpret_cast<const float*>(p) + i;
        w[0] = vld1q_f32(f), w[1] = vld1q_f32(f + 4), w[2] = vld1q_f32(f + 8), w[3] = vld1q_f32(f + 12);
    } else if constexpr (T == GType::BF16) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(p) + i;
        const uint16x8_t v0 = vld1q_u16(h), v1 = vld1q_u16(h + 8);
        w[0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v0), 16));
        w[1] = vreinterpretq_f32_u32(vshll_high_n_u16(v0, 16));
        w[2] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v1), 16));
        w[3] = vreinterpretq_f32_u32(vshll_high_n_u16(v1, 16));
    } else {
        const __fp16* h = reinterpret_cast<const __fp16*>(p) + i;
        const float16x8_t v0 = vld1q_f16(h), v1 = vld1q_f16(h + 8);
        w[0] = vcvt_f32_f16(vget_low_f16(v0)), w[1] = vcvt_high_f32_f16(v0);
        w[2] = vcvt_f32_f16(vget_low_f16(v1)), w[3] = vcvt_high_f32_f16(v1);
    }
}

template <GType T>
inline float load1(const uint8_t* p, uint32_t i) {
    if constexpr (T == GType::F32) return reinterpret_cast<const float*>(p)[i];
    else if constexpr (T == GType::BF16) {
        const uint32_t bits = uint32_t(reinterpret_cast<const uint16_t*>(p)[i]) << 16;
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    } else return float(reinterpret_cast<const __fp16*>(p)[i]);
}

template <GType T, int NV>
void float_row_fused(const uint8_t* row, uint32_t n, const float* const xv[], float* const yv[], uint32_t r) {
    float32x4_t acc[NV][4];
    for (int v = 0; v < NV; ++v)
        for (int j = 0; j < 4; ++j) acc[v][j] = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t w[4];
        load16<T>(row, i, w);
        for (int v = 0; v < NV; ++v)
            for (int j = 0; j < 4; ++j) acc[v][j] = vfmaq_f32(acc[v][j], w[j], vld1q_f32(xv[v] + i + 4 * j));
    }
    for (int v = 0; v < NV; ++v) {
        float s = vaddvq_f32(vaddq_f32(vaddq_f32(acc[v][0], acc[v][1]), vaddq_f32(acc[v][2], acc[v][3])));
        for (uint32_t k = i; k < n; ++k) s += load1<T>(row, k) * xv[v][k];
        yv[v][r] = s;
    }
}

template <GType T, int NV>
void float_group(const Mat& W, const float* const xv[], float* const yv[], uint32_t r0, uint32_t r1) {
    for (uint32_t r = r0; r < r1; ++r) float_row_fused<T, NV>(W.row(r), W.cols, xv, yv, r);
}

// Fused path for small nb on Q8_0 / Q6_K, vectors in groups of up to 4. Crossovers measured
// against the tiled path at 16 threads (single-threaded, tiled already wins for Q6_K at nb = 4).
constexpr uint32_t kFusedMaxNbQ8 = 4, kFusedMaxNbQ6 = 4, kFusedMaxNbFloat = 4;

template <int NV>
void fused_group(const Mat& W, const float* const xv[], float* const yv[], uint32_t r0, uint32_t r1) {
    if (W.type == GType::Q8_0) {
        uint32_t r = r0;
        for (; r + 2 <= r1; r += 2) q8_0_fused<2, NV>(W, xv, yv, r);
        for (; r < r1; ++r) q8_0_fused<1, NV>(W, xv, yv, r);
    } else if (W.type == GType::Q6_K) {
        for (uint32_t r = r0; r < r1; ++r) q6_k_fused<NV>(W.row(r), W.cols / 256, xv, yv, r);
    } else if (W.type == GType::F32) {
        float_group<GType::F32, NV>(W, xv, yv, r0, r1);
    } else if (W.type == GType::BF16) {
        float_group<GType::BF16, NV>(W, xv, yv, r0, r1);
    } else {
        float_group<GType::F16, NV>(W, xv, yv, r0, r1);
    }
}

void matmat_fused(const Mat& W, const float* X, size_t xs, float* Y, size_t ys, uint32_t nb, uint32_t r0,
                  uint32_t r1) {
    for (uint32_t b = 0; b < nb; b += 4) {
        const uint32_t nv = std::min(4u, nb - b);
        const float* xv[4];
        float* yv[4];
        for (uint32_t v = 0; v < nv; ++v) {
            xv[v] = X + size_t(b + v) * xs;
            yv[v] = Y + size_t(b + v) * ys;
        }
        switch (nv) {
            case 4: fused_group<4>(W, xv, yv, r0, r1); break;
            case 3: fused_group<3>(W, xv, yv, r0, r1); break;
            case 2: fused_group<2>(W, xv, yv, r0, r1); break;
            default: fused_group<1>(W, xv, yv, r0, r1); break;
        }
    }
}

// Bytes of activations (nb vectors x kc columns) kept hot in L1 per column block.
constexpr uint64_t kMatMatActBytes = 48 << 10;
// Rows per outer block of the tiled kernel (multiple of 4).
constexpr uint32_t kMatMatRowBlock = 64;
constexpr uint32_t kMatMatPackMinNb = 8;  // pack activations when nb exceeds this

void matmat_tiled(const Mat& W, const float* X, size_t xs, float* Y, size_t ys, uint32_t nb, uint32_t r0,
                  uint32_t r1) {
    const uint32_t cols = W.cols;
    uint32_t kc = cols;
    const uint64_t fit = kMatMatActBytes / (4ull * nb);
    if (fit < cols) kc = std::min(cols, std::max<uint32_t>(256, uint32_t(fit) & ~255u));
    const bool direct = W.type == GType::F32;
    // With many vectors the activation slices are packed contiguously: the caller's vectors are
    // usually a power-of-two number of bytes apart, which maps every slice onto the same few L1
    // sets. A handful of streams fits the associativity, and copying would cost more than it saves.
    const bool pack = nb > kMatMatPackMinNb;
    const size_t kcp = (kc + 3) & ~size_t(3);
    thread_local std::vector<float> scratch, zeros, xpack;
    if (!direct && scratch.size() < 4 * size_t(kc)) scratch.resize(4 * size_t(kc));
    if (zeros.size() < kc) zeros.assign(kc, 0.0f);
    if (pack && xpack.size() < nb * kcp) xpack.resize(nb * kcp);
    // Row blocks outermost: a block's weights (re-read once per column block) stay in L2 and its
    // slice of Y in L1, however long the row range is.
    for (uint32_t rb0 = r0; rb0 < r1; rb0 += kMatMatRowBlock) {
        const uint32_t rb1 = std::min(r1, rb0 + kMatMatRowBlock);
        for (uint32_t k0 = 0; k0 < cols; k0 += kc) {
            const uint32_t n = std::min(kc, cols - k0);
            const bool first = k0 == 0;
            if (pack)
                for (uint32_t b = 0; b < nb; ++b)
                    std::memcpy(xpack.data() + b * kcp, X + size_t(b) * xs + k0, n * sizeof(float));
            for (uint32_t r = rb0; r < rb1; r += 4) {
                const uint32_t nr = std::min(4u, rb1 - r);
                const float* w[4];
                for (uint32_t i = 0; i < 4; ++i) {
                    if (i >= nr) {
                        w[i] = zeros.data();
                    } else if (direct) {
                        w[i] = reinterpret_cast<const float*>(W.row(r + i)) + k0;
                    } else {
                        decode_cols(W, r + i, k0, n, scratch.data() + i * size_t(kc));
                        w[i] = scratch.data() + i * size_t(kc);
                    }
                }
                for (uint32_t b = 0; b < nb;) {
                    const uint32_t nv = nb - b >= 6 ? 6 : std::min(4u, nb - b);
                    const float* xv[6];
                    for (uint32_t v = 0; v < nv; ++v)
                    xv[v] = pack ? xpack.data() + (b + v) * kcp : X + size_t(b + v) * xs + k0;
                    float32x4_t res[6];
                    switch (nv) {
                        case 6: tile_dot<6, 1>(w, xv, n, res); break;
                        case 4: tile_dot<4, 1>(w, xv, n, res); break;
                        case 3: tile_dot<3, 1>(w, xv, n, res); break;
                        case 2: tile_dot<2, 2>(w, xv, n, res); break;
                        default: tile_dot<1, 4>(w, xv, n, res); break;
                    }
                    for (uint32_t v = 0; v < nv; ++v) {
                        float* yv = Y + size_t(b + v) * ys + r;
                        if (nr == 4) {
                            vst1q_f32(yv, first ? res[v] : vaddq_f32(vld1q_f32(yv), res[v]));
                        } else {
                            float t[4];
                            vst1q_f32(t, res[v]);
                            for (uint32_t i = 0; i < nr; ++i) yv[i] = first ? t[i] : yv[i] + t[i];
                        }
                    }
                    b += nv;
                }
            }
        }
    }
}

}  // namespace

void matmat(const Mat& W, const float* X, size_t xs, float* Y, size_t ys, uint32_t nb, uint32_t r0, uint32_t r1) {
    if (nb == 1) {
        matvec(W, X, Y, r0, r1);
        return;
    }
    if (nb == 0 || r0 >= r1) return;
    if (!supported(W.type)) fatal("matmat: unsupported tensor type %s", gtype_name(W.type));
    const bool float_w = W.type == GType::F32 || W.type == GType::BF16 || W.type == GType::F16;
    if ((W.type == GType::Q8_0 && nb <= kFusedMaxNbQ8) || (W.type == GType::Q6_K && nb <= kFusedMaxNbQ6) ||
        (float_w && nb <= kFusedMaxNbFloat)) {
        matmat_fused(W, X, xs, Y, ys, nb, r0, r1);
        return;
    }
    matmat_tiled(W, X, xs, Y, ys, nb, r0, r1);
}

void matmat_multi(ThreadPool& tp, const MatMatJob* jobs, int n_jobs) {
    // Work is proportional to weight bytes times the number of vectors. When the tiled kernel
    // packs activations (large nb), tasks get at least 16 rows (if that still leaves ~2 tasks
    // per thread) so the per-task packing and activation traffic is amortized.
    uint32_t max_nb = 0;
    for (int i = 0; i < n_jobs; ++i) max_nb = std::max(max_nb, jobs[i].nb);
    run_row_jobs(
        tp, jobs, n_jobs, [](const MatMatJob& j) { return j.nb; }, kMaxChunkBytes * 4,
        max_nb > kMatMatPackMinNb ? 16u : 4u,
        [](const MatMatJob& j, uint32_t r0, uint32_t r1) { matmat(j.W, j.X, j.xs, j.Y, j.ys, j.nb, r0, r1); });
}

// ---- vector helpers ---------------------------------------------------------------------------------

float vdot(const float* a, const float* b, size_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

float vsumsq(const float* a, size_t n) { return vdot(a, a, n); }

void vaxpy(float* y, float a, const float* x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i), a));
    for (; i < n; ++i) y[i] += a * x[i];
}

void vscale(float* y, float a, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vmulq_n_f32(vld1q_f32(y + i), a));
    for (; i < n; ++i) y[i] *= a;
}

void vmul(float* y, const float* a, const float* b, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    for (; i < n; ++i) y[i] = a[i] * b[i];
}

void vadd(float* y, const float* x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vaddq_f32(vld1q_f32(y + i), vld1q_f32(x + i)));
    for (; i < n; ++i) y[i] += x[i];
}

void rmsnorm(float* y, const float* x, const float* gamma, size_t n, float eps) {
    const float scale = 1.0f / std::sqrt(vsumsq(x, n) / float(n) + eps);
    if (!gamma) {
        if (y != x) std::memmove(y, x, n * sizeof(float));
        vscale(y, scale, n);
        return;
    }
    size_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(y + i, vmulq_f32(vmulq_n_f32(vld1q_f32(x + i), scale), vld1q_f32(gamma + i)));
    for (; i < n; ++i) y[i] = x[i] * scale * gamma[i];
}

float sigmoidf(float x) {
    const float e = std::exp(-std::fabs(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

float softplusf(float x) { return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x))); }

void vsigmoid(float* y, const float* x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vsigmoidq(vld1q_f32(x + i)));
    for (; i < n; ++i) y[i] = sigmoidf(x[i]);
}

void vsilu(float* y, const float* x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        vst1q_f32(y + i, vmulq_f32(v, vsigmoidq(v)));
    }
    for (; i < n; ++i) y[i] = x[i] * sigmoidf(x[i]);
}

}  // namespace q4
