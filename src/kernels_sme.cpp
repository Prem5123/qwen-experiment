// Batched products on the SME outer-product unit (see kernels.h, "batched products on the SME").
//
// Weights reach the FMOPA loops as a k-major panel: P[k * ws + i] = W[row0 + i][k]. For a Mat,
// NEON code builds it per super-group of up to 64 rows (4 groups of 16 side by side, ws = 64):
// Q8_0 and Q6_K are decoded and transposed in one pass (16 x 16 int8 tiles, 4 rows gathered into
// int32 lanes by one table lookup, then converted and scaled), other types are decoded into
// 256-column pieces and transposed as floats. matmat_sme_t reads the caller's transposed float
// matrix in place (ws = its stride).
//
// A streaming function runs, for one 64-vector block of the transposed, zero-padded activations
// and every K-chunk of a K-segment, FMOPA loops over the 4 ZA tiles arranged as
//   1 row group x 4 vector tiles (blocks of 48..64 vectors), 2 x 2 (32 vectors) or 4 x 1 (16),
// so every k step needs only 5 (or 4) vector loads for 4 FMOPA, and stores each chunk's tiles
// (4 vertical slices per MOVA + 4-register store; a slice = one vector's 16 row outputs).
// Back in normal mode, NEON adds the chunk partials, in chunk order, to double accumulators.
//
// K is walked in segments (all of K when the panel is small): for each segment, every 64-row
// panel of the call is built for that segment only and every vector block runs against it, so
// the panel segment and the activation segment stay in L2 together however long K is. The
// double accumulators of the call live in memory between segments (registers when there is
// a single segment).
//
// Accuracy: plain float32 accumulation over all K (one FMOPA chain per output) has an error of
// ~2e-8 RMS / 1e-7 max of |w||x|; chunks of C columns summed in double reduce it to
// ~2.4e-8 * sqrt(C / K) RMS. C = 128 for K >= 1024, 64 for K >= 512, else 32.
//
// Determinism: every output is computed by the same sequence of operations (its own row, fixed
// chunk boundaries at multiples of C, fixed double summation order in chunk order, exact double
// stores between segments), independent of the row range, the group it lands in, the segment
// length, the vector range and the thread.

#include "kernels.h"

#include <arm_neon.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cstring>
#include <vector>

#if defined(__ARM_FEATURE_SME2) && defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#define Q4_HAVE_SME 1
#else
#define Q4_HAVE_SME 0
#endif

namespace q4 {

namespace {

constexpr uint32_t kGroup = 16;              // rows per row group (one ZA tile height)
constexpr uint32_t kSuper = 64;              // rows per panel (4 row groups)
constexpr uint32_t kBlock = 64;              // vectors per block (4 tiles)
constexpr uint32_t kPieceCols = 256;         // decode piece (16 x 256 floats = 16 KB, in L1)
constexpr uint32_t kPartChunk = 4 * 4 * 256; // partial floats per chunk of a block: 4 groups x 4 tiles

uint32_t chunk_cols(uint32_t K) { return K >= 1024 ? 128 : K >= 512 ? 64 : 32; }

// K-segment length (a multiple of 256 and of C, or K): one segment while the 64-row panel
// (K * 256 bytes) is at most 512 KB.
uint32_t seg_cols(uint32_t K) { return K <= 2048 ? K : 1024; }

bool detect_sme() {
#if Q4_HAVE_SME
    int v = 0;
    size_t sz = sizeof v;
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &v, &sz, nullptr, 0) != 0 || !v) return false;
    int svl = 0;
    sz = sizeof svl;
    if (sysctlbyname("hw.optional.arm.sme_max_svl_b", &svl, &sz, nullptr, 0) != 0) return false;
    return svl == 64;  // the kernels assume 16 floats per streaming vector
#else
    return false;
#endif
}

struct Scratch {
    FBuf panel;   // segment x 64 (+ slack for 4-vector loads)
    FBuf piece;   // 16 x kPieceCols
    FBuf part;    // chunk partials of one block and segment
    std::vector<double> acc;  // double accumulators between segments
    void grow(FBuf& b, size_t n) {
        if (b.size() < n) b.resize(n);
    }
};

inline float f16_to_f32(const uint8_t* p) {
    __fp16 h;
    std::memcpy(&h, p, 2);
    return float(h);
}

// 4x4 transpose of rows a[0..3] (4 floats each); c[j] = column j.
inline void transpose4(const float32x4_t a[4], float32x4_t c[4]) {
    const float32x4_t t0 = vtrn1q_f32(a[0], a[1]), t1 = vtrn2q_f32(a[0], a[1]);
    const float32x4_t t2 = vtrn1q_f32(a[2], a[3]), t3 = vtrn2q_f32(a[2], a[3]);
    c[0] = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    c[1] = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    c[2] = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    c[3] = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

// Table lookup indices for column k of a 4-row x 16-byte table: int32 lane j gets row j's byte k
// in its top byte (other bytes index >= 64, i.e. zero). Index for column k = base + k.
alignas(16) constexpr uint8_t kGatherBase[16] = {0xC0, 0xC0, 0xC0, 0, 0xC0, 0xC0, 0xC0, 16, 0xC0, 0xC0, 0xC0, 32, 0xC0, 0xC0, 0xC0, 48};

// 16 rows x 16 int8 columns (row i at q[i]), row i scaled by sc[i] -> out[k * 64 + i] for k < 16.
// Values are float(q) * scale, exactly as the row decoders compute them.
inline void emit16(const int8_t* const q[16], const float* sc, float* out) {
    uint8x16x4_t t[4];
    float32x4_t s[4];
    for (int r = 0; r < 4; ++r) {
        t[r].val[0] = vld1q_u8(reinterpret_cast<const uint8_t*>(q[4 * r]));
        t[r].val[1] = vld1q_u8(reinterpret_cast<const uint8_t*>(q[4 * r + 1]));
        t[r].val[2] = vld1q_u8(reinterpret_cast<const uint8_t*>(q[4 * r + 2]));
        t[r].val[3] = vld1q_u8(reinterpret_cast<const uint8_t*>(q[4 * r + 3]));
        s[r] = vld1q_f32(sc + 4 * r);
    }
    uint8x16_t idx = vld1q_u8(kGatherBase);
    const uint8x16_t one = vdupq_n_u8(1);
#pragma clang loop unroll(disable)
    for (int k = 0; k < 16; ++k, out += kSuper, idx = vaddq_u8(idx, one)) {
        float32x4x4_t v;
        for (int r = 0; r < 4; ++r)
            v.val[r] = vmulq_f32(vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl4q_u8(t[r], idx)), 24), s[r]);
        vst1q_f32_x4(out, v);
    }
}

alignas(16) const uint8_t kZeroRow[256] = {};

// Q8_0 group: rows g0 .. g0 + ng - 1 (zero rows after), columns [k0, k1) -> out (panel at k0).
void panel_q8_0(const Mat& W, uint32_t g0, uint32_t ng, uint32_t k0, uint32_t k1, float* out) {
    const uint8_t* rp[kGroup];
    for (uint32_t i = 0; i < kGroup; ++i) rp[i] = i < ng ? W.row(g0 + i) : nullptr;
    for (uint32_t b = k0 / 32; b < k1 / 32; ++b, out += 32 * kSuper) {
        const int8_t* q[kGroup];
        alignas(16) float sc[kGroup];
        for (uint32_t i = 0; i < kGroup; ++i) {
            if (rp[i]) {
                const uint8_t* blk = rp[i] + size_t(b) * 34;
                sc[i] = f16_to_f32(blk);
                q[i] = reinterpret_cast<const int8_t*>(blk + 2);
            } else {
                sc[i] = 0.0f;
                q[i] = reinterpret_cast<const int8_t*>(kZeroRow);
            }
        }
        emit16(q, sc, out);
        for (uint32_t i = 0; i < kGroup; ++i) q[i] += 16;
        emit16(q, sc, out + 16 * kSuper);
    }
}

// Q6_K group (same contract). Per super-block: rows unpacked to int8 (q - 32) in L1, then 16
// tiles of 16 columns (one scale per row and tile: d * sc, as dec_q6_k_neon).
void panel_q6_k(const Mat& W, uint32_t g0, uint32_t ng, uint32_t k0, uint32_t k1, float* out) {
    alignas(16) int8_t qb[kGroup][256];
    alignas(16) float sf[16][kGroup];  // [tile][row]
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t k32 = vdupq_n_s8(32);
    for (uint32_t sb = k0 / 256; sb < k1 / 256; ++sb, out += 256 * kSuper) {
        for (uint32_t i = 0; i < kGroup; ++i) {
            if (i >= ng) {
                std::memset(qb[i], 0, 256);
                for (int j = 0; j < 16; ++j) sf[j][i] = 0.0f;
                continue;
            }
            const uint8_t* row = W.row(g0 + i) + size_t(sb) * 210;
            const uint8_t* ql = row;
            const uint8_t* qh = row + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(row + 192);
            const float d = f16_to_f32(row + 208);
            for (int j = 0; j < 16; ++j) sf[j][i] = d * float(sc[j]);
            for (int h = 0; h < 2; ++h) {
                const uint8x16_t l0 = vld1q_u8(ql + 64 * h), l1 = vld1q_u8(ql + 64 * h + 16);
                const uint8x16_t l2 = vld1q_u8(ql + 64 * h + 32), l3 = vld1q_u8(ql + 64 * h + 48);
                const uint8x16_t h0 = vld1q_u8(qh + 32 * h), h1 = vld1q_u8(qh + 32 * h + 16);
                auto mk = [&](uint8x16_t lo, uint8x16_t hi2) { return vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(lo, hi2, 4)), k32); };
                int8_t* o = qb[i] + 128 * h;
                vst1q_s8(o + 0, mk(l0, vandq_u8(h0, m3)));
                vst1q_s8(o + 16, mk(l1, vandq_u8(h1, m3)));
                vst1q_s8(o + 32, mk(l2, vandq_u8(vshrq_n_u8(h0, 2), m3)));
                vst1q_s8(o + 48, mk(l3, vandq_u8(vshrq_n_u8(h1, 2), m3)));
                vst1q_s8(o + 64, mk(vshrq_n_u8(l0, 4), vandq_u8(vshrq_n_u8(h0, 4), m3)));
                vst1q_s8(o + 80, mk(vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(h1, 4), m3)));
                vst1q_s8(o + 96, mk(vshrq_n_u8(l2, 4), vshrq_n_u8(h0, 6)));
                vst1q_s8(o + 112, mk(vshrq_n_u8(l3, 4), vshrq_n_u8(h1, 6)));
            }
        }
        for (int j = 0; j < 16; ++j) {
            const int8_t* q[kGroup];
            for (uint32_t i = 0; i < kGroup; ++i) q[i] = qb[i] + 16 * j;
            emit16(q, sf[j], out + size_t(16 * j) * kSuper);
        }
    }
}

// Panel P[(k - k0) * 64 + i] = W[s0 + i][k] for i < nr, k in [k0, k1); 0 (or -0) for
// nr <= i < 16 * ceil(nr / 16). k0, k1: multiples of 256 or K.
void build_panel(const Mat& W, uint32_t s0, uint32_t nr, uint32_t k0, uint32_t k1, float* panel, Scratch& s) {
    if (W.type == GType::Q8_0 || W.type == GType::Q6_K) {
        for (uint32_t g = 0; g * kGroup < nr; ++g) {
            const uint32_t ng = std::min(kGroup, nr - g * kGroup);
            if (W.type == GType::Q8_0) panel_q8_0(W, s0 + g * kGroup, ng, k0, k1, panel + kGroup * g);
            else panel_q6_k(W, s0 + g * kGroup, ng, k0, k1, panel + kGroup * g);
        }
        return;
    }
    s.grow(s.piece, kGroup * kPieceCols);
    float* piece = s.piece.data();
    for (uint32_t g = 0; g * kGroup < nr; ++g) {
        const uint32_t g0 = s0 + g * kGroup, ng = std::min(kGroup, nr - g * kGroup);
        if (ng < kGroup) std::memset(piece + ng * kPieceCols, 0, (kGroup - ng) * kPieceCols * sizeof(float));
        for (uint32_t c0 = k0; c0 < k1; c0 += kPieceCols) {
            const uint32_t kb = std::min(kPieceCols, k1 - c0);
            const float* rp[kGroup];
            if (W.type == GType::F32) {
                for (uint32_t i = 0; i < kGroup; ++i)
                    rp[i] = i < ng ? reinterpret_cast<const float*>(W.row(g0 + i)) + c0 : piece + i * kPieceCols;
            } else {
                for (uint32_t i = 0; i < ng; ++i) decode_row_range(W, g0 + i, c0, kb, piece + i * kPieceCols);
                for (uint32_t i = 0; i < kGroup; ++i) rp[i] = piece + i * kPieceCols;
            }
            float* out = panel + size_t(c0 - k0) * kSuper + kGroup * g;
            uint32_t k = 0;
            for (; k + 4 <= kb; k += 4) {
                for (uint32_t q = 0; q < 4; ++q) {
                    float32x4_t a[4], c[4];
                    for (int r = 0; r < 4; ++r) a[r] = vld1q_f32(rp[4 * q + r] + k);
                    transpose4(a, c);
                    for (int j = 0; j < 4; ++j) vst1q_f32(out + (k + j) * kSuper + 4 * q, c[j]);
                }
            }
            for (; k < kb; ++k)
                for (uint32_t i = 0; i < kGroup; ++i) out[k * kSuper + i] = rp[i][k];
        }
    }
}

#if Q4_HAVE_SME

// N consecutive 16-float vectors at p (N <= 4; unused results duplicate loaded ones). Exact:
// never reads past p + 16 N.
// (always_inline and ZA-preserving: a non-inlined call from the ZA loops would need a lazy ZA
// save per call.)
template <int N>
__attribute__((always_inline)) inline svfloat32x4_t load_n(const float* p) __arm_streaming __arm_preserves("za") {
    const svbool_t pg = svptrue_b32();
    if constexpr (N == 4) {
        return svld1_f32_x4(svptrue_c32(), p);
    } else if constexpr (N == 3) {
        const svfloat32x2_t v = svld1_f32_x2(svptrue_c32(), p);
        const svfloat32_t w = svld1_f32(pg, p + 32);
        return svcreate4(svget2(v, 0), svget2(v, 1), w, w);
    } else if constexpr (N == 2) {
        const svfloat32x2_t v = svld1_f32_x2(svptrue_c32(), p);
        return svcreate4(svget2(v, 0), svget2(v, 1), svget2(v, 0), svget2(v, 1));
    } else {
        const svfloat32_t v = svld1_f32(pg, p);
        return svcreate4(v, v, v, v);
    }
}

// One K-chunk: ZA tile (rg * BT + bt) accumulates weight rows of group rg (x) vectors of tile bt.
// w: weights at (k0, first group), row stride ws; x: activations at (k0, first tile), stride xs.
// (The activations have 64 floats of slack, so their 3-tile case loads 4.)
template <int RG, int BT>
__attribute__((always_inline)) inline void mopa_chunk(const float* w, size_t ws, const float* x, size_t xs, uint32_t kc) __arm_streaming __arm_inout("za") {
    static_assert(RG * BT <= 4 && RG >= 1 && BT >= 1);
    const svbool_t pg = svptrue_b32();
    for (uint32_t k = 0; k < kc; ++k, w += ws, x += xs) {
        const svfloat32x4_t wv = load_n<RG>(w);
        const svfloat32x4_t xv = load_n<BT == 3 ? 4 : BT>(x);
        svmopa_za32_f32_m(0, pg, pg, svget4(wv, 0), svget4(xv, 0));
        if constexpr (RG * BT > 1) svmopa_za32_f32_m(1, pg, pg, svget4(wv, 1 / BT), svget4(xv, 1 % BT));
        if constexpr (RG * BT > 2) svmopa_za32_f32_m(2, pg, pg, svget4(wv, 2 / BT), svget4(xv, 2 % BT));
        if constexpr (RG * BT > 3) svmopa_za32_f32_m(3, pg, pg, svget4(wv, 3 / BT), svget4(xv, 3 % BT));
    }
}

// Tile T -> partials of row group g0 + T / BT, vector tile t0 + T % BT: vertical slice j (vector
// j of the tile, its 16 row outputs) at 16 j; 4 slices per read, one 4-register store.
template <int T, int BT>
__attribute__((always_inline)) inline void store_tile(float* P, uint32_t g0, uint32_t t0) __arm_streaming __arm_inout("za") {
    float* d = P + (g0 + T / BT) * 1024 + (t0 + T % BT) * 256;
    for (uint32_t j = 0; j < 16; j += 4) svst1_f32_x4(svptrue_c32(), d + 16 * j, svread_ver_za32_f32_vg4(T, j));
}

template <int RG, int BT>
__attribute__((always_inline)) inline void run_cfg(const float* w, size_t ws, const float* x, size_t xs, uint32_t kc, float* P, uint32_t g0, uint32_t t0)
    __arm_streaming __arm_inout("za") {
    svzero_za();
    mopa_chunk<RG, BT>(w + kGroup * g0, ws, x + kGroup * t0, xs, kc);
    store_tile<0, BT>(P, g0, t0);
    if constexpr (RG * BT > 1) store_tile<1, BT>(P, g0, t0);
    if constexpr (RG * BT > 2) store_tile<2, BT>(P, g0, t0);
    if constexpr (RG * BT > 3) store_tile<3, BT>(P, g0, t0);
}

// Partials of ngroups (<= 4) row groups of weights w (stride ws) against nt (<= 4) 16-vector
// tiles of x, for the chunks of a segment of kseg columns: P[(ch * 4 + g) * 1024 + t * 256 + 16 j + i].
__arm_locally_streaming __arm_new("za") void sme_block(const float* w, size_t ws, uint32_t ngroups, const float* x, size_t xs, uint32_t kseg,
                                                       uint32_t C, uint32_t nt, float* P) {
    for (uint32_t k0 = 0; k0 < kseg; k0 += C, P += kPartChunk) {
        const uint32_t kc = std::min(C, kseg - k0);
        const float* wk = w + size_t(k0) * ws;
        const float* xk = x + size_t(k0) * xs;
        if (nt >= 3) {
            for (uint32_t g = 0; g < ngroups; ++g) {
                if (nt == 4) run_cfg<1, 4>(wk, ws, xk, xs, kc, P, g, 0);
                else run_cfg<1, 3>(wk, ws, xk, xs, kc, P, g, 0);
            }
        } else if (nt == 2) {
            uint32_t g = 0;
            for (; g + 2 <= ngroups; g += 2) run_cfg<2, 2>(wk, ws, xk, xs, kc, P, g, 0);
            if (g < ngroups) run_cfg<1, 2>(wk, ws, xk, xs, kc, P, g, 0);
        } else {
            switch (ngroups) {
                case 4: run_cfg<4, 1>(wk, ws, xk, xs, kc, P, 0, 0); break;
                case 3: run_cfg<3, 1>(wk, ws, xk, xs, kc, P, 0, 0); break;
                case 2: run_cfg<2, 1>(wk, ws, xk, xs, kc, P, 0, 0); break;
                default: run_cfg<1, 1>(wk, ws, xk, xs, kc, P, 0, 0); break;
            }
        }
    }
}

#endif  // Q4_HAVE_SME

// Adds the nch chunk partials of one block (layout of sme_block) to the double accumulators of
// its rows [s0, s0 + 16 ngroups) and vectors b0 + rel (rel < nvec). first: the accumulators
// start at 0 (A is not read); last: rows [r0, r1) are written to Y as float (A is not written).
// A: 4096 doubles in the partial layout.
void fold(const float* P, uint32_t nch, uint32_t ngroups, uint32_t nvec, double* A, bool first, bool last, uint32_t s0, uint32_t r0,
          uint32_t r1, uint32_t b0, float* Y, size_t ys) {
    for (uint32_t g = 0; g < ngroups; ++g) {
        const uint32_t gs = s0 + g * kGroup;
        const uint32_t i0 = r0 > gs ? r0 - gs : 0, i1 = std::min(kGroup, r1 - gs);
        for (uint32_t rel = 0; rel < nvec; ++rel) {
            const size_t off = g * 1024 + (rel / 16) * 256 + 16 * (rel % 16);
            const float* p = P + off;
            double* a = A + off;
            float64x2_t acc[8];
            if (first) {
                for (int q = 0; q < 8; ++q) acc[q] = vdupq_n_f64(0.0);
            } else {
                for (int q = 0; q < 8; ++q) acc[q] = vld1q_f64(a + 2 * q);
            }
            for (uint32_t ch = 0; ch < nch; ++ch, p += kPartChunk) {
                for (int q = 0; q < 4; ++q) {
                    const float32x4_t v = vld1q_f32(p + 4 * q);
                    acc[2 * q] = vaddq_f64(acc[2 * q], vcvt_f64_f32(vget_low_f32(v)));
                    acc[2 * q + 1] = vaddq_f64(acc[2 * q + 1], vcvt_high_f64_f32(v));
                }
            }
            if (!last) {
                for (int q = 0; q < 8; ++q) vst1q_f64(a + 2 * q, acc[q]);
                continue;
            }
            float out[16];
            for (int q = 0; q < 4; ++q) vst1q_f32(out + 4 * q, vcvt_high_f32_f64(vcvt_f32_f64(acc[2 * q]), acc[2 * q + 1]));
            float* y = Y + size_t(b0 + rel) * ys + gs;
            if (i0 == 0 && i1 == kGroup) std::memcpy(y, out, sizeof out);
            else std::memcpy(y + i0, out + i0, (i1 - i0) * sizeof(float));
        }
    }
}

#if Q4_HAVE_SME

// The driver shared by matmat_sme and matmat_sme_t. Weights of rows [s0, s0 + 64) and columns
// [k0, k1) come from src.panel(s0, nr, k0, k1, ws), which returns a pointer to W[s0][k0] in
// k-major layout with row stride ws. Rows: super-groups starting at s_begin (step 64) up to
// r1; outputs [r0, r1) are written.
template <class Src>
void run_sme(Src& src, uint32_t K, const XT& x, float* Y, size_t ys, uint32_t s_begin, uint32_t r0, uint32_t r1, uint32_t v0, uint32_t v1,
             Scratch& s) {
    const uint32_t C = chunk_cols(K), Ks = seg_cols(K), nseg = (K + Ks - 1) / Ks;
    const uint32_t nbp = x.nbp, vend = (v1 + 15) & ~15u;  // padded columns [v0, vend)
    const uint32_t nblk = (vend - v0 + kBlock - 1) / kBlock;
    const uint32_t nsup = (r1 - s_begin + kSuper - 1) / kSuper;
    s.grow(s.part, size_t((Ks + C - 1) / C) * kPartChunk);
    if (nseg > 1 && s.acc.size() < size_t(nsup) * nblk * 4096) s.acc.resize(size_t(nsup) * nblk * 4096);
    for (uint32_t seg = 0; seg < nseg; ++seg) {
        const uint32_t k0 = seg * Ks, k1 = std::min(K, k0 + Ks), nch = (k1 - k0 + C - 1) / C;
        for (uint32_t sg = 0; sg < nsup; ++sg) {
            const uint32_t s0 = s_begin + sg * kSuper, nr = std::min(kSuper, r1 - s0), ngroups = (nr + kGroup - 1) / kGroup;
            size_t ws = 0;
            const float* w = src.panel(s0, nr, k0, k1, ws);
            for (uint32_t blk = 0; blk < nblk; ++blk) {
                const uint32_t b0 = v0 + blk * kBlock, ncols = std::min(kBlock, vend - b0), nvec = std::min(ncols, v1 - b0);
                sme_block(w, ws, ngroups, x.t.data() + size_t(k0) * nbp + b0, nbp, k1 - k0, C, ncols / 16, s.part.data());
                double* A = nseg > 1 ? s.acc.data() + (size_t(sg) * nblk + blk) * 4096 : nullptr;
                fold(s.part.data(), nch, ngroups, nvec, A, seg == 0, seg == nseg - 1, s0, std::max(r0, s0), r1, b0, Y, ys);
            }
        }
    }
}

#endif  // Q4_HAVE_SME

}  // namespace

bool sme_available() {
    static const bool ok = detect_sme();
    return ok;
}

void xt_begin(XT& x, size_t n_cols, uint32_t nb) {
    x.n = n_cols;
    x.nb = nb;
    x.sme = sme_available();
    x.nbp = x.sme ? (nb + 15) & ~15u : uint32_t(n_cols);
    const size_t need = x.sme ? n_cols * x.nbp + 64 : n_cols * nb;  // slack: 4-vector loads at the tail
    if (x.t.size() < need) x.t.resize(std::max<size_t>(need, 1));
}

namespace {
// Columns [k0, k1) of the vectors row(0) .. row(nb - 1) into the XT.
template <class Row>
void xt_fill(Row&& row, XT& x, size_t k0, size_t k1) {
    if (k1 > x.n || k0 > k1) fatal("xt_range: bad range [%zu, %zu) of %zu", k0, k1, x.n);
    float* t = x.t.data();
    if (!x.sme) {
        for (uint32_t b = 0; b < x.nb; ++b) std::memcpy(t + b * x.n + k0, row(b) + k0, (k1 - k0) * sizeof(float));
        return;
    }
    const size_t nbp = x.nbp;
    const float32x4_t z = vdupq_n_f32(0.0f);
    size_t k = k0;
    for (; k + 4 <= k1; k += 4) {
        for (uint32_t b = 0; b < nbp; b += 4) {
            float32x4_t a[4], c[4];
            for (uint32_t r = 0; r < 4; ++r) a[r] = b + r < x.nb ? vld1q_f32(row(b + r) + k) : z;
            transpose4(a, c);
            for (int j = 0; j < 4; ++j) vst1q_f32(t + (k + j) * nbp + b, c[j]);
        }
    }
    for (; k < k1; ++k)
        for (uint32_t b = 0; b < nbp; ++b) t[k * nbp + b] = b < x.nb ? row(b)[k] : 0.0f;
}
}  // namespace

void xt_range(const float* X, size_t xs, XT& x, size_t k0, size_t k1) {
    xt_fill([X, xs](uint32_t b) { return X + size_t(b) * xs; }, x, k0, k1);
}

void xt_range_rows(const float* const* rows, XT& x, size_t k0, size_t k1) {
    xt_fill([rows](uint32_t b) { return rows[b]; }, x, k0, k1);
}

void matmat_sme(const Mat& W, const XT& x, float* Y, size_t ys, uint32_t r0, uint32_t r1) {
    matmat_sme(W, x, Y, ys, r0, r1, 0, x.nb);
}

void matmat_sme(const Mat& W, const XT& x, float* Y, size_t ys, uint32_t r0, uint32_t r1, uint32_t v0, uint32_t v1) {
    if (x.n != W.cols) fatal("matmat_sme: XT has %zu columns, matrix %u", x.n, W.cols);
    v1 = std::min(v1, x.nb);
    if (v0 % 16) fatal("matmat_sme: vector range start %u is not a multiple of 16", v0);
    if (r0 >= r1 || v0 >= v1) return;
    if (!x.sme) {
        matmat(W, x.t.data() + size_t(v0) * x.n, x.n, Y + size_t(v0) * ys, ys, v1 - v0, r0, r1);
        return;
    }
#if Q4_HAVE_SME
    thread_local Scratch s;
    struct Src {
        const Mat& W;
        Scratch& s;
        const float* panel(uint32_t s0, uint32_t nr, uint32_t k0, uint32_t k1, size_t& ws) {
            s.grow(s.panel, size_t(k1 - k0) * kSuper + kSuper);
            build_panel(W, s0, nr, k0, k1, s.panel.data(), s);
            ws = kSuper;
            return s.panel.data();
        }
    } src{W, s};
    run_sme(src, W.cols, x, Y, ys, r0, r0, r1, v0, v1, s);
#endif
}

void matmat_sme_t(const float* Wt, size_t stride, uint32_t rows, const XT& x, float* Y, size_t ys, uint32_t r0, uint32_t r1, uint32_t v0,
                  uint32_t v1) {
    r1 = std::min(r1, rows);
    v1 = std::min(v1, x.nb);
    if (v0 % 16) fatal("matmat_sme_t: vector range start %u is not a multiple of 16", v0);
    if (stride < ((rows + 15) & ~15u)) fatal("matmat_sme_t: stride %zu < %u rows rounded up to 16", stride, rows);
    if (r0 >= r1 || v0 >= v1) return;
    const size_t K = x.n;
    if (!x.sme) {
        // Copy layout: x_b = t + b * K. Double accumulation, 8 rows at a time.
        for (uint32_t b = v0; b < v1; ++b) {
            const float* xb = x.t.data() + size_t(b) * K;
            float* y = Y + size_t(b) * ys;
            uint32_t r = r0;
            for (; r + 8 <= r1; r += 8) {
                float64x2_t a[4] = {vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0)};
                for (size_t k = 0; k < K; ++k) {
                    const float* w = Wt + k * stride + r;
                    const float64x2_t xv = vdupq_n_f64(double(xb[k]));
                    const float32x4_t w0 = vld1q_f32(w), w1 = vld1q_f32(w + 4);
                    a[0] = vfmaq_f64(a[0], vcvt_f64_f32(vget_low_f32(w0)), xv);
                    a[1] = vfmaq_f64(a[1], vcvt_high_f64_f32(w0), xv);
                    a[2] = vfmaq_f64(a[2], vcvt_f64_f32(vget_low_f32(w1)), xv);
                    a[3] = vfmaq_f64(a[3], vcvt_high_f64_f32(w1), xv);
                }
                vst1q_f32(y + r, vcvt_high_f32_f64(vcvt_f32_f64(a[0]), a[1]));
                vst1q_f32(y + r + 4, vcvt_high_f32_f64(vcvt_f32_f64(a[2]), a[3]));
            }
            for (; r < r1; ++r) {
                double a = 0.0;
                for (size_t k = 0; k < K; ++k) a += double(Wt[k * stride + r]) * double(xb[k]);
                y[r] = float(a);
            }
        }
        return;
    }
#if Q4_HAVE_SME
    if (K == 0 || K > UINT32_MAX) fatal("matmat_sme_t: bad K %zu", K);
    thread_local Scratch s;
    struct Src {
        const float* Wt;
        size_t stride;
        const float* panel(uint32_t s0, uint32_t, uint32_t k0, uint32_t, size_t& ws) {
            ws = stride;
            return Wt + size_t(k0) * stride + s0;
        }
    } src{Wt, stride};
    run_sme(src, uint32_t(K), x, Y, ys, r0 & ~15u, r0, r1, v0, v1, s);
#endif
}

void matmat_sme_multi(ThreadPool& tp, const MatMatSmeJob* jobs, int n_jobs) {
    // Work ~ rows * K * batch; tasks of whole 16-row groups (64-row panels when large enough),
    // ~4 per thread. Jobs with too few row groups for that are also split by vectors (blocks of
    // 64), at the price of decoding their panels once per vector range.
    auto padded = [](const XT& x) { return uint64_t((x.nb + 15) & ~15u); };
    uint64_t total = 0;
    for (int i = 0; i < n_jobs; ++i) total += uint64_t(jobs[i].W.rows) * jobs[i].W.cols * padded(*jobs[i].x);
    if (total == 0) return;
    const uint64_t n_target = uint64_t(tp.size()) * 4;
    const uint64_t target = std::max<uint64_t>(1, total / n_target);
    struct Task { int job; uint32_t r0, r1, v0, v1; };
    thread_local std::vector<Task> tasks;
    tasks.clear();
    for (int i = 0; i < n_jobs; ++i) {
        const Mat& W = jobs[i].W;
        const XT& x = *jobs[i].x;
        if (W.rows == 0 || x.nb == 0) continue;
        const uint64_t per_group = uint64_t(kGroup) * W.cols * padded(x);
        uint32_t groups = uint32_t(std::max<uint64_t>(1, target / per_group));
        if (groups >= 4) groups &= ~3u;  // whole 64-row panels
        const uint32_t rpt = groups * kGroup;
        const uint32_t row_tasks = (W.rows + rpt - 1) / rpt;
        // Vector split: enough pieces for this job's share of the tasks, each >= 64 vectors.
        const uint64_t share = std::max<uint64_t>(1, uint64_t(W.rows) * W.cols * padded(x) / target);
        uint32_t vparts = 1;
        if (row_tasks < share) vparts = uint32_t(std::min<uint64_t>((share + row_tasks - 1) / row_tasks, (x.nb + 63) / 64));
        const uint32_t vpt = (((x.nb + vparts - 1) / vparts) + 63) & ~63u;
        for (uint32_t v = 0; v < x.nb; v += vpt)
            for (uint32_t r = 0; r < W.rows; r += rpt)
                tasks.push_back({i, r, std::min(W.rows, r + rpt), v, std::min(x.nb, v + vpt)});
    }
    const Task* tk = tasks.data();
    tp.parallel_for(uint32_t(tasks.size()), [&](uint32_t t, int) {
        const MatMatSmeJob& j = jobs[tk[t].job];
        matmat_sme(j.W, *j.x, j.Y, j.ys, tk[t].r0, tk[t].r1, tk[t].v0, tk[t].v1);
    });
}

void matmat_sme_t_multi(ThreadPool& tp, const MatMatSmeTJob* jobs, int n_jobs) {
    // No panels to rebuild, so vector ranges are as cheap as row ranges: 64-row tasks first,
    // then vector ranges (multiples of 64 when there are enough vectors, else of 16).
    auto work = [](const MatMatSmeTJob& j) { return uint64_t((j.rows + 15) & ~15u) * j.x->n * ((j.x->nb + 15) & ~15u); };
    uint64_t total = 0;
    for (int i = 0; i < n_jobs; ++i) total += jobs[i].x ? work(jobs[i]) : 0;
    if (total == 0) return;
    const uint64_t target = std::max<uint64_t>(1, total / (uint64_t(tp.size()) * 4));
    struct Task { int job; uint32_t r0, r1, v0, v1; };
    thread_local std::vector<Task> tasks;
    tasks.clear();
    for (int i = 0; i < n_jobs; ++i) {
        const MatMatSmeTJob& j = jobs[i];
        if (!j.x || j.rows == 0 || j.x->nb == 0) continue;
        const uint32_t row_tasks = (j.rows + kSuper - 1) / kSuper;
        const uint64_t share = std::max<uint64_t>(1, work(j) / target);
        const uint32_t nbp = (j.x->nb + 15) & ~15u;
        uint32_t vparts = uint32_t(std::min<uint64_t>((share + row_tasks - 1) / row_tasks, nbp / 16));
        const uint32_t unit = nbp / vparts >= kBlock ? kBlock : 16;
        const uint32_t vpt = ((nbp + vparts - 1) / vparts + unit - 1) / unit * unit;
        for (uint32_t v = 0; v < j.x->nb; v += vpt)
            for (uint32_t r = 0; r < j.rows; r += kSuper) tasks.push_back({i, r, std::min(j.rows, r + kSuper), v, std::min(j.x->nb, v + vpt)});
    }
    const Task* tk = tasks.data();
    tp.parallel_for(uint32_t(tasks.size()), [&](uint32_t t, int) {
        const MatMatSmeTJob& j = jobs[tk[t].job];
        matmat_sme_t(j.Wt, j.stride, j.rows, *j.x, j.Y, j.ys, tk[t].r0, tk[t].r1, tk[t].v0, tk[t].v1);
    });
}

}  // namespace q4
