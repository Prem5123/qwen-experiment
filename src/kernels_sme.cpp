// Batched products on the SME outer-product unit (see kernels.h, "batched products on the SME").
//
// Work split: per super-group of up to 64 rows of W, NEON code decodes the rows (256-column
// pieces, staying in L1) and transposes them into a panel P[k][64] (16-row groups side by
// side). A streaming function then runs, for every 64-vector block of the transposed,
// zero-padded activations and every K-chunk, FMOPA loops over 4 ZA tiles arranged as
//   1 row group x 4 vector tiles (blocks of 48..64 vectors), 2 x 2 (32 vectors) or 4 x 1 (16),
// so every k step needs only 5 (or 4) vector loads for 4 FMOPA whatever the batch width, and
// stores the chunk's tiles with vertical slices (one slice = one vector's 16 row outputs). Back
// in normal mode, NEON sums the chunk partials in double and writes Y. Everything except the
// FMOPA loops and the tile stores runs outside streaming mode.
//
// Accuracy: plain float32 accumulation over all K (one FMOPA chain per output) has an error of
// ~2e-8 RMS / 1e-7 max of |w||x|; chunks of C columns summed in double reduce it to
// ~2.4e-8 * sqrt(C / K) RMS. C = 128 for K >= 1024, 64 for K >= 512, else 32 (each chunk costs
// 16 slice stores per tile, ~12% of the FMOPA work at C = 128).
//
// Determinism: every output is computed by the same sequence of operations (its own row, fixed
// chunks, fixed double summation order), independent of the row range, the group it lands in,
// the batch slab and the thread.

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
constexpr uint64_t kSlabBytes = 2u << 20;    // activation bytes per batch slab (L2 resident)
constexpr uint32_t kPartChunk = 4 * 4 * 256; // partial floats per (block, chunk): 4 groups x 4 tiles

uint32_t chunk_cols(uint32_t K) { return K >= 1024 ? 128 : K >= 512 ? 64 : 32; }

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
    FBuf panel;   // K x 64 (+ slack for 4-vector loads)
    FBuf piece;   // 16 x kPieceCols
    FBuf part;    // chunk partials of one panel and slab
    void grow(FBuf& b, size_t n) {
        if (b.size() < n) b.resize(n);
    }
};

// 4x4 transpose of rows a[0..3] (4 floats each); c[j] = column j.
inline void transpose4(const float32x4_t a[4], float32x4_t c[4]) {
    const float32x4_t t0 = vtrn1q_f32(a[0], a[1]), t1 = vtrn2q_f32(a[0], a[1]);
    const float32x4_t t2 = vtrn1q_f32(a[2], a[3]), t3 = vtrn2q_f32(a[2], a[3]);
    c[0] = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    c[1] = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    c[2] = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    c[3] = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

// Panel P[k * 64 + i] = W[s0 + i][k] for i < nr, 0 for nr <= i < 16 * ceil(nr / 16).
void build_panel(const Mat& W, uint32_t s0, uint32_t nr, float* panel, Scratch& s) {
    const uint32_t K = W.cols;
    s.grow(s.piece, kGroup * kPieceCols);
    float* piece = s.piece.data();
    for (uint32_t g = 0; g * kGroup < nr; ++g) {
        const uint32_t g0 = s0 + g * kGroup, ng = std::min(kGroup, nr - g * kGroup);
        if (ng < kGroup) std::memset(piece + ng * kPieceCols, 0, (kGroup - ng) * kPieceCols * sizeof(float));
        for (uint32_t k0 = 0; k0 < K; k0 += kPieceCols) {
            const uint32_t kb = std::min(kPieceCols, K - k0);
            const float* rp[kGroup];
            if (W.type == GType::F32) {
                for (uint32_t i = 0; i < kGroup; ++i)
                    rp[i] = i < ng ? reinterpret_cast<const float*>(W.row(g0 + i)) + k0 : piece + i * kPieceCols;
            } else {
                for (uint32_t i = 0; i < ng; ++i) decode_row_range(W, g0 + i, k0, kb, piece + i * kPieceCols);
                for (uint32_t i = 0; i < kGroup; ++i) rp[i] = piece + i * kPieceCols;
            }
            float* out = panel + size_t(k0) * kSuper + kGroup * g;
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

// Up to 4 consecutive 16-float vectors at p (only the first n are used).
// (always_inline and ZA-preserving: a non-inlined call from the ZA loops would need a lazy ZA
// save per call.)
template <int N>
__attribute__((always_inline)) inline svfloat32x4_t load_n(const float* p) __arm_streaming __arm_preserves("za") {
    const svbool_t pg = svptrue_b32();
    if constexpr (N >= 3) {
        return svld1_f32_x4(svptrue_c32(), p);
    } else if constexpr (N == 2) {
        const svfloat32x2_t v = svld1_f32_x2(svptrue_c32(), p);
        return svcreate4(svget2(v, 0), svget2(v, 1), svget2(v, 0), svget2(v, 1));
    } else {
        const svfloat32_t v = svld1_f32(pg, p);
        return svcreate4(v, v, v, v);
    }
}

// One K-chunk: ZA tile (rg * BT + bt) accumulates panel rows of group rg (x) vectors of tile bt.
// w: panel at (k0, first group), x: activations at (k0, first tile).
template <int RG, int BT>
__attribute__((always_inline)) inline void mopa_chunk(const float* w, const float* x, size_t xs, uint32_t kc) __arm_streaming __arm_inout("za") {
    static_assert(RG * BT <= 4 && RG >= 1 && BT >= 1);
    const svbool_t pg = svptrue_b32();
    for (uint32_t k = 0; k < kc; ++k, w += kSuper, x += xs) {
        const svfloat32x4_t wv = load_n<RG>(w);
        const svfloat32x4_t xv = load_n<BT>(x);
        svmopa_za32_f32_m(0, pg, pg, svget4(wv, 0), svget4(xv, 0));
        if constexpr (RG * BT > 1) svmopa_za32_f32_m(1, pg, pg, svget4(wv, 1 / BT), svget4(xv, 1 % BT));
        if constexpr (RG * BT > 2) svmopa_za32_f32_m(2, pg, pg, svget4(wv, 2 / BT), svget4(xv, 2 % BT));
        if constexpr (RG * BT > 3) svmopa_za32_f32_m(3, pg, pg, svget4(wv, 3 / BT), svget4(xv, 3 % BT));
    }
}

// Tile T -> partials of row group g0 + T / BT, vector tile t0 + T % BT; vertical slice j (vector
// j of the tile, its 16 row outputs) at 16 j. P: partials of this (block, chunk).
template <int T, int BT>
__attribute__((always_inline)) inline void store_tile(float* P, uint32_t g0, uint32_t t0) __arm_streaming __arm_inout("za") {
    const svbool_t pg = svptrue_b32();
    float* d = P + (g0 + T / BT) * 1024 + (t0 + T % BT) * 256;
    for (uint32_t j = 0; j < 16; ++j) svst1_ver_za32(T, j, pg, d + 16 * j);
}

template <int RG, int BT>
__attribute__((always_inline)) inline void run_cfg(const float* w, const float* x, size_t xs, uint32_t kc, float* P, uint32_t g0, uint32_t t0)
    __arm_streaming __arm_inout("za") {
    svzero_za();
    mopa_chunk<RG, BT>(w + kGroup * g0, x + kGroup * t0, xs, kc);
    store_tile<0, BT>(P, g0, t0);
    if constexpr (RG * BT > 1) store_tile<1, BT>(P, g0, t0);
    if constexpr (RG * BT > 2) store_tile<2, BT>(P, g0, t0);
    if constexpr (RG * BT > 3) store_tile<3, BT>(P, g0, t0);
}

// Partials of a panel (ngroups row groups) against vectors [0, ncols) of x (ncols a multiple of
// 16): P[((blk * nch + ch) * 4 + g) * 1024 + t * 256 + 16 j + i].
__arm_locally_streaming __arm_new("za") void sme_panel(const float* panel, uint32_t ngroups, const float* x, size_t xs,
                                                       uint32_t K, uint32_t C, uint32_t ncols, float* P) {
    for (uint32_t c0 = 0; c0 < ncols; c0 += kBlock, x += kBlock) {
        const uint32_t nt = std::min(kBlock, ncols - c0) / 16;
        for (uint32_t k0 = 0; k0 < K; k0 += C, P += kPartChunk) {
            const uint32_t kc = std::min(C, K - k0);
            const float* w = panel + size_t(k0) * kSuper;
            const float* xk = x + size_t(k0) * xs;
            if (nt >= 3) {
                for (uint32_t g = 0; g < ngroups; ++g) {
                    if (nt == 4) run_cfg<1, 4>(w, xk, xs, kc, P, g, 0);
                    else run_cfg<1, 3>(w, xk, xs, kc, P, g, 0);
                }
            } else if (nt == 2) {
                uint32_t g = 0;
                for (; g + 2 <= ngroups; g += 2) run_cfg<2, 2>(w, xk, xs, kc, P, g, 0);
                if (g < ngroups) run_cfg<1, 2>(w, xk, xs, kc, P, g, 0);
            } else {
                switch (ngroups) {
                    case 4: run_cfg<4, 1>(w, xk, xs, kc, P, 0, 0); break;
                    case 3: run_cfg<3, 1>(w, xk, xs, kc, P, 0, 0); break;
                    case 2: run_cfg<2, 1>(w, xk, xs, kc, P, 0, 0); break;
                    default: run_cfg<1, 1>(w, xk, xs, kc, P, 0, 0); break;
                }
            }
        }
    }
}

#endif  // Q4_HAVE_SME

// Y[b][s0 + i] (i < nr) = sum over chunks of the partials (double), for vectors b0 + rel,
// rel < nvec, of the slab.
void combine(const float* P, uint32_t nch, uint32_t b0, uint32_t nvec, uint32_t s0, uint32_t nr, float* Y, size_t ys) {
    for (uint32_t g = 0; g * kGroup < nr; ++g) {
        const uint32_t ng = std::min(kGroup, nr - g * kGroup);
        for (uint32_t rel = 0; rel < nvec; ++rel) {
            const float* p = P + (size_t(rel / kBlock) * nch * 4 + g) * 1024 + ((rel % kBlock) / 16) * 256 + 16 * (rel % 16);
            float64x2_t acc[8];
            for (int q = 0; q < 8; ++q) acc[q] = vdupq_n_f64(0.0);
            for (uint32_t ch = 0; ch < nch; ++ch, p += kPartChunk) {
                for (int q = 0; q < 4; ++q) {
                    const float32x4_t v = vld1q_f32(p + 4 * q);
                    acc[2 * q] = vaddq_f64(acc[2 * q], vcvt_f64_f32(vget_low_f32(v)));
                    acc[2 * q + 1] = vaddq_f64(acc[2 * q + 1], vcvt_high_f64_f32(v));
                }
            }
            float out[16];
            for (int q = 0; q < 4; ++q) vst1q_f32(out + 4 * q, vcvt_high_f32_f64(vcvt_f32_f64(acc[2 * q]), acc[2 * q + 1]));
            float* y = Y + size_t(b0 + rel) * ys + s0 + g * kGroup;
            if (ng == kGroup) std::memcpy(y, out, sizeof out);
            else std::memcpy(y, out, ng * sizeof(float));
        }
    }
}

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
    const uint32_t K = W.cols, C = chunk_cols(K), nch = (K + C - 1) / C;
    const uint32_t nbp = x.nbp, vend = (v1 + 15) & ~15u;  // padded columns [v0, vend)
    uint32_t slab = vend - v0;
    if (uint64_t(K) * slab * 4 > kSlabBytes)
        slab = std::min<uint32_t>(slab, std::max<uint32_t>(kBlock, uint32_t(kSlabBytes / (uint64_t(K) * 4)) / kBlock * kBlock));
    s.grow(s.panel, size_t(K) * kSuper + kSuper);
    s.grow(s.part, size_t((slab + kBlock - 1) / kBlock) * nch * kPartChunk);
    for (uint32_t s0 = r0; s0 < r1; s0 += kSuper) {
        const uint32_t nr = std::min(kSuper, r1 - s0);
        build_panel(W, s0, nr, s.panel.data(), s);  // once per 64 rows, reused by every slab
        for (uint32_t b0 = v0; b0 < vend; b0 += slab) {
            const uint32_t ncols = std::min(slab, vend - b0);
            const uint32_t nvec = std::min(ncols, v1 - b0);
            sme_panel(s.panel.data(), (nr + kGroup - 1) / kGroup, x.t.data() + b0, nbp, K, C, ncols, s.part.data());
            combine(s.part.data(), nch, b0, nvec, s0, nr, Y, ys);
        }
    }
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

}  // namespace q4
