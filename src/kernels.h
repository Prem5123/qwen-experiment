// Numerical kernels: quantized matrix-vector products, row decoding and small vector helpers.
//
// Weights stay in their on-disk GGUF block formats and are decoded on the fly inside the
// kernels. Activations are float32, so results are exact with respect to the quantized weights
// (no activation quantization).
#pragma once

#include "common.h"
#include "gguf.h"
#include "threadpool.h"

namespace q4 {

// A row-major 2-D weight view: `rows` output rows, each `cols` elements long and occupying
// `row_bytes` bytes. `cols` is always a multiple of the type's block size, so every row starts
// on a block boundary.
struct Mat {
    GType type = GType::F32;
    const uint8_t* data = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t row_bytes = 0;
    const uint8_t* row(uint32_t r) const { return data + uint64_t(r) * row_bytes; }
    uint64_t nbytes() const { return uint64_t(rows) * row_bytes; }
};

// View a tensor as a matrix. For a 2-D tensor dim = {cols, rows}. For a 3-D tensor
// dim = {cols, rows, n} the `slice` index selects one of the n stacked matrices.
// Aborts if the type is unsupported or cols is not a multiple of the block size.
Mat mat_from(const Tensor& t, uint64_t slice = 0);

// A sub-range of rows [r0, r0 + nrows) of a matrix.
Mat mat_rows(const Mat& m, uint32_t r0, uint32_t nrows);

// y[r] = sum_c W[r][c] * x[c]   for r in [r0, r1).   x has W.cols elements; y is indexed by
// absolute row. Single-threaded; safe to call concurrently on disjoint row ranges.
void matvec(const Mat& W, const float* x, float* y, uint32_t r0, uint32_t r1);

// Dequantize one row into out[0 .. cols).
void decode_row(const Mat& W, uint32_t r, float* out);

// Dequantize columns [k0, k0 + n) of row r into out[0 .. n). k0 and n must be multiples of the
// type's block size (n may end at W.cols). Same values as decode_row.
void decode_row_range(const Mat& W, uint32_t r, uint32_t k0, uint32_t n, float* out);

// One matrix-vector product to be executed as part of a batch.
struct MatVecJob {
    Mat W;
    const float* x = nullptr;
    float* y = nullptr;  // W.rows outputs
};

// Runs all jobs in a single parallel region, splitting rows into chunks of roughly equal byte
// size so every thread streams a similar amount of weight data. Jobs must not alias outputs.
void matvec_multi(ThreadPool& tp, const MatVecJob* jobs, int n_jobs);

inline void matvec_mt(ThreadPool& tp, const Mat& W, const float* x, float* y) {
    MatVecJob j{W, x, y};
    matvec_multi(tp, &j, 1);
}

// ---- batched products: several activation vectors against the same weights -----------------
// Y[b * ys + r] = sum_c W[r][c] * X[b * xs + c]   for b in [0, nb), r in [r0, r1).
// X holds nb vectors of W.cols floats spaced xs floats apart; Y holds nb output vectors spaced
// ys floats apart (indexed by absolute row). With nb == 1 this is exactly matvec.
void matmat(const Mat& W, const float* X, size_t xs, float* Y, size_t ys, uint32_t nb, uint32_t r0, uint32_t r1);

struct MatMatJob {
    Mat W;
    const float* X = nullptr;
    size_t xs = 0;
    float* Y = nullptr;
    size_t ys = 0;
    uint32_t nb = 0;
};

// Runs all jobs in one parallel region (rows of every job are chunked across threads).
void matmat_multi(ThreadPool& tp, const MatMatJob* jobs, int n_jobs);

// ---- batched products on the SME outer-product unit (src/kernels_sme.cpp) ----------------
// Same semantics as matmat (Y[b * ys + r] = sum_c W[r][c] * X[b * xs + c]) for any weight type
// matmat accepts; float32 products accumulated by FMOPA in K-chunks of 32..128 columns, the
// chunk partials summed in double, so the error is at float32 round-off level. Results are
// deterministic and independent of how rows are split across calls or threads (any r0/r1;
// multiples of 16 are most efficient, since every call works on 16-row groups from r0).
//
// The activations are first transposed into an XT (shared by all matrices with the same input):
//   xt_begin(x, n_cols, nb);                      one thread
//   xt_range(X, xs, x, k0, k1);                   columns [k0, k1) of all nb vectors; any k0/k1;
//                                                 disjoint ranges may run concurrently
//   matmat_sme(W, x, Y, ys, r0, r1);              any number of concurrent calls on disjoint rows
// Without SME (sme_available() false) XT keeps a plain copy of X and matmat_sme runs matmat on
// it, so callers need no separate path. Scratch is per thread and only grows; no allocation in
// steady state.
bool sme_available();  // compiled with SME2 and the CPU has it (512-bit streaming vectors)

struct XT {
    size_t n = 0;       // columns (W.cols)
    uint32_t nb = 0;    // vectors
    uint32_t nbp = 0;   // row stride of t: nb rounded up to 16 (SME layout) or n (copy layout)
    bool sme = false;   // layout: t[k * nbp + b] (zero-padded) if true, else t[b * n + k]
    FBuf t;             // capacity grows as needed
};
void xt_begin(XT& out, size_t n_cols, uint32_t nb);
void xt_range(const float* X, size_t xs, XT& out, size_t k0, size_t k1);
// Same, with the nb vectors given by pointer (rows[b] is vector b): no gathered copy is needed.
void xt_range_rows(const float* const* rows, XT& out, size_t k0, size_t k1);
void matmat_sme(const Mat& W, const XT& x, float* Y, size_t ys, uint32_t r0, uint32_t r1);
// Same for vectors [v0, v1) only (v0 a multiple of 16; v1 is clamped to nb). Lets a planner
// split matrices with few rows across vectors too; results are identical to the full call.
void matmat_sme(const Mat& W, const XT& x, float* Y, size_t ys, uint32_t r0, uint32_t r1, uint32_t v0, uint32_t v1);

// Weights already float32 and transposed, read in place (no decode, no panel):
//   Wt[k * stride + i] = W[i][k] for i < rows, k < K = x.n; Wt[k * stride + i] must be readable
//   for i < rows rounded up to 16 (values there are ignored, NaN included).
//   Y[b * ys + r] = sum_k Wt[k * stride + r] * x_b[k] for r in [r0, r1), b in [v0, v1).
// Same accumulation scheme, determinism (any row / vector split) and fallback as matmat_sme;
// v0 a multiple of 16, v1 clamped to nb. Rows are processed in 16-row groups aligned to
// multiples of 16, so splits at multiples of 64 rows are the most efficient.
void matmat_sme_t(const float* Wt, size_t stride, uint32_t rows, const XT& x, float* Y, size_t ys, uint32_t r0, uint32_t r1, uint32_t v0,
                  uint32_t v1);

struct MatMatSmeJob {
    Mat W;
    const XT* x = nullptr;
    float* Y = nullptr;
    size_t ys = 0;
};
// All jobs in one parallel region, rows split into 16-row-aligned, work-balanced tasks.
void matmat_sme_multi(ThreadPool& tp, const MatMatSmeJob* jobs, int n_jobs);

struct MatMatSmeTJob {
    const float* Wt = nullptr;  // as matmat_sme_t: Wt[k * stride + i], K = x->n
    size_t stride = 0;
    uint32_t rows = 0;
    const XT* x = nullptr;
    float* Y = nullptr;
    size_t ys = 0;
};
// All jobs (e.g. one per attention head) in one parallel region: tasks of 64 rows x vector
// ranges (multiples of 16), ~4 per thread. Results identical to single calls.
void matmat_sme_t_multi(ThreadPool& tp, const MatMatSmeTJob* jobs, int n_jobs);

// ---- fixed-point activations (integer kernels) ------------------------------------------
// A fixed-point copy of an activation vector, per 32-element sub-block k:
//   planes = 3 (default, 24 bits):  x[i] ~= s * (65536 * p2[i] + 256 * p1[i] + p0[i]),
//                                   |65536 p2 + 256 p1 + p0| <= 2^23 - 1; p0, p1 are the low
//                                   bytes (unsigned 0..255), p2 the signed top byte
//   planes = 2 (16 bits):           x[i] ~= s * (256 * p1[i] + p0[i]),  |256 p1 + p0| <= 32639,
//                                   p1 in [-127, 127], p0 in [-128, 127]
// with s = s32[i / 32] = sblk[i / 256] * m, sblk = block max / (VMAX * 32) and m in 1..32 the
// smallest integer multiplier whose range covers the 32-element sub-block (so a few large
// entries only coarsen their own sub-block). Each element is rounded to a multiple of s
// (in double for 3 planes): error <= s / 2, i.e. <= 2^-24 (3 planes) / 1.5e-5 (2 planes) of
// the sub-block max, up to the factor m granularity. With 3 planes the kernels combine the
// plane dot products exactly in integers and accumulate in double, so the only error is this
// rounding (comparable to the float32 path's own round-off).
// Internal (kernel-specific) arrays: bias* are -32 x sub-block sums (the Q6_K weight offset);
// with 3 planes bias1 holds that of the folded value 256 p1 + p0.
// If x contains NaN/inf, or every |x| < 2^-60 (but not all zero), `exact` is set and the
// kernels compute the exact float32 matvec from the stored copy `xf` instead.
// Storage only grows, so a QAct reused across calls does not allocate in steady state.
struct QAct {
    size_t n = 0;
    int planes = 3;
    bool exact = false;
    std::vector<float> xf;                     // copy of x (exact fallback, unsupported types)
    std::vector<int8_t> p0, p1, p2;            // n each (p2 only with 3 planes)
    std::vector<int32_t> bias0, bias1, bias2;  // n/16: -32 * (sum of the plane over 16 elements)
    std::vector<float> sblk;                   // n/256 base scales
    std::vector<float> bmax;                   // n/256 block max |x| (inf if NaN/inf present)
    std::vector<float> s32;                    // n/32 steps sblk * m (float)
    std::vector<double> s32d;                  // n/32 steps (exact, 3 planes)
    std::vector<int16_t> m16;                  // n/16 multipliers m (pairs equal)
};

// One-call form. n must be a multiple of 256; planes is 2 or 3.
void quantize_act(const float* x, size_t n, QAct& out, int planes = 3);

// Split form, e.g. to quantize a long vector from several threads inside a parallel region:
// begin (one thread), then quantize_act_range over disjoint ranges [i0, i1) (multiples of 256;
// may run concurrently; x is the start of the whole vector), then end (one thread, after all
// ranges) to decide the exact fallback. Same result as quantize_act.
void quantize_act_begin(QAct& out, size_t n, int planes = 3);
void quantize_act_range(const float* x, QAct& out, size_t i0, size_t i1);
void quantize_act_end(QAct& out);

// True for weight types with an integer kernel (Q6_K, Q8_0). Other types are accepted by
// matvec_q too but run the exact float path on x.xf.
bool matvec_q_supported(GType t);

// y[r] = W[r] . x for r in [r0, r1) using the fixed-point activations (same contract as
// matvec; x.n must equal W.cols). Results do not depend on how rows are split across calls.
void matvec_q(const Mat& W, const QAct& x, float* y, uint32_t r0, uint32_t r1);

struct MatVecQJob {
    Mat W;
    const QAct* x = nullptr;
    float* y = nullptr;
};
void matvec_q_multi(ThreadPool& tp, const MatVecQJob* jobs, int n_jobs);  // like matvec_multi

// Batched fixed-point products (several quantized activation vectors against the same weights):
// Y[b * ys + r] = W[r] . X[b]  for b in [0, nb), r in [r0, r1); every X[b].n == W.cols.
// For each vector the result is bit-identical to matvec_q(W, X[b], Y + b * ys, r0, r1).
void matmat_q(const Mat& W, const QAct* X, float* Y, size_t ys, uint32_t nb, uint32_t r0, uint32_t r1);

struct MatMatQJob {
    Mat W;
    const QAct* X = nullptr;  // nb activation vectors
    float* Y = nullptr;
    size_t ys = 0;
    uint32_t nb = 0;
};
void matmat_q_multi(ThreadPool& tp, const MatMatQJob* jobs, int n_jobs);  // like matmat_multi

// ---- small float32 vector helpers (NEON) -------------------------------------------------
float vdot(const float* a, const float* b, size_t n);
float vsumsq(const float* a, size_t n);
void vaxpy(float* y, float a, const float* x, size_t n);            // y += a * x
void vscale(float* y, float a, size_t n);                           // y *= a
void vmul(float* y, const float* a, const float* b, size_t n);      // y = a * b (elementwise)
void vadd(float* y, const float* x, size_t n);                      // y += x
// RMS norm with gain: y = x * rsqrt(mean(x^2) + eps) * gamma (gamma may be nullptr -> 1).
void rmsnorm(float* y, const float* x, const float* gamma, size_t n, float eps);
void vsilu(float* y, const float* x, size_t n);      // y = x * sigmoid(x)
void vsigmoid(float* y, const float* x, size_t n);   // y = 1 / (1 + exp(-x))
float sigmoidf(float x);
float softplusf(float x);                             // log(1 + exp(x)), numerically stable

}  // namespace q4
