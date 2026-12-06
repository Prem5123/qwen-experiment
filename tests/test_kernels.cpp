// Correctness tests for src/kernels.cpp and src/threadpool.cpp.
//
// Reference data is produced by tools/gen_kernel_vectors.py with the `gguf` Python package as an
// independent decoder. Run from the repository root (paths are relative):
//   build/tests/test_kernels [MODEL.gguf]
// Exit code 0 means every check passed.

#include "kernels.h"

#include <atomic>
#include <map>
#include <algorithm>
#include <cmath>
#include <random>
#include <thread>

using namespace q4;

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                     \
    do {                                                     \
        if (!(cond)) {                                       \
            ++g_failures;                                    \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                        \
            std::printf("\n");                               \
        }                                                    \
    } while (0)

const char* kDataDir = "tests/data";
const char* kDefaultModel = "models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf";

std::vector<uint8_t> read_file(const std::string& path) {
    std::vector<uint8_t> v;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return v;
    std::fseek(f, 0, SEEK_END);
    v.resize(size_t(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
    std::fclose(f);
    return v;
}

uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

uint64_t row_bytes_of(GType t, uint32_t cols) {
    uint32_t e, b;
    gtype_block(t, e, b);
    return uint64_t(cols) / e * b;
}

// ---- (a) synthetic blocks: decode_row bit-exact vs the Python reference -------------------------

void test_synthetic_decode() {
    const GType types[] = {GType::F32, GType::F16, GType::BF16, GType::Q8_0, GType::Q6_K, GType::Q4_0,
                           GType::Q4_1, GType::Q5_0, GType::Q5_1, GType::Q4_K, GType::Q5_K, GType::IQ4_NL};
    for (GType t : types) {
        const std::string path = std::string(kDataDir) + "/synth_" + gtype_name(t) + ".bin";
        const std::vector<uint8_t> f = read_file(path);
        if (f.size() < 20) {
            CHECK(false, "missing %s (run tools/gen_kernel_vectors.py)", path.c_str());
            continue;
        }
        uint32_t type;
        uint64_t nbytes, nelem;
        std::memcpy(&type, f.data(), 4);
        std::memcpy(&nbytes, f.data() + 4, 8);
        std::memcpy(&nelem, f.data() + 12, 8);
        CHECK(type == uint32_t(t) && f.size() == 20 + nbytes + 4 * nelem, "%s: bad file", path.c_str());
        if (type != uint32_t(t)) continue;
        uint32_t epb, bpb;
        gtype_block(t, epb, bpb);
        // One block per row exercises row addressing; float types use a single long row.
        Mat W;
        W.type = t;
        W.data = f.data() + 20;
        W.cols = epb == 1 ? uint32_t(nelem) : epb;
        W.rows = uint32_t(nelem / W.cols);
        W.row_bytes = row_bytes_of(t, W.cols);
        const float* expect = reinterpret_cast<const float*>(f.data() + 20 + nbytes);
        std::vector<float> out(W.cols);
        uint64_t mism = 0, nan_mism = 0;
        for (uint32_t r = 0; r < W.rows; ++r) {
            decode_row(W, r, out.data());
            for (uint32_t i = 0; i < W.cols; ++i) {
                const float e = expect[uint64_t(r) * W.cols + i];
                if (fbits(out[i]) == fbits(e)) continue;
                if (std::isnan(e) && std::isnan(out[i])) ++nan_mism;
                else if (mism++ < 3)
                    std::printf("  %s row %u col %u: got %08x expect %08x\n", gtype_name(t), r, i,
                                fbits(out[i]), fbits(e));
            }
        }
        CHECK(mism == 0, "%s: %llu decoded values differ from the reference", gtype_name(t),
              (unsigned long long)mism);
        std::printf("decode %-6s %8llu values bit-exact%s\n", gtype_name(t), (unsigned long long)nelem,
                    nan_mism ? " (NaN payloads differ)" : "");
        CHECK(nan_mism == 0, "%s: %llu NaN payload mismatches", gtype_name(t), (unsigned long long)nan_mism);
    }
}

// ---- (b) matvec vs scalar reference on random data -----------------------------------------------

// Random but finite blocks: random payload bytes, scale fields replaced by moderate f16 values.
std::vector<uint8_t> random_matrix(GType t, uint32_t rows, uint32_t cols, std::mt19937& rng) {
    uint32_t epb, bpb;
    gtype_block(t, epb, bpb);
    const uint64_t rb = row_bytes_of(t, cols);
    std::vector<uint8_t> m(rows * rb + 16);
    for (auto& b : m) b = uint8_t(rng());
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    auto put_f16 = [&](uint8_t* p, float v) {
        const __fp16 h = __fp16(v);
        std::memcpy(p, &h, 2);
    };
    std::vector<int> scale_offs;
    switch (t) {
        case GType::Q4_0: case GType::Q5_0: case GType::Q8_0: case GType::IQ4_NL: scale_offs = {0}; break;
        case GType::Q4_1: case GType::Q5_1: case GType::Q4_K: case GType::Q5_K: scale_offs = {0, 2}; break;
        case GType::Q6_K: scale_offs = {208}; break;
        default: break;
    }
    const uint64_t nblocks = rows * rb / bpb;
    if (t == GType::F32) {
        for (uint64_t i = 0; i < uint64_t(rows) * cols; ++i) {
            const float v = u(rng);
            std::memcpy(m.data() + 4 * i, &v, 4);
        }
    } else if (t == GType::F16) {
        for (uint64_t i = 0; i < uint64_t(rows) * cols; ++i) put_f16(m.data() + 2 * i, u(rng));
    } else if (t == GType::BF16) {
        for (uint64_t i = 0; i < uint64_t(rows) * cols; ++i) {
            const float v = u(rng);
            const uint16_t h = uint16_t(fbits(v) >> 16);
            std::memcpy(m.data() + 2 * i, &h, 2);
        }
    } else {
        for (uint64_t b = 0; b < nblocks; ++b)
            for (int off : scale_offs) put_f16(m.data() + b * bpb + off, u(rng) * 0.05f);
    }
    return m;
}

struct RefResult {
    double y;
    double abs_sum;  // sum |w * x|, the natural scale of float summation error
};

RefResult ref_dot(const Mat& W, uint32_t r, const float* x) {
    std::vector<float> w(W.cols);
    decode_row(W, r, w.data());
    RefResult res{0, 0};
    for (uint32_t i = 0; i < W.cols; ++i) {
        res.y += double(w[i]) * x[i];
        res.abs_sum += std::fabs(double(w[i]) * x[i]);
    }
    return res;
}

void test_matvec_random() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const GType types[] = {GType::Q8_0, GType::Q6_K, GType::F32, GType::F16, GType::BF16, GType::Q4_0,
                           GType::Q4_1, GType::Q5_0, GType::Q5_1, GType::Q4_K, GType::Q5_K, GType::IQ4_NL};
    const uint32_t col_opts[] = {1, 4, 7, 32, 128, 256, 512, 768, 2048, 4096, 12288};
    const uint32_t row_opts[] = {1, 3, 4, 5, 8, 13};
    ThreadPool tp(5);
    for (GType t : types) {
        uint32_t epb, bpb;
        gtype_block(t, epb, bpb);
        double worst = 0;
        int cases = 0;
        for (uint32_t cols : col_opts) {
            if (cols % epb) continue;
            for (uint32_t rows : row_opts) {
                std::vector<uint8_t> buf = random_matrix(t, rows, cols, rng);
                Mat W;
                W.type = t;
                W.data = buf.data();
                W.rows = rows;
                W.cols = cols;
                W.row_bytes = row_bytes_of(t, cols);
                std::vector<float> x(cols);
                for (auto& v : x) v = nd(rng);
                // Full range, a sub-range (checks that rows outside [r0, r1) are untouched), and
                // the threaded path must all agree with the reference.
                std::vector<float> y(rows, NAN), ys(rows + 2, -7.0f), ym(rows, NAN);
                matvec(W, x.data(), y.data(), 0, rows);
                const uint32_t r0 = rows / 3, r1 = rows - rows / 4;
                matvec(W, x.data(), ys.data() + 1, r0, r1);
                matvec_mt(tp, W, x.data(), ym.data());
                for (uint32_t r = 0; r < rows; ++r) {
                    const RefResult ref = ref_dot(W, r, x.data());
                    const double err = std::fabs(y[r] - ref.y) / std::max(ref.abs_sum, 1e-30);
                    worst = std::max(worst, err);
                    CHECK(err <= 2e-6, "%s %ux%u row %u: matvec %.9g ref %.9g (rel %.3g)", gtype_name(t), rows,
                          cols, r, y[r], ref.y, err);
                    CHECK(ym[r] == y[r], "%s %ux%u row %u: matvec_mt %.9g != matvec %.9g", gtype_name(t), rows,
                          cols, r, ym[r], y[r]);
                    const bool inside = r >= r0 && r < r1;
                    CHECK(inside ? ys[r + 1] == y[r] : ys[r + 1] == -7.0f, "%s %ux%u: sub-range row %u wrong",
                          gtype_name(t), rows, cols, r);
                }
                CHECK(ys[0] == -7.0f && ys[rows + 1] == -7.0f, "%s: matvec wrote outside y", gtype_name(t));
                ++cases;
            }
        }
        std::printf("matvec %-6s %3d shapes, max error %.2e of sum|w*x|\n", gtype_name(t), cases, worst);
    }
}

// matvec_multi with several jobs of different types/sizes and many thread counts must reproduce
// single-threaded matvec bit for bit (each row is computed by exactly one kernel call).
void test_matvec_multi() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    struct Spec { GType t; uint32_t rows, cols; };
    const Spec specs[] = {{GType::Q8_0, 1000, 2048}, {GType::Q6_K, 512, 2048}, {GType::Q6_K, 2048, 512},
                          {GType::Q8_0, 8192, 256},  {GType::BF16, 64, 2048},  {GType::Q8_0, 3, 128},
                          {GType::F32, 33, 4},       {GType::Q4_K, 100, 1024}};
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<std::vector<float>> xs, ys, refs;
    std::vector<MatVecJob> jobs;
    for (const Spec& s : specs) {
        bufs.push_back(random_matrix(s.t, s.rows, s.cols, rng));
        xs.emplace_back(s.cols);
        for (auto& v : xs.back()) v = nd(rng);
        ys.emplace_back(s.rows);
        refs.emplace_back(s.rows);
    }
    for (size_t i = 0; i < std::size(specs); ++i) {
        MatVecJob j;
        j.W.type = specs[i].t;
        j.W.data = bufs[i].data();
        j.W.rows = specs[i].rows;
        j.W.cols = specs[i].cols;
        j.W.row_bytes = row_bytes_of(specs[i].t, specs[i].cols);
        j.x = xs[i].data();
        j.y = ys[i].data();
        jobs.push_back(j);
        matvec(j.W, j.x, refs[i].data(), 0, j.W.rows);
    }
    for (int nt : {1, 2, 3, 7, 12, 18}) {
        ThreadPool tp(nt);
        for (int rep = 0; rep < 20; ++rep) {
            for (auto& y : ys) std::fill(y.begin(), y.end(), NAN);
            const int n = 1 + rep % int(jobs.size());
            matvec_multi(tp, jobs.data(), n);
            for (int i = 0; i < n; ++i)
                CHECK(std::memcmp(ys[i].data(), refs[i].data(), ys[i].size() * 4) == 0,
                      "matvec_multi threads=%d job %d differs", nt, i);
        }
    }
    std::printf("matvec_multi: %zu mixed jobs, threads 1..18, identical to matvec\n", jobs.size());
}

// ---- fixed-point activations (matvec_q) --------------------------------------------------------------

Mat make_mat(GType t, const std::vector<uint8_t>& buf, uint32_t rows, uint32_t cols) {
    Mat W;
    W.type = t;
    W.data = buf.data();
    W.rows = rows;
    W.cols = cols;
    W.row_bytes = row_bytes_of(t, cols);
    return W;
}

// Activation distributions for the accuracy study.
enum class Dist { Gauss, Heavy, Sparse, Uniform, Tiny };
const char* dist_name(Dist d) {
    switch (d) {
        case Dist::Gauss: return "gaussian";
        case Dist::Heavy: return "heavy-tail (1% x50)";
        case Dist::Sparse: return "zeros/denormals/0-blocks";
        case Dist::Uniform: return "constant |x| (max ints)";
        default: return "tiny (exact fallback)";
    }
}

void fill_act(std::vector<float>& x, Dist d, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng);
    if (d == Dist::Heavy) {
        for (auto& v : x)
            if (u(rng) < 0.01f) v *= 50.0f;
    } else if (d == Dist::Sparse) {
        for (size_t i = 0; i < x.size(); ++i) {
            const float r = u(rng);
            if (r < 0.2f) x[i] = 0.0f;
            else if (r < 0.25f) x[i] = (r < 0.225f ? 1e-40f : -3e-39f);  // denormals
            else if (r < 0.27f) x[i] = -0.0f;
        }
        // whole zero blocks and a block of only denormals / only tiny normals
        const size_t nblk = x.size() / 256;
        for (size_t i = 0; i < 256; ++i) x[i] = 0.0f;
        if (nblk > 2)
            for (size_t i = 0; i < 256; ++i) x[256 + i] = (i % 3 ? 2e-40f : -1e-35f);
        if (nblk > 3)
            for (size_t i = 0; i < 32; ++i) x[3 * 256 + 64 + i] = 0.0f;
    } else if (d == Dist::Uniform) {
        for (auto& v : x) v = v < 0 ? -1.5f : 1.5f;
    } else if (d == Dist::Tiny) {
        for (auto& v : x) v *= 1e-25f;
    }
}

struct ErrStats {
    double max = 0, sumsq = 0, max_float = 0, sumsq_float = 0;
    uint64_t n = 0;
    void add(double r, double rf) {
        max = std::max(max, r);
        max_float = std::max(max_float, rf);
        sumsq += r * r;
        sumsq_float += rf * rf;
        ++n;
    }
    double rms() const { return n ? std::sqrt(sumsq / double(n)) : 0.0; }
    double rms_float() const { return n ? std::sqrt(sumsq_float / double(n)) : 0.0; }
};

// Error of matvec_q rows [0, rows) relative to ||w_r|| * ||x||, against a double-precision dot
// of the decoded weights. Also records the float32 matvec's error on the same scale.
void accumulate_q_errors(const Mat& W, const float* x, const QAct& qa, ErrStats& st, uint32_t row_step = 1) {
    std::vector<float> yq(W.rows), yf(W.rows), w(W.cols);
    matvec_q(W, qa, yq.data(), 0, W.rows);
    matvec(W, x, yf.data(), 0, W.rows);
    double xn = 0;
    for (uint32_t c = 0; c < W.cols; ++c) xn += double(x[c]) * x[c];
    xn = std::sqrt(xn);
    for (uint32_t r = 0; r < W.rows; r += row_step) {
        decode_row(W, r, w.data());
        double ref = 0, wn = 0;
        for (uint32_t c = 0; c < W.cols; ++c) {
            ref += double(w[c]) * x[c];
            wn += double(w[c]) * w[c];
        }
        const double scale = std::sqrt(wn) * xn;
        if (scale == 0) {
            CHECK(yq[r] == 0.0f, "matvec_q: zero row/vector gave %g", yq[r]);
            continue;
        }
        CHECK(std::isfinite(yq[r]), "matvec_q non-finite result row %u", r);
        st.add(std::fabs(yq[r] - ref) / scale, std::fabs(yf[r] - ref) / scale);
    }
}

// Accuracy limits (fractions of |w||x|): 2 planes ~16-bit activations; 3 planes must be at the
// level of the float32 path's own round-off (~2e-8 max).
double q_max_limit(int planes) { return planes == 3 ? 8e-8 : 2e-5; }
double q_rms_limit(int planes) { return planes == 3 ? 1.5e-8 : 4e-6; }

void test_matvec_q_synthetic() {
    std::mt19937 rng(99);
    QAct qa;
    for (int planes : {3, 2})
    for (GType t : {GType::Q6_K, GType::Q8_0}) {
        for (Dist d : {Dist::Gauss, Dist::Heavy, Dist::Sparse, Dist::Uniform}) {
            ErrStats st;
            for (uint32_t cols : {256u, 512u, 2048u, 4096u}) {
                const uint32_t rows = 37;
                std::vector<uint8_t> buf = random_matrix(t, rows, cols, rng);
                const Mat W = make_mat(t, buf, rows, cols);
                std::vector<float> x(cols);
                fill_act(x, d, rng);
                quantize_act(x.data(), cols, qa, planes);
                CHECK(!qa.exact, "quantize_act unexpectedly fell back to the exact path (%s)", dist_name(d));
                accumulate_q_errors(W, x.data(), qa, st);
            }
            std::printf("matvec_q %dp %-5s synthetic %-26s max %.2e rms %.2e of |w||x|  (float32 path max %.1e rms %.1e)\n",
                        planes, gtype_name(t), dist_name(d), st.max, st.rms(), st.max_float, st.rms_float());
            CHECK(st.max <= q_max_limit(planes) && st.rms() <= q_rms_limit(planes),
                  "matvec_q %dp %s synthetic %s: error ratio max %.3g rms %.3g", planes, gtype_name(t), dist_name(d),
                  st.max, st.rms());
        }
    }
    // Worst-case integer magnitudes: every weight at the extreme code, every scale -128, all
    // activations at full scale (so every sub-block uses the largest exponent). Must not overflow.
    for (GType t : {GType::Q6_K, GType::Q8_0}) {
        const uint32_t cols = 2048, rows = 4;
        std::vector<uint8_t> buf(rows * row_bytes_of(t, cols), 0);
        const uint32_t bpb = t == GType::Q6_K ? 210 : 34;
        const __fp16 one = 1.0f;
        for (size_t b = 0; b < buf.size() / bpb; ++b) {
            uint8_t* p = buf.data() + b * bpb;
            if (t == GType::Q6_K) {
                std::memset(p, (b & 1) ? 0x00 : 0xFF, 192);  // q = 0 (-32) or q = 63 (+31)
                std::memset(p + 192, 0x80, 16);              // scales -128
                std::memcpy(p + 208, &one, 2);
            } else {
                std::memcpy(p, &one, 2);
                std::memset(p + 2, (b & 1) ? 0x80 : 0x7F, 32);  // -128 / +127
            }
        }
        const Mat W = make_mat(t, buf, rows, cols);
        for (int planes : {2, 3})
        for (float sign : {1.0f, -1.0f}) {
            std::vector<float> x(cols);
            for (uint32_t c = 0; c < cols; ++c) x[c] = sign * ((c / 256) & 1 ? -1.0f : 1.0f) * 3.0f;
            quantize_act(x.data(), cols, qa, planes);
            ErrStats st;
            accumulate_q_errors(W, x.data(), qa, st);
            CHECK(st.max <= (planes == 3 ? 1e-7 : 1e-6), "matvec_q %dp %s extreme-magnitude case: error ratio %.3g (overflow?)",
                  planes, gtype_name(t), st.max);
        }
    }
    // Non-finite and tiny inputs take the exact path: results equal matvec bit for bit.
    for (GType t : {GType::Q6_K, GType::Q8_0}) {
        const uint32_t cols = 512, rows = 9;
        std::vector<uint8_t> buf = random_matrix(t, rows, cols, rng);
        const Mat W = make_mat(t, buf, rows, cols);
        for (int kind = 0; kind < 8; ++kind) {
            const int planes = kind < 4 ? 3 : 2;
            std::vector<float> x(cols);
            fill_act(x, Dist::Gauss, rng);
            if (kind % 4 == 0) x[100] = NAN;
            if (kind % 4 == 1) x[511] = INFINITY;
            if (kind % 4 == 2) x[0] = -INFINITY;
            if (kind % 4 == 3) fill_act(x, Dist::Tiny, rng);
            quantize_act(x.data(), cols, qa, planes);
            CHECK(qa.exact, "kind %d: quantize_act should select the exact path", kind);
            std::vector<float> yq(rows), yf(rows);
            matvec_q(W, qa, yq.data(), 0, rows);
            matvec(W, x.data(), yf.data(), 0, rows);
            bool same = true;
            for (uint32_t r = 0; r < rows; ++r) same &= fbits(yq[r]) == fbits(yf[r]) || (std::isnan(yq[r]) && std::isnan(yf[r]));
            CHECK(same, "%s kind %d: exact fallback differs from matvec", gtype_name(t), kind);
        }
        // All-zero vector: integer path, exact zeros.
        for (int planes : {2, 3}) {
            std::vector<float> x(cols, 0.0f), yq(rows, 1.0f);
            quantize_act(x.data(), cols, qa, planes);
            CHECK(!qa.exact, "all-zero vector should use the integer path");
            matvec_q(W, qa, yq.data(), 0, rows);
            bool zero = true;
            for (float v : yq) zero &= v == 0.0f;
            CHECK(zero, "%s: all-zero x gave nonzero output", gtype_name(t));
        }
    }
    // Unsupported types are accepted and computed exactly from the float copy.
    {
        std::vector<uint8_t> buf = random_matrix(GType::BF16, 5, 256, rng);
        const Mat W = make_mat(GType::BF16, buf, 5, 256);
        std::vector<float> x(256), yq(5), yf(5);
        fill_act(x, Dist::Gauss, rng);
        quantize_act(x.data(), 256, qa);
        matvec_q(W, qa, yq.data(), 0, 5);
        matvec(W, x.data(), yf.data(), 0, 5);
        CHECK(std::memcmp(yq.data(), yf.data(), 20) == 0 && !matvec_q_supported(GType::BF16),
              "matvec_q on BF16 should equal matvec");
    }
}

// Row sub-ranges and the threaded driver must reproduce single-call results bit for bit.
void test_matvec_q_multi() {
    std::mt19937 rng(17);
    struct Spec { GType t; uint32_t rows, cols; };
    const Spec specs[] = {{GType::Q6_K, 512, 2048}, {GType::Q6_K, 2048, 512}, {GType::Q8_0, 1001, 2048},
                          {GType::Q8_0, 8192, 256}, {GType::Q6_K, 3, 256},     {GType::Q8_0, 7, 512},
                          {GType::BF16, 64, 512}};
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<QAct> qas(std::size(specs));
    std::vector<std::vector<float>> ys, refs;
    std::vector<MatVecQJob> jobs;
    for (size_t i = 0; i < std::size(specs); ++i) {
        const Spec& s = specs[i];
        bufs.push_back(random_matrix(s.t, s.rows, s.cols, rng));
        std::vector<float> x(s.cols);
        fill_act(x, i % 2 ? Dist::Heavy : Dist::Gauss, rng);
        quantize_act(x.data(), s.cols, qas[i], i % 3 == 2 ? 2 : 3);
        ys.emplace_back(s.rows);
        refs.emplace_back(s.rows);
    }
    for (size_t i = 0; i < std::size(specs); ++i) {
        MatVecQJob j;
        j.W = make_mat(specs[i].t, bufs[i], specs[i].rows, specs[i].cols);
        j.x = &qas[i];
        j.y = ys[i].data();
        jobs.push_back(j);
        matvec_q(j.W, qas[i], refs[i].data(), 0, j.W.rows);
        // Sub-ranges with odd boundaries; rows outside stay untouched.
        std::vector<float> yp(j.W.rows + 2, -7.0f);
        const uint32_t r0 = j.W.rows / 3 + 1, r1 = j.W.rows - j.W.rows / 5;
        for (uint32_t a = r0; a < r1;) {
            const uint32_t b = std::min(r1, a + 1 + uint32_t(rng() % 6));
            matvec_q(j.W, qas[i], yp.data() + 1, a, b);
            a = b;
        }
        bool ok = yp[0] == -7.0f && yp[j.W.rows + 1] == -7.0f;
        for (uint32_t r = 0; r < j.W.rows; ++r)
            ok &= (r >= r0 && r < r1) ? fbits(yp[r + 1]) == fbits(refs[i][r]) : yp[r + 1] == -7.0f;
        CHECK(ok, "matvec_q sub-ranges differ (%s %ux%u)", gtype_name(specs[i].t), specs[i].rows, specs[i].cols);
    }
    for (int nt : {1, 2, 3, 7, 12, 16, 18}) {
        ThreadPool tp(nt);
        for (int rep = 0; rep < 10; ++rep) {
            for (auto& y : ys) std::fill(y.begin(), y.end(), NAN);
            const int n = 1 + rep % int(jobs.size());
            matvec_q_multi(tp, jobs.data(), n);
            for (int i = 0; i < n; ++i)
                CHECK(std::memcmp(ys[i].data(), refs[i].data(), ys[i].size() * 4) == 0,
                      "matvec_q_multi threads=%d job %d differs", nt, i);
        }
    }
    std::printf("matvec_q: sub-ranges and matvec_q_multi (threads 1..18) identical to matvec_q\n");
}

// matmat_q: per vector bit-identical to matvec_q (including exact-fallback vectors mixed in),
// sub-ranges, and matmat_q_multi at several thread counts.
void test_matmat_q() {
    std::mt19937 rng(41);
    struct Spec { GType t; uint32_t rows, cols; };
    const Spec specs[] = {{GType::Q6_K, 37, 2048}, {GType::Q6_K, 130, 512}, {GType::Q8_0, 41, 2048},
                          {GType::Q8_0, 66, 256},  {GType::BF16, 9, 512}};
    int cases = 0;
    for (const Spec& s : specs) {
        std::vector<uint8_t> buf = random_matrix(s.t, s.rows, s.cols, rng);
        const Mat W = make_mat(s.t, buf, s.rows, s.cols);
        for (uint32_t nb : {1u, 2u, 3u, 4u, 5u, 7u, 9u, 16u, 33u, 70u}) {
            std::vector<QAct> qa(nb);
            for (uint32_t b = 0; b < nb; ++b) {
                std::vector<float> x(s.cols);
                fill_act(x, b % 3 == 1 ? Dist::Heavy : Dist::Gauss, rng);
                if (b == 2) x[5] = NAN;  // exact fallback in the middle of a batch
                quantize_act(x.data(), s.cols, qa[b], b % 4 == 3 ? 2 : 3);  // mixed plane counts
            }
            const size_t ys = s.rows + 3;
            std::vector<float> Y(nb * ys, -7.0f), Ym(nb * ys, -7.0f), ref(s.rows);
            const uint32_t r0 = 1 + rng() % 3, r1 = s.rows - rng() % 3;
            matmat_q(W, qa.data(), Y.data(), ys, nb, r0, r1);
            MatMatQJob j{W, qa.data(), Ym.data(), ys, nb};
            ThreadPool tp(1 + nb % 7);
            matmat_q_multi(tp, &j, 1);
            bool ok = true, okm = true;
            for (uint32_t b = 0; b < nb; ++b) {
                matvec_q(W, qa[b], ref.data(), 0, s.rows);
                for (uint32_t r = 0; r < ys; ++r) {
                    const float got = Y[b * ys + r];
                    const bool inside = r >= r0 && r < r1;
                    if (inside) ok &= fbits(got) == fbits(ref[r]) || (std::isnan(got) && std::isnan(ref[r]));
                    else ok &= got == -7.0f;
                    if (r < s.rows) okm &= fbits(Ym[b * ys + r]) == fbits(ref[r]) || (std::isnan(ref[r]) && std::isnan(Ym[b * ys + r]));
                    else okm &= Ym[b * ys + r] == -7.0f;
                }
            }
            CHECK(ok, "matmat_q %s %ux%u nb=%u differs from matvec_q", gtype_name(s.t), s.rows, s.cols, nb);
            CHECK(okm, "matmat_q_multi %s %ux%u nb=%u differs from matvec_q", gtype_name(s.t), s.rows, s.cols, nb);
            ++cases;
        }
    }
    std::printf("matmat_q: %d cases bit-identical to per-vector matvec_q (incl. exact-fallback vectors, mixed planes)\n", cases);
}

bool same_qact(const QAct& a, const QAct& b) {
    if (a.n != b.n || a.planes != b.planes || a.exact != b.exact || a.m16 != b.m16) return false;
    if (std::memcmp(a.xf.data(), b.xf.data(), a.n * 4)) return false;
    if (std::memcmp(a.p0.data(), b.p0.data(), a.n) || std::memcmp(a.p1.data(), b.p1.data(), a.n)) return false;
    if (std::memcmp(a.bias0.data(), b.bias0.data(), a.n / 4) || std::memcmp(a.bias1.data(), b.bias1.data(), a.n / 4)) return false;
    if (std::memcmp(a.sblk.data(), b.sblk.data(), a.n / 64) || std::memcmp(a.s32.data(), b.s32.data(), a.n / 8)) return false;
    if (a.planes == 3 && (std::memcmp(a.p2.data(), b.p2.data(), a.n) || std::memcmp(a.bias2.data(), b.bias2.data(), a.n / 4) ||
                          std::memcmp(a.s32d.data(), b.s32d.data(), a.n / 4)))
        return false;
    return true;
}

// quantize_act_begin / _range / _end over random splits, concurrently from a thread pool, must
// equal the one-call form (including exact-path detection from a single range), and a reused
// QAct switching sizes and plane counts must not keep stale state.
void test_quantize_range() {
    std::mt19937 rng(77);
    ThreadPool tp(6);
    QAct ref, got;
    int cases = 0;
    for (int it = 0; it < 60; ++it) {
        const size_t n = 256 * (1 + rng() % 40);
        const int planes = it % 3 == 2 ? 2 : 3;
        std::vector<float> x(n);
        fill_act(x, Dist(rng() % 4), rng);
        const int kind = it % 6;
        if (kind == 3) x[rng() % n] = NAN;
        if (kind == 4) x[rng() % n] = -INFINITY;
        if (kind == 5) fill_act(x, Dist::Tiny, rng);
        if (kind == 2) std::fill(x.begin(), x.begin() + std::min<size_t>(n, 512), 0.0f);  // zero blocks
        quantize_act(x.data(), n, ref, planes);
        CHECK(ref.exact == (kind >= 3), "quantize_act exact flag wrong (kind %d)", kind);
        std::vector<size_t> cuts = {0, n};
        for (int c = 0; c < int(rng() % 6); ++c) cuts.push_back(256 * (rng() % (n / 256 + 1)));
        std::sort(cuts.begin(), cuts.end());
        quantize_act_begin(got, n, planes);
        tp.parallel_for(uint32_t(cuts.size() - 1), [&](uint32_t t, int) { quantize_act_range(x.data(), got, cuts[t], cuts[t + 1]); });
        quantize_act_end(got);
        CHECK(same_qact(ref, got), "quantize_act ranges differ (n=%zu planes=%d kind %d)", n, planes, kind);
        ++cases;
    }
    std::printf("quantize_act_range: %d split/concurrent cases identical to quantize_act\n", cases);
}

// Accuracy on real expert matrices (all rows of several experts in several layers).
void test_matvec_q_real(const GGUFFile& gf) {
    std::mt19937 rng(23);
    QAct qa;
    const char* kinds[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    for (int planes : {3, 2})
    for (Dist d : {Dist::Gauss, Dist::Heavy, Dist::Sparse}) {
        ErrStats st[2];  // Q6_K, Q8_0
        for (int layer : {0, 13, 27, 39, 40}) {
            for (const char* k : kinds) {
                const Tensor* t = gf.find("blk." + std::to_string(layer) + "." + k);
                if (!t) continue;
                for (int e = 0; e < 3; ++e) {
                    const Mat W = mat_from(*t, rng() % t->dim[2]);
                    if (!matvec_q_supported(W.type)) continue;
                    std::vector<float> x(W.cols);
                    fill_act(x, d, rng);
                    quantize_act(x.data(), W.cols, qa, planes);
                    accumulate_q_errors(W, x.data(), qa, st[W.type == GType::Q8_0]);
                }
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (!st[i].n) continue;
            std::printf("matvec_q %dp %-5s experts   %-26s max %.2e rms %.2e of |w||x|  (float32 path max %.1e rms %.1e, %llu rows)\n",
                        planes, i ? "Q8_0" : "Q6_K", dist_name(d), st[i].max, st[i].rms(), st[i].max_float, st[i].rms_float(),
                        (unsigned long long)st[i].n);
            CHECK(st[i].max <= q_max_limit(planes) && st[i].rms() <= q_rms_limit(planes),
                  "matvec_q %dp real experts %s: error ratio max %.3g rms %.3g", planes, dist_name(d), st[i].max, st[i].rms());
        }
    }
    // Dense Q8_0 matrices (attention / output projections), sampled rows.
    for (const char* name : {"blk.0.attn_qkv_gate.weight", "blk.3.attn_output.weight", "blk.0.hc_attn_up.weight",
                             "blk.0.hc_attn_down_inject.weight"}) {
        const Tensor* t = gf.find(name);
        if (!t) continue;
        const Mat W = mat_from(*t);
        for (int planes : {3, 2}) {
            ErrStats st;
            for (Dist d : {Dist::Gauss, Dist::Heavy}) {
                std::vector<float> x(W.cols);
                fill_act(x, d, rng);
                quantize_act(x.data(), W.cols, qa, planes);
                accumulate_q_errors(W, x.data(), qa, st, 7);
            }
            std::printf("matvec_q %dp %-5s %-33s max %.2e rms %.2e  (float32 path max %.1e rms %.1e)\n", planes,
                        gtype_name(W.type), name, st.max, st.rms(), st.max_float, st.rms_float());
            CHECK(st.max <= q_max_limit(planes) && st.rms() <= q_rms_limit(planes),
                  "matvec_q %dp %s: error ratio max %.3g rms %.3g", planes, name, st.max, st.rms());
        }
    }
}

// ---- batched products (matmat) ------------------------------------------------------------------------

void test_matmat() {
    std::mt19937 rng(31);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    struct Spec { GType t; uint32_t rows, cols; };
    const Spec specs[] = {{GType::Q8_0, 37, 2048}, {GType::Q8_0, 13, 8192}, {GType::Q8_0, 66, 256},
                          {GType::Q6_K, 21, 512},  {GType::Q6_K, 10, 2048}, {GType::F32, 23, 7},
                          {GType::F32, 9, 2048},   {GType::F32, 6, 4100},   {GType::BF16, 19, 2048},
                          {GType::BF16, 5, 13},    {GType::F16, 11, 520},   {GType::Q4_K, 9, 512},
                          {GType::Q5_0, 7, 96}};
    const uint32_t nbs[] = {1, 2, 3, 4, 5, 6, 7, 16, 33, 64};
    double worst = 0;
    int cases = 0;
    ThreadPool tp(6);
    for (const Spec& s : specs) {
        std::vector<uint8_t> buf = random_matrix(s.t, s.rows, s.cols, rng);
        const Mat W = make_mat(s.t, buf, s.rows, s.cols);
        for (uint32_t nb : nbs) {
            const size_t xs = s.cols + 3 + rng() % 5, ys = s.rows + 1 + rng() % 4;
            std::vector<float> X(nb * xs), Y(nb * ys, -7.0f), Ym(nb * ys, -7.0f);
            for (auto& v : X) v = nd(rng);
            // Range not aligned to the 4-row tile.
            const uint32_t r0 = s.rows > 4 ? 1 + rng() % 3 : 0, r1 = s.rows - (s.rows > 6 ? rng() % 3 : 0);
            matmat(W, X.data(), xs, Y.data(), ys, nb, r0, r1);
            MatMatJob j{mat_rows(W, 0, s.rows), X.data(), xs, Ym.data(), ys, nb};
            matmat_multi(tp, &j, 1);
            std::vector<float> yv(s.rows), w(s.cols);
            bool untouched = true, multi_same = true;
            for (uint32_t b = 0; b < nb; ++b) {
                matvec(W, X.data() + b * xs, yv.data(), 0, s.rows);
                for (uint32_t r = 0; r < s.rows; ++r) {
                    const float got = Y[b * ys + r];
                    if (r < r0 || r >= r1) {
                        untouched &= got == -7.0f;
                        continue;
                    }
                    if (nb == 1) {
                        CHECK(fbits(got) == fbits(yv[r]), "matmat nb=1 not bit-identical to matvec");
                        continue;
                    }
                    decode_row(W, r, w.data());
                    double abs_sum = 0;
                    for (uint32_t c = 0; c < s.cols; ++c) abs_sum += std::fabs(double(w[c]) * X[b * xs + c]);
                    const double err = std::fabs(double(got) - yv[r]) / std::max(abs_sum, 1e-30);
                    worst = std::max(worst, err);
                    CHECK(err <= 1e-6, "matmat %s %ux%u nb=%u b=%u row %u: %.9g vs matvec %.9g (rel %.3g)",
                          gtype_name(s.t), s.rows, s.cols, nb, b, r, got, yv[r], err);
                }
                for (uint32_t r = s.rows; r < ys; ++r) untouched &= Y[b * ys + r] == -7.0f && Ym[b * ys + r] == -7.0f;
            }
            // Full-range single-threaded matmat must equal matmat_multi bit for bit.
            std::vector<float> Yf(nb * ys, -7.0f);
            matmat(W, X.data(), xs, Yf.data(), ys, nb, 0, s.rows);
            multi_same = std::memcmp(Yf.data(), Ym.data(), Yf.size() * 4) == 0;
            CHECK(untouched, "matmat %s nb=%u wrote outside its rows", gtype_name(s.t), nb);
            CHECK(multi_same, "matmat_multi %s %ux%u nb=%u differs from matmat", gtype_name(s.t), s.rows, s.cols, nb);
            ++cases;
        }
    }
    // matmat_multi with several jobs and thread counts.
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<std::vector<float>> Xs, Ys, refs;
    std::vector<MatMatJob> jobs;
    const Spec mspecs[] = {{GType::Q8_0, 1000, 2048}, {GType::Q6_K, 512, 2048}, {GType::BF16, 130, 512},
                           {GType::F32, 64, 2048},    {GType::Q8_0, 260, 8192}};
    const uint32_t mnb[] = {2, 5, 16, 3, 33};
    for (size_t i = 0; i < std::size(mspecs); ++i) {
        const Spec& s = mspecs[i];
        bufs.push_back(random_matrix(s.t, s.rows, s.cols, rng));
        Xs.emplace_back(size_t(mnb[i]) * s.cols);
        for (auto& v : Xs.back()) v = nd(rng);
        Ys.emplace_back(size_t(mnb[i]) * s.rows);
        refs.emplace_back(size_t(mnb[i]) * s.rows);
    }
    for (size_t i = 0; i < std::size(mspecs); ++i) {
        MatMatJob j{make_mat(mspecs[i].t, bufs[i], mspecs[i].rows, mspecs[i].cols), Xs[i].data(), mspecs[i].cols,
                    Ys[i].data(), mspecs[i].rows, mnb[i]};
        jobs.push_back(j);
        matmat(j.W, j.X, j.xs, refs[i].data(), j.ys, j.nb, 0, j.W.rows);
    }
    for (int nt : {1, 2, 5, 12, 16, 18}) {
        ThreadPool tpm(nt);
        for (int n = 1; n <= int(jobs.size()); n += 2) {
            for (auto& y : Ys) std::fill(y.begin(), y.end(), NAN);
            matmat_multi(tpm, jobs.data(), n);
            for (int i = 0; i < n; ++i)
                CHECK(std::memcmp(Ys[i].data(), refs[i].data(), Ys[i].size() * 4) == 0,
                      "matmat_multi threads=%d job %d differs from matmat", nt, i);
        }
    }
    std::printf("matmat: %d type/shape/nb cases, max error %.2e of sum|w*x| vs matvec; matmat_multi identical\n", cases,
                worst);
}

// ---- (c) real model tensors ------------------------------------------------------------------------

void test_matmat_sme_real(const GGUFFile& gf);

void test_real(const std::string& model) {
    std::string err;
    auto gf = GGUFFile::open(model, &err);
    if (!gf) {
        CHECK(false, "cannot open model %s: %s", model.c_str(), err.c_str());
        return;
    }
    const std::vector<uint8_t> f = read_file(std::string(kDataDir) + "/real_rows.bin");
    if (f.size() < 4) {
        CHECK(false, "missing tests/data/real_rows.bin (run tools/gen_kernel_vectors.py with the model)");
        return;
    }
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    size_t off = 0;
    auto take = [&](void* dst, size_t n) {
        std::memcpy(dst, f.data() + off, n);
        off += n;
    };
    uint32_t n_entries;
    take(&n_entries, 4);
    for (uint32_t e = 0; e < n_entries; ++e) {
        uint32_t name_len, row, cols;
        uint64_t slice;
        take(&name_len, 4);
        const std::string name(reinterpret_cast<const char*>(f.data() + off), name_len);
        off += name_len;
        take(&slice, 8);
        take(&row, 4);
        take(&cols, 4);
        std::vector<float> expect(cols);
        take(expect.data(), size_t(cols) * 4);
        const Tensor* t = gf->find(name);
        if (!t) {
            CHECK(false, "tensor %s not in model", name.c_str());
            continue;
        }
        const Mat W = mat_from(*t, slice);
        CHECK(W.cols == cols, "%s: cols %u vs %u", name.c_str(), W.cols, cols);
        std::vector<float> got(W.cols);
        decode_row(W, row, got.data());
        uint32_t mism = 0;
        for (uint32_t i = 0; i < cols; ++i) mism += fbits(got[i]) != fbits(expect[i]);
        CHECK(mism == 0, "%s slice %llu row %u: %u values differ from gguf reader", name.c_str(),
              (unsigned long long)slice, row, mism);
        // matvec on the same real row vs reference.
        std::vector<float> x(cols);
        for (auto& v : x) v = nd(rng);
        std::vector<float> yv(W.rows);
        matvec(W, x.data(), yv.data(), row, row + 1);
        const float y = yv[row];
        const RefResult ref = ref_dot(W, row, x.data());
        const double rel = std::fabs(y - ref.y) / std::max(ref.abs_sum, 1e-30);
        CHECK(rel <= 2e-6, "%s row %u: matvec rel err %.3g", name.c_str(), row, rel);
        std::printf("real %-28s %-5s slice %3llu row %5u: decode bit-exact=%s matvec err %.1e\n", name.c_str(),
                    gtype_name(W.type), (unsigned long long)slice, row, mism ? "NO" : "yes", rel);
    }
    // tensor_to_f32 must agree with decode_row on a small tensor.
    if (const Tensor* t = gf->find("blk.0.ssm_conv1d.weight")) {
        const std::vector<float> all = tensor_to_f32(*t);
        const Mat W = mat_from(*t);
        std::vector<float> row(W.cols);
        bool same = all.size() == t->nelem();
        for (uint32_t r = 0; same && r < W.rows; r += 97) {
            decode_row(W, r, row.data());
            same = std::memcmp(row.data(), all.data() + uint64_t(r) * W.cols, W.cols * 4) == 0;
        }
        CHECK(same, "tensor_to_f32 disagrees with decode_row");
    }
    const double t0 = now_sec();
    test_matvec_q_real(*gf);
    std::printf("  [matvec_q real: %.2f s]\n", now_sec() - t0);
    const double t1 = now_sec();
    test_matmat_sme_real(*gf);
    std::printf("  [matmat_sme real: %.2f s]\n", now_sec() - t1);
}

// ---- SME batched products (matmat_sme) -----------------------------------------------------------------

// Max error limit: float32 round-off floor. With K = 256 and heavy-tailed inputs a single term
// can be ~|w||x|, so rounding its chunk partial and the output already costs ~2 x 2^-24 (matmat
// itself reaches 1.5e-7 there); K >= 512 stays below 5e-8.
constexpr double kSmeMax = 8e-8;

void build_xt(XT& x, const std::vector<float>& X, uint32_t K, uint32_t nb) {
    xt_begin(x, K, nb);
    xt_range(X.data(), K, x, 0, K);
}

// Errors of Y rows [0, rows) for all nb vectors relative to |w_r| |x_b|, against a double dot of
// the decoded weights; also the float32 matmat's error on the same outputs.
void sme_errors(const Mat& W, const std::vector<float>& X, uint32_t nb, const float* Y, size_t ys, ErrStats& st,
                uint32_t row_step = 1) {
    const uint32_t K = W.cols;
    std::vector<float> Yf(size_t(nb) * W.rows), w(K);
    matmat(W, X.data(), K, Yf.data(), W.rows, nb, 0, W.rows);
    std::vector<double> xn(nb);
    for (uint32_t b = 0; b < nb; ++b) {
        double s2 = 0;
        for (uint32_t c = 0; c < K; ++c) s2 += double(X[size_t(b) * K + c]) * X[size_t(b) * K + c];
        xn[b] = std::sqrt(s2);
    }
    for (uint32_t r = 0; r < W.rows; r += row_step) {
        decode_row(W, r, w.data());
        double wn = 0;
        for (uint32_t c = 0; c < K; ++c) wn += double(w[c]) * w[c];
        wn = std::sqrt(wn);
        for (uint32_t b = 0; b < nb; ++b) {
            const float* x = X.data() + size_t(b) * K;
            double ref = 0;
            for (uint32_t c = 0; c < K; ++c) ref += double(w[c]) * x[c];
            const double scale = wn * xn[b];
            const float y = Y[size_t(b) * ys + r];
            if (scale == 0) {
                CHECK(y == 0.0f, "matmat_sme: zero row/vector gave %g", y);
                continue;
            }
            CHECK(std::isfinite(y), "matmat_sme non-finite result row %u vector %u", r, b);
            st.add(std::fabs(y - ref) / scale, std::fabs(Yf[size_t(b) * W.rows + r] - ref) / scale);
        }
    }
}



void test_matmat_sme() {
    std::printf("matmat_sme: SME %s\n", sme_available() ? "available" : "NOT available (NEON fallback)");
    std::mt19937 rng(57);
    struct Spec { GType t; uint32_t rows, cols; std::vector<uint32_t> nbs; };
    const std::vector<uint32_t> small = {1, 2, 3, 5, 8, 15, 16, 17, 31, 33, 48, 64, 65, 70};
    const Spec specs[] = {
        {GType::Q8_0, 37, 2048, small},     {GType::Q6_K, 37, 2048, small},   {GType::F32, 37, 2048, small},
        {GType::BF16, 37, 2048, small},     {GType::Q8_0, 260, 8192, {16, 33, 130}},{GType::Q6_K, 70, 512, {1, 8, 24, 256}},
        {GType::Q8_0, 300, 256, {7, 64, 256}}, {GType::F32, 21, 100, {1, 5, 19}}, {GType::BF16, 33, 1000, {3, 40}},
        {GType::Q8_0, 48, 4096, {256}},     {GType::BF16, 20, 2048, {256}},
    };
    std::map<GType, ErrStats> stats;
    int cases = 0;
    XT x;
    for (const Spec& sp : specs) {
        std::vector<uint8_t> buf = random_matrix(sp.t, sp.rows, sp.cols, rng);
        const Mat W = make_mat(sp.t, buf, sp.rows, sp.cols);
        for (uint32_t nb : sp.nbs) {
            const uint32_t K = sp.cols;
            std::vector<float> X(size_t(nb) * K), xv(K);
            for (uint32_t b = 0; b < nb; ++b) {
                const Dist d = Dist((b + cases) % 3);  // gaussian / heavy-tail / zeros+denormals
                fill_act(xv, K < 1024 && d == Dist::Sparse ? Dist::Heavy : d, rng);  // (Sparse assumes n >= 1024)
                std::copy(xv.begin(), xv.end(), X.begin() + size_t(b) * K);
            }
            build_xt(x, X, K, nb);
            const size_t ys = sp.rows + 3;
            std::vector<float> Y(size_t(nb) * ys, -7.0f), Ys(size_t(nb) * ys, -7.0f), Ym(size_t(nb) * ys, -7.0f);
            matmat_sme(W, x, Y.data(), ys, 0, sp.rows);
            bool pad = true;
            for (uint32_t b = 0; b < nb; ++b)
                for (uint32_t r = sp.rows; r < ys; ++r) pad &= Y[size_t(b) * ys + r] == -7.0f;
            CHECK(pad, "matmat_sme wrote outside rows (%s %ux%u nb=%u)", gtype_name(sp.t), sp.rows, sp.cols, nb);
            sme_errors(W, X, nb, Y.data(), ys, stats[sp.t]);
            // Arbitrary row splits (not 16-aligned) and the threaded driver: bit-identical.
            for (uint32_t a = 0; a < sp.rows;) {
                const uint32_t e = std::min(sp.rows, a + 1 + uint32_t(rng() % 40));
                matmat_sme(W, x, Ys.data(), ys, a, e);
                a = e;
            }
            // Vector-range splits (multiples of 16) combined with row splits: identical too.
            std::vector<float> Yv(size_t(nb) * ys, -7.0f);
            for (uint32_t v = 0; v < nb;) {
                const uint32_t ve = std::min(nb, v + 16 * (1 + uint32_t(rng() % 5)));
                const uint32_t rs = uint32_t(rng() % sp.rows);
                matmat_sme(W, x, Yv.data(), ys, 0, rs, v, ve);
                matmat_sme(W, x, Yv.data(), ys, rs, sp.rows, v, ve);
                v = ve;
            }
            CHECK(std::memcmp(Yv.data(), Y.data(), Y.size() * 4) == 0, "matmat_sme vector splits differ (%s %ux%u nb=%u)",
                  gtype_name(sp.t), sp.rows, sp.cols, nb);
            ThreadPool tp(1 + cases % 16);
            MatMatSmeJob j{W, &x, Ym.data(), ys};
            matmat_sme_multi(tp, &j, 1);
            bool same = true, samem = true;
            for (size_t i = 0; i < Y.size(); ++i) {
                same &= fbits(Y[i]) == fbits(Ys[i]);
                samem &= fbits(Y[i]) == fbits(Ym[i]);
            }
            CHECK(same, "matmat_sme row splits differ (%s %ux%u nb=%u)", gtype_name(sp.t), sp.rows, sp.cols, nb);
            CHECK(samem, "matmat_sme_multi differs (%s %ux%u nb=%u threads %d)", gtype_name(sp.t), sp.rows, sp.cols, nb,
                  1 + cases % 16);
            ++cases;
        }
    }
    for (auto& [t, st] : stats) {
        std::printf("matmat_sme %-5s synthetic (gauss/heavy/zero+denormal) max %.2e rms %.2e of |w||x|  (matmat max %.1e rms %.1e, %llu outputs)\n",
                    gtype_name(t), st.max, st.rms(), st.max_float, st.rms_float(), (unsigned long long)st.n);
        CHECK(st.max <= kSmeMax && st.rms() <= 1e-8, "matmat_sme %s: error max %.3g rms %.3g", gtype_name(t), st.max, st.rms());
    }
    // xt_range over random column splits, concurrently: same XT.
    {
        ThreadPool tp(6);
        for (uint32_t K : {100u, 2048u, 515u}) {
            const uint32_t nb = 1 + rng() % 70;
            std::vector<float> X(size_t(nb) * K);
            for (auto& v : X) v = float(int(rng() % 2001) - 1000);
            XT a, b;
            build_xt(a, X, K, nb);
            xt_begin(b, K, nb);
            std::vector<size_t> cuts = {0, K};
            for (int c = 0; c < 5; ++c) cuts.push_back(rng() % (K + 1));
            std::sort(cuts.begin(), cuts.end());
            tp.parallel_for(uint32_t(cuts.size() - 1), [&](uint32_t t, int) { xt_range(X.data(), K, b, cuts[t], cuts[t + 1]); });
            const size_t used = a.sme ? size_t(K) * a.nbp : size_t(K) * nb;
            CHECK(std::memcmp(a.t.data(), b.t.data(), used * 4) == 0, "xt_range splits differ (K=%u nb=%u)", K, nb);
            // the same vectors given by pointer, scattered in a larger array
            std::vector<float> spread(size_t(nb) * 3 * K, -7.0f);
            std::vector<const float*> rows(nb);
            for (uint32_t v = 0; v < nb; ++v) {
                float* dst = spread.data() + size_t((v * 7) % (3 * nb)) * K;  // 7 and 3 nb are coprime unless 7 | nb
                if (nb % 7 == 0) dst = spread.data() + size_t(3 * v + 1) * K;
                std::memcpy(dst, X.data() + size_t(v) * K, K * sizeof(float));
                rows[v] = dst;
            }
            XT r;
            xt_begin(r, K, nb);
            tp.parallel_for(uint32_t(cuts.size() - 1), [&](uint32_t t, int) { xt_range_rows(rows.data(), r, cuts[t], cuts[t + 1]); });
            CHECK(std::memcmp(a.t.data(), r.t.data(), used * 4) == 0, "xt_range_rows differs (K=%u nb=%u)", K, nb);
        }
    }
    // NaN / inf inputs: same classes as matmat (NaN where matmat has NaN, same infinities).
    for (GType t : {GType::Q8_0, GType::Q6_K, GType::F32, GType::BF16}) {
        const uint32_t rows = 20, K = 512, nb = 6;
        std::vector<uint8_t> buf = random_matrix(t, rows, K, rng);
        const Mat W = make_mat(t, buf, rows, K);
        std::vector<float> X(size_t(nb) * K);
        for (auto& v : X) v = float(int(rng() % 2001) - 1000) * 1e-3f;
        X[2 * K + 5] = NAN;
        X[4 * K + 7] = INFINITY;
        X[5 * K + 9] = -INFINITY;
        X[5 * K + 300] = INFINITY;
        build_xt(x, X, K, nb);
        std::vector<float> Y(size_t(nb) * rows), Yf(size_t(nb) * rows);
        matmat_sme(W, x, Y.data(), rows, 0, rows);
        matmat(W, X.data(), K, Yf.data(), rows, nb, 0, rows);
        bool ok = true;
        for (size_t i = 0; i < Y.size(); ++i) {
            ok &= std::isnan(Y[i]) == std::isnan(Yf[i]);
            if (std::isinf(Yf[i])) ok &= Y[i] == Yf[i];
            if (std::isfinite(Yf[i])) ok &= std::isfinite(Y[i]);
        }
        CHECK(ok, "matmat_sme %s: NaN/inf behaviour differs from matmat", gtype_name(t));
    }
    // NEON fallback layout (what sme_available() == false selects): equals matmat bit for bit.
    {
        std::vector<uint8_t> buf = random_matrix(GType::Q8_0, 40, 512, rng);
        const Mat W = make_mat(GType::Q8_0, buf, 40, 512);
        const uint32_t nb = 9, K = 512;
        std::vector<float> X(size_t(nb) * K);
        for (auto& v : X) v = float(int(rng() % 2001) - 1000) * 1e-3f;
        XT f;
        xt_begin(f, K, nb);
        f.sme = false;
        f.nbp = K;
        xt_range(X.data(), K, f, 0, K);
        std::vector<float> Y(size_t(nb) * 40), Yf(size_t(nb) * 40);
        matmat_sme(W, f, Y.data(), 40, 3, 37);
        matmat(W, X.data(), K, Yf.data(), 40, nb, 3, 37);
        bool ok = true;
        for (uint32_t b = 0; b < nb; ++b)
            for (uint32_t r = 3; r < 37; ++r) ok &= fbits(Y[b * 40 + r]) == fbits(Yf[b * 40 + r]);
        CHECK(ok, "matmat_sme NEON fallback differs from matmat");
    }
    // The fused decode-transpose panels (Q8_0, Q6_K) hold exactly the decoded values: same
    // results as an F32 matrix of the decoded rows (several K segments for K = 8192).
    for (GType t : {GType::Q8_0, GType::Q6_K}) {
        for (auto [rows, K, nb] : {std::tuple<uint32_t, uint32_t, uint32_t>{37, 2048, 33}, {70, 8192, 20}, {5, 256, 64}}) {
            std::vector<uint8_t> buf = random_matrix(t, rows, K, rng);
            const Mat W = make_mat(t, buf, rows, K);
            std::vector<float> dec(size_t(rows) * K);
            for (uint32_t r = 0; r < rows; ++r) decode_row(W, r, dec.data() + size_t(r) * K);
            Mat F{GType::F32, reinterpret_cast<const uint8_t*>(dec.data()), rows, K, uint64_t(K) * 4};
            std::vector<float> X(size_t(nb) * K);
            std::normal_distribution<float> nd;
            for (auto& v : X) v = nd(rng);
            build_xt(x, X, K, nb);
            std::vector<float> Y(size_t(nb) * rows), Yf(size_t(nb) * rows);
            matmat_sme(W, x, Y.data(), rows, 0, rows);
            matmat_sme(F, x, Yf.data(), rows, 0, rows);
            CHECK(std::memcmp(Y.data(), Yf.data(), Y.size() * 4) == 0, "matmat_sme %s %ux%u: panel differs from the decoded rows",
                  gtype_name(t), rows, K);
        }
    }
    std::printf("matmat_sme: %d shape/nb cases, row splits and threads bit-identical; xt_range splits, NaN/inf, fallback, "
                "fused panels ok\n", cases);
}

// matmat_sme_t: transposed float32 weights read in place.
void test_matmat_sme_t() {
    std::mt19937 rng(77);
    struct Spec { uint32_t rows, stride, K; std::vector<uint32_t> nbs; bool probs; };
    const Spec specs[] = {
        {256, 256, 512, {16, 64}, true}, {256, 256, 2048, {33}, true}, {256, 256, 8192, {16, 70}, true}, {256, 256, 300, {48}, false},
        {40, 48, 300, {1, 17}, false},   {7, 16, 100, {5}, false},       {100, 112, 3000, {20}, false}, {130, 160, 1024, {64}, false},
    };
    ErrStats st, stp;
    int cases = 0;
    for (const Spec& sp : specs) {
        const uint32_t K = sp.K;
        // Wt[k][i]; the stride padding is NaN (must not leak into results).
        std::vector<float> Wt(size_t(K) * sp.stride + 64, NAN);
        std::normal_distribution<float> nd;
        for (uint32_t k = 0; k < K; ++k)
            for (uint32_t i = 0; i < sp.rows; ++i) Wt[size_t(k) * sp.stride + i] = nd(rng) * (k % 7 == 3 ? 20.0f : 1.0f);
        // Column norms of W = rows of the product.
        std::vector<double> wn(sp.rows, 0.0);
        for (uint32_t k = 0; k < K; ++k)
            for (uint32_t i = 0; i < sp.rows; ++i) wn[i] += double(Wt[size_t(k) * sp.stride + i]) * Wt[size_t(k) * sp.stride + i];
        // The same matrix as a row-major F32 Mat: matmat_sme must give identical bits.
        std::vector<float> Wr(size_t(sp.rows) * K);
        for (uint32_t i = 0; i < sp.rows; ++i)
            for (uint32_t k = 0; k < K; ++k) Wr[size_t(i) * K + k] = Wt[size_t(k) * sp.stride + i];
        const Mat F{GType::F32, reinterpret_cast<const uint8_t*>(Wr.data()), sp.rows, K, uint64_t(K) * 4};
        for (uint32_t nb : sp.nbs) {
            std::vector<float> X(size_t(nb) * K), xv(K);
            for (uint32_t b = 0; b < nb; ++b) {
                if (sp.probs) {  // softmax of gaussian logits (sd 3): positive, a few large
                    double s = 0;
                    for (auto& v : xv) s += (v = std::exp(3.0f * nd(rng)));
                    for (auto& v : xv) v = float(v / s);
                } else {
                    const Dist d = Dist((b + cases) % 3);
                    fill_act(xv, K < 1024 && d == Dist::Sparse ? Dist::Heavy : d, rng);
                }
                std::copy(xv.begin(), xv.end(), X.begin() + size_t(b) * K);
            }
            XT x;
            build_xt(x, X, K, nb);
            const size_t ys = sp.rows + 5;
            std::vector<float> Y(size_t(nb) * ys, -7.0f), Ys(Y), Yt(Y), Ym(Y);
            matmat_sme_t(Wt.data(), sp.stride, sp.rows, x, Y.data(), ys, 0, sp.rows, 0, nb);
            bool pad = true;
            for (uint32_t b = 0; b < nb; ++b)
                for (uint32_t r = sp.rows; r < ys; ++r) pad &= Y[size_t(b) * ys + r] == -7.0f;
            CHECK(pad, "matmat_sme_t wrote outside rows (%ux%u nb=%u)", sp.rows, K, nb);
            std::vector<float> Yf(size_t(nb) * sp.rows);
            matmat(F, X.data(), K, Yf.data(), sp.rows, nb, 0, sp.rows);
            for (uint32_t b = 0; b < nb; ++b) {
                double xn = 0;
                for (uint32_t k = 0; k < K; ++k) xn += double(X[size_t(b) * K + k]) * X[size_t(b) * K + k];
                for (uint32_t r = 0; r < sp.rows; ++r) {
                    double ref = 0;
                    for (uint32_t k = 0; k < K; ++k) ref += double(Wt[size_t(k) * sp.stride + r]) * X[size_t(b) * K + k];
                    const double scale = std::sqrt(wn[r] * xn);
                    const float y = Y[size_t(b) * ys + r];
                    CHECK(std::isfinite(y), "matmat_sme_t non-finite result row %u vector %u", r, b);
                    if (scale > 0) (sp.probs ? stp : st).add(std::fabs(y - ref) / scale, std::fabs(Yf[size_t(b) * sp.rows + r] - ref) / scale);
                    else CHECK(y == 0.0f, "matmat_sme_t: zero vector gave %g", y);
                }
            }
            // Random row splits (any r0) x vector splits: identical.
            for (uint32_t v = 0; v < nb;) {
                const uint32_t ve = std::min(nb, v + 16 * (1 + uint32_t(rng() % 3)));
                for (uint32_t a = 0; a < sp.rows;) {
                    const uint32_t e = std::min(sp.rows, a + 1 + uint32_t(rng() % 90));
                    matmat_sme_t(Wt.data(), sp.stride, sp.rows, x, Ys.data(), ys, a, e, v, ve);
                    a = e;
                }
                v = ve;
            }
            CHECK(std::memcmp(Ys.data(), Y.data(), Y.size() * 4) == 0, "matmat_sme_t splits differ (%ux%u nb=%u)", sp.rows, K, nb);
            // Threads: 64-row x 16-vector tasks.
            {
                ThreadPool tp(1 + cases % 12);
                const uint32_t nr = (sp.rows + 63) / 64, nv = (nb + 15) / 16;
                tp.parallel_for(nr * nv, [&](uint32_t t, int) {
                    const uint32_t r0 = (t % nr) * 64, v0 = (t / nr) * 16;
                    matmat_sme_t(Wt.data(), sp.stride, sp.rows, x, Yt.data(), ys, r0, std::min(sp.rows, r0 + 64), v0, v0 + 16);
                });
            }
            CHECK(std::memcmp(Yt.data(), Y.data(), Y.size() * 4) == 0, "matmat_sme_t threaded differs (%ux%u nb=%u)", sp.rows, K, nb);
            {
                // multi-job driver: two jobs (the same product into two outputs), any thread count
                ThreadPool tp(1 + (cases * 5) % 16);
                std::vector<float> Y2(Y.size(), -7.0f);
                std::fill(Yt.begin(), Yt.end(), -7.0f);
                const MatMatSmeTJob jobs[2] = {{Wt.data(), sp.stride, sp.rows, &x, Yt.data(), ys}, {Wt.data(), sp.stride, sp.rows, &x, Y2.data(), ys}};
                matmat_sme_t_multi(tp, jobs, 2);
                CHECK(std::memcmp(Yt.data(), Y.data(), Y.size() * 4) == 0 && std::memcmp(Y2.data(), Y.data(), Y.size() * 4) == 0,
                      "matmat_sme_t_multi differs (%ux%u nb=%u)", sp.rows, K, nb);
            }
            matmat_sme(F, x, Ym.data(), ys, 0, sp.rows);
            CHECK(std::memcmp(Ym.data(), Y.data(), Y.size() * 4) == 0, "matmat_sme_t differs from matmat_sme on the same F32 matrix (%ux%u nb=%u)",
                  sp.rows, K, nb);
            // NEON fallback layout: accurate (double accumulation), not bit-identical.
            if (cases % 3 == 0) {
                XT f;
                xt_begin(f, K, nb);
                f.sme = false;
                f.nbp = K;
                xt_range(X.data(), K, f, 0, K);
                std::vector<float> Yf(size_t(nb) * ys, -7.0f);
                matmat_sme_t(Wt.data(), sp.stride, sp.rows, f, Yf.data(), ys, 3, sp.rows, 0, nb);
                double worst = 0;
                bool pad2 = true;
                for (uint32_t b = 0; b < nb; ++b) {
                    for (uint32_t r = 0; r < 3; ++r) pad2 &= Yf[size_t(b) * ys + r] == -7.0f;
                    double xn = 0;
                    for (uint32_t k = 0; k < K; ++k) xn += double(X[size_t(b) * K + k]) * X[size_t(b) * K + k];
                    for (uint32_t r = 3; r < sp.rows; ++r) {
                        double ref = 0;
                        for (uint32_t k = 0; k < K; ++k) ref += double(Wt[size_t(k) * sp.stride + r]) * X[size_t(b) * K + k];
                        const double scale = std::sqrt(wn[r] * xn);
                        if (scale > 0) worst = std::max(worst, std::fabs(Yf[size_t(b) * ys + r] - ref) / scale);
                    }
                }
                CHECK(pad2 && worst <= 1e-7, "matmat_sme_t fallback: max error %.3g (%ux%u nb=%u)", worst, sp.rows, K, nb);
            }
            ++cases;
        }
    }
    std::printf("matmat_sme_t: %d cases; gauss/heavy/zero+denormal max %.2e rms %.2e of |w||x| (matmat max %.1e rms %.1e); softmax "
                "probabilities max %.2e rms %.2e (matmat max %.1e rms %.1e); splits, threads, = matmat_sme F32, fallback ok\n",
                cases, st.max, st.rms(), st.max_float, st.rms_float(), stp.max, stp.rms(), stp.max_float, stp.rms_float());
    CHECK(st.max <= kSmeMax && st.rms() <= 1e-8, "matmat_sme_t: error max %.3g rms %.3g", st.max, st.rms());
    // Peaked probabilities: an output can be dominated by one term w x, which is rounded twice in
    // float32 (its chunk partial, then the output): up to 2 x 2^-24 = 1.19e-7 of |w||x|.
    CHECK(stp.max <= 1.3e-7 && stp.rms() <= 1e-8, "matmat_sme_t probabilities: error max %.3g rms %.3g", stp.max, stp.rms());
}

void test_matmat_sme_real(const GGUFFile& gf) {
    std::mt19937 rng(91);
    struct R { const char* name; uint64_t slice; uint32_t rows; uint32_t nb; uint32_t row_step; };
    const R list[] = {
        {"blk.0.attn_qkv_gate.weight", 0, 512, 64, 1}, {"blk.0.ffn_gate_exps.weight", 7, 512, 12, 1},
        {"blk.13.ffn_up_exps.weight", 100, 512, 33, 1}, {"blk.27.ffn_down_exps.weight", 5, 2048, 8, 3},
        {"blk.40.ffn_down_exps.weight", 9, 2048, 16, 3}, {"blk.0.ffn_gate_inp.weight", 0, 256, 64, 1},
        {"blk.1.ple_key.weight", 0, 512, 40, 1},        {"blk.0.hc_attn_down_inject.weight", 0, 260, 32, 1},
        {"blk.0.hc_attn_up.weight", 0, 1024, 64, 1},    {"blk.0.ssm_out.weight", 0, 256, 256, 2},
    };
    XT x;
    std::map<GType, ErrStats> stats;
    for (const R& e : list) {
        const Tensor* t = gf.find(e.name);
        if (!t) {
            CHECK(false, "tensor %s not in model", e.name);
            continue;
        }
        const Mat full = mat_from(*t, e.slice);
        const Mat W = mat_rows(full, 0, std::min(e.rows, full.rows));
        const uint32_t K = W.cols;
        std::vector<float> X(size_t(e.nb) * K), xv(K);
        ErrStats st;
        for (uint32_t b = 0; b < e.nb; ++b) {
            fill_act(xv, Dist(b % 3), rng);
            std::copy(xv.begin(), xv.end(), X.begin() + size_t(b) * K);
        }
        build_xt(x, X, K, e.nb);
        std::vector<float> Y(size_t(e.nb) * W.rows);
        matmat_sme(W, x, Y.data(), W.rows, 0, W.rows);
        sme_errors(W, X, e.nb, Y.data(), W.rows, st, e.row_step);
        std::printf("matmat_sme %-5s %-34s nb=%3u max %.2e rms %.2e  (matmat max %.1e rms %.1e)\n", gtype_name(W.type), e.name,
                    e.nb, st.max, st.rms(), st.max_float, st.rms_float());
        CHECK(st.max <= kSmeMax && st.rms() <= 1e-8, "matmat_sme %s: error max %.3g rms %.3g", e.name, st.max, st.rms());
    }
}

// ---- vector helpers ------------------------------------------------------------------------------------

void test_vector_helpers() {
    // Sigmoid / SiLU (vectorized exp) against a double-precision reference and against libm.
    std::vector<float> xs;
    for (float x = -120.0f; x <= 120.0f; x += 0.000731f) xs.push_back(x);
    for (float v : {0.0f, -0.0f, 1e-30f, -1e-30f, 88.7f, -88.7f, -87.3f, -103.9f, -104.5f, 1e10f, -1e10f,
                    INFINITY, -INFINITY})
        xs.push_back(v);
    std::mt19937 rng(11);
    for (int i = 0; i < 200000; ++i) {  // random bit patterns over the finite range
        uint32_t u = uint32_t(rng());
        float f;
        std::memcpy(&f, &u, 4);
        if (std::isfinite(f)) xs.push_back(f);
    }
    const size_t n = xs.size();
    std::vector<float> sg(n), si(n);
    vsigmoid(sg.data(), xs.data(), n);
    vsilu(si.data(), xs.data(), n);
    double worst_sg = 0, worst_si = 0, worst_libm = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = xs[i];
        const double ref = 1.0 / (1.0 + std::exp(-x));
        const float libm = 1.0f / (1.0f + std::exp(-xs[i]));
        if (ref < 1.2e-38) {  // subnormal or zero results: absolute check
            CHECK(std::fabs(sg[i] - ref) < 1e-44, "sigmoid(%g) = %g, ref %g", x, sg[i], ref);
            continue;
        }
        worst_sg = std::max(worst_sg, std::fabs(sg[i] - ref) / ref);
        worst_libm = std::max(worst_libm, std::fabs(double(sg[i]) - libm) / libm);
        const double sref = x * ref;
        if (std::fabs(sref) > 1.2e-38) worst_si = std::max(worst_si, std::fabs(si[i] - sref) / std::fabs(sref));
    }
    std::printf("vsigmoid max rel err %.2e (vs double), %.2e (vs libm float); vsilu %.2e  [%zu inputs]\n",
                worst_sg, worst_libm, worst_si, n);
    // The libm comparison is against the float formula 1 / (1 + expf(-x)), which itself carries
    // up to ~1.5e-7 of rounding error, hence the looser bound there.
    CHECK(worst_sg <= 2e-7 && worst_libm <= 3e-7 && worst_si <= 2.5e-7, "sigmoid/silu accuracy");
    {
        float nan_in = NAN, out = 0;
        vsigmoid(&out, &nan_in, 1);
        CHECK(std::isnan(out), "sigmoid(NaN) not NaN");
        float in4[4] = {NAN, INFINITY, -INFINITY, 0.0f}, out4[4];
        vsigmoid(out4, in4, 4);
        CHECK(std::isnan(out4[0]) && out4[1] == 1.0f && out4[2] == 0.0f && out4[3] == 0.5f,
              "vsigmoid specials: %g %g %g %g", out4[0], out4[1], out4[2], out4[3]);
    }
    // softplus / sigmoidf
    double worst_sp = 0;
    for (float x = -50.0f; x <= 50.0f; x += 0.01f) {
        const double ref = std::log1p(std::exp(double(x)));
        worst_sp = std::max(worst_sp, std::fabs(softplusf(x) - ref) / ref);
        const double sref = 1.0 / (1.0 + std::exp(-double(x)));
        CHECK(std::fabs(sigmoidf(x) - sref) / sref < 2.5e-7, "sigmoidf(%g)", x);
    }
    CHECK(worst_sp < 3e-7 && softplusf(200.0f) == 200.0f && softplusf(-200.0f) >= 0.0f, "softplusf max rel %.3g",
          worst_sp);
    // dot / norms / axpy family on odd lengths
    for (size_t len : {size_t(1), size_t(3), size_t(17), size_t(512), size_t(12289)}) {
        std::vector<float> a(len), b(len), y(len), y0;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < len; ++i) {
            a[i] = nd(rng);
            b[i] = nd(rng);
        }
        double d = 0, ss = 0, abs_sum = 0;
        for (size_t i = 0; i < len; ++i) {
            d += double(a[i]) * b[i];
            abs_sum += std::fabs(double(a[i]) * b[i]);
            ss += double(a[i]) * a[i];
        }
        CHECK(std::fabs(vdot(a.data(), b.data(), len) - d) <= 1e-6 * abs_sum, "vdot len %zu", len);
        CHECK(std::fabs(vsumsq(a.data(), len) - ss) <= 1e-6 * ss, "vsumsq len %zu", len);
        const float scale = float(1.0 / std::sqrt(ss / double(len) + 1e-6));
        rmsnorm(y.data(), a.data(), b.data(), len, 1e-6f);
        bool ok = true;
        for (size_t i = 0; i < len; ++i) ok &= std::fabs(y[i] - a[i] * scale * b[i]) <= 1e-5f * std::fabs(a[i] * scale * b[i]) + 1e-30f;
        CHECK(ok, "rmsnorm len %zu", len);
        y = a;
        rmsnorm(y.data(), y.data(), nullptr, len, 1e-6f);  // in place, no gain
        ok = true;
        for (size_t i = 0; i < len; ++i) ok &= std::fabs(y[i] - a[i] * scale) <= 1e-5f * std::fabs(a[i] * scale) + 1e-30f;
        CHECK(ok, "rmsnorm in-place len %zu", len);
        y = a;
        vaxpy(y.data(), 0.5f, b.data(), len);
        ok = true;
        for (size_t i = 0; i < len; ++i) ok &= y[i] == std::fma(0.5f, b[i], a[i]) || y[i] == a[i] + 0.5f * b[i];
        CHECK(ok, "vaxpy len %zu", len);
        y = a;
        vscale(y.data(), 3.0f, len);
        vadd(y.data(), b.data(), len);
        std::vector<float> m(len);
        vmul(m.data(), a.data(), b.data(), len);
        ok = true;
        for (size_t i = 0; i < len; ++i) {
            const float scaled = a[i] * 3.0f;  // separate statement: no FMA contraction
            ok &= y[i] == scaled + b[i] && m[i] == a[i] * b[i];
        }
        CHECK(ok, "vscale/vadd/vmul len %zu", len);
    }
    std::printf("vector helpers ok (softplus max rel err %.2e)\n", worst_sp);
}

// ---- (d) thread pool stress --------------------------------------------------------------------------

void test_threadpool() {
    std::mt19937 rng(5);
    for (int nt : {1, 2, 3, 6, 12, 18, 24}) {
        ThreadPool tp(nt);
        CHECK(tp.size() == nt, "pool size %d != %d", tp.size(), nt);
        std::vector<std::atomic<uint32_t>> hits(256);
        std::atomic<int> bad_thread{0};
        uint64_t expected_total = 0;
        const int regions = nt <= 3 ? 20000 : 50000;
        for (int it = 0; it < regions; ++it) {
            const uint32_t n = uint32_t(rng() % 70);  // includes 0 and 1 (inline paths)
            tp.parallel_for(n, [&](uint32_t task, int thread) {
                hits[task].fetch_add(1, std::memory_order_relaxed);
                if (thread < 0 || thread >= nt) bad_thread.fetch_add(1);
            });
            expected_total += n;
            // Every task index < n ran exactly once in this region: check incrementally.
            for (uint32_t i = 0; i < n; ++i) {
                if (hits[i].load(std::memory_order_relaxed) != 1) {
                    CHECK(false, "threads=%d region %d task %u ran %u times", nt, it, i, hits[i].load());
                    return;
                }
                hits[i].store(0, std::memory_order_relaxed);
            }
            if (it % 5000 == 4999) std::this_thread::sleep_for(std::chrono::milliseconds(4));  // let workers block
        }
        CHECK(bad_thread.load() == 0, "thread index out of range");
        // Large region with uneven task costs.
        std::atomic<uint64_t> sum{0};
        tp.parallel_for(100000, [&](uint32_t task, int) { sum.fetch_add(task, std::memory_order_relaxed); });
        CHECK(sum.load() == uint64_t(100000) * 99999 / 2, "threads=%d large region sum", nt);
        std::printf("threadpool %2d threads: %d regions (%llu tasks) ok\n", nt, regions,
                    (unsigned long long)expected_total);
    }
    // Rapid construction / destruction, including immediately after creation.
    for (int i = 0; i < 50; ++i) {
        ThreadPool tp(1 + i % 9);
        if (i % 2) tp.parallel_for(10, [](uint32_t, int) {});
    }
    std::printf("threadpool create/destroy ok\n");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string model = argc > 1 ? argv[1] : kDefaultModel;
    auto timed = [](const char* name, void (*fn)()) {
        const double t0 = now_sec();
        fn();
        std::printf("  [%s: %.2f s]\n", name, now_sec() - t0);
    };
    timed("synthetic decode", test_synthetic_decode);
    timed("matvec random", test_matvec_random);
    timed("matvec_multi", test_matvec_multi);
    timed("matvec_q synthetic", test_matvec_q_synthetic);
    timed("matvec_q multi", test_matvec_q_multi);
    timed("matmat_q", test_matmat_q);
    timed("quantize_act_range", test_quantize_range);
    timed("matmat", test_matmat);
    timed("matmat_sme", test_matmat_sme);
    timed("matmat_sme_t", test_matmat_sme_t);
    timed("vector helpers", test_vector_helpers);
    timed("threadpool", test_threadpool);
    if (FILE* f = std::fopen(model.c_str(), "rb")) {
        std::fclose(f);
        test_real(model);
    } else {
        CHECK(false, "model file %s not found (real-tensor tests not run)", model.c_str());
    }
    if (g_failures) {
        std::printf("%d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
