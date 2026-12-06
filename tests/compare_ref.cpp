// Compares two Q4REF1 logit dumps (reference first) and reports how closely the predicted
// distributions agree: KL divergence, top-1 agreement and raw logit differences.
//
//   compare_ref reference.q4ref candidate.q4ref [--verbose]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Ref {
    uint32_t n_tokens = 0, n_vocab = 0, mode = 0, k = 0;
    std::vector<int32_t> tokens;
    std::vector<float> logits;       // mode 0: n_tokens * n_vocab; mode 1: last position only
    std::vector<int32_t> top_ids;    // mode 1: n_tokens * k
    std::vector<float> top_vals;     // mode 1: n_tokens * k
};

bool load(const char* path, Ref& r) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return false; }
    char magic[8];
    uint32_t hdr[4];
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "Q4REF1\0\0", 8) == 0 && std::fread(hdr, 4, 4, f) == 4;
    if (ok) {
        r.n_tokens = hdr[0]; r.n_vocab = hdr[1]; r.mode = hdr[2]; r.k = hdr[3];
        r.tokens.resize(r.n_tokens);
        ok = std::fread(r.tokens.data(), 4, r.n_tokens, f) == r.n_tokens;
    }
    if (ok && r.mode == 0) {
        r.logits.resize(size_t(r.n_tokens) * r.n_vocab);
        ok = std::fread(r.logits.data(), 4, r.logits.size(), f) == r.logits.size();
    } else if (ok && r.mode == 1) {
        r.top_ids.resize(size_t(r.n_tokens) * r.k);
        r.top_vals.resize(size_t(r.n_tokens) * r.k);
        for (uint32_t i = 0; ok && i < r.n_tokens; i++) {
            ok = std::fread(r.top_ids.data() + size_t(i) * r.k, 4, r.k, f) == r.k &&
                 std::fread(r.top_vals.data() + size_t(i) * r.k, 4, r.k, f) == r.k;
        }
        r.logits.resize(r.n_vocab);
        ok = ok && std::fread(r.logits.data(), 4, r.n_vocab, f) == r.n_vocab;
    } else if (ok) {
        ok = false;
    }
    std::fclose(f);
    if (!ok) std::fprintf(stderr, "%s: not a valid Q4REF1 file\n", path);
    return ok;
}

struct Dist {
    double kl = 0, max_abs = 0, max_dp = 0;
    bool top1 = false;
};

// KL(P_ref || P_cand) over the full vocabulary, plus the largest logit and probability gaps.
Dist full_stats(const float* a, const float* b, uint32_t n) {
    double ma = -1e30, mb = -1e30;
    uint32_t ia = 0, ib = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (a[i] > ma) { ma = a[i]; ia = i; }
        if (b[i] > mb) { mb = b[i]; ib = i; }
    }
    double za = 0, zb = 0;
    for (uint32_t i = 0; i < n; i++) { za += std::exp(a[i] - ma); zb += std::exp(b[i] - mb); }
    const double la = ma + std::log(za), lb = mb + std::log(zb);
    Dist d;
    for (uint32_t i = 0; i < n; i++) {
        const double pa = std::exp(a[i] - la), pb = std::exp(b[i] - lb);
        if (pa > 0) d.kl += pa * ((a[i] - la) - (b[i] - lb));
        d.max_abs = std::max(d.max_abs, std::fabs(double(a[i]) - double(b[i])));
        d.max_dp = std::max(d.max_dp, std::fabs(pa - pb));
    }
    d.top1 = ia == ib;
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: compare_ref reference.q4ref candidate.q4ref [--verbose]\n"); return 2; }
    const bool verbose = argc > 3 && std::string(argv[3]) == "--verbose";
    Ref a, b;
    if (!load(argv[1], a) || !load(argv[2], b)) return 2;
    if (a.n_vocab != b.n_vocab || a.mode != b.mode || (a.mode == 1 && a.k != b.k)) {
        std::fprintf(stderr, "dumps are not comparable (vocab %u/%u, mode %u/%u, k %u/%u)\n", a.n_vocab, b.n_vocab,
                     a.mode, b.mode, a.k, b.k);
        return 2;
    }
    const uint32_t n = std::min(a.n_tokens, b.n_tokens);
    for (uint32_t i = 0; i < n; i++)
        if (a.tokens[i] != b.tokens[i]) { std::fprintf(stderr, "token mismatch at position %u\n", i); return 2; }
    if (a.n_tokens != b.n_tokens) std::printf("note: comparing the first %u positions (%u vs %u)\n", n, a.n_tokens, b.n_tokens);

    if (a.mode == 0) {
        double kl_sum = 0, kl_max = 0, abs_max = 0, dp_max = 0;
        uint32_t top1 = 0, worst = 0;
        std::vector<double> kls;
        for (uint32_t i = 0; i < n; i++) {
            Dist d = full_stats(a.logits.data() + size_t(i) * a.n_vocab, b.logits.data() + size_t(i) * a.n_vocab, a.n_vocab);
            kl_sum += d.kl;
            kls.push_back(d.kl);
            if (d.kl > kl_max) { kl_max = d.kl; worst = i; }
            abs_max = std::max(abs_max, d.max_abs);
            dp_max = std::max(dp_max, d.max_dp);
            top1 += d.top1;
            if (verbose) std::printf("pos %4u  KL %.3e  max|dlogit| %.4f  max|dp| %.4f  top1 %s\n", i, d.kl, d.max_abs, d.max_dp, d.top1 ? "same" : "DIFF");
        }
        std::sort(kls.begin(), kls.end());
        std::printf("positions %u | mean KL %.3e | median KL %.3e | max KL %.3e (pos %u) | max |dlogit| %.4f | max |dp| %.4f | top-1 agree %u/%u (%.2f%%)\n",
                    n, kl_sum / n, kls[n / 2], kl_max, worst, abs_max, dp_max, top1, n, 100.0 * top1 / n);
    } else {
        uint32_t top1 = 0;
        double overlap = 0, val_diff_max = 0, val_diff_sum = 0;
        uint64_t common = 0;
        uint32_t first_diff = n;
        for (uint32_t i = 0; i < n; i++) {
            const int32_t* ia = a.top_ids.data() + size_t(i) * a.k;
            const int32_t* ib = b.top_ids.data() + size_t(i) * a.k;
            const float* va = a.top_vals.data() + size_t(i) * a.k;
            const float* vb = b.top_vals.data() + size_t(i) * a.k;
            if (ia[0] == ib[0]) top1++;
            else if (first_diff == n) first_diff = i;
            uint32_t ov = 0;
            for (uint32_t x = 0; x < a.k; x++)
                for (uint32_t y = 0; y < a.k; y++)
                    if (ia[x] == ib[y]) {
                        ov++;
                        const double d = std::fabs(double(va[x]) - double(vb[y]));
                        val_diff_max = std::max(val_diff_max, d);
                        val_diff_sum += d;
                        common++;
                    }
            overlap += double(ov) / a.k;
            if (verbose) std::printf("pos %5u  top1 %s  top-%u overlap %u\n", i, ia[0] == ib[0] ? "same" : "DIFF", a.k, ov);
        }
        std::printf("positions %u | top-1 agree %u/%u (%.2f%%), first disagreement at %d | mean top-%u overlap %.2f%% | logit diff on shared ids: mean %.4f max %.4f\n",
                    n, top1, n, 100.0 * top1 / n, first_diff == n ? -1 : int(first_diff), a.k, 100.0 * overlap / n,
                    common ? val_diff_sum / common : 0.0, val_diff_max);
        if (a.n_tokens == b.n_tokens) {
            Dist d = full_stats(a.logits.data(), b.logits.data(), a.n_vocab);
            std::printf("last position: KL %.3e | max |dlogit| %.4f | top1 %s\n", d.kl, d.max_abs, d.top1 ? "same" : "DIFF");
        }
    }
    return 0;
}
