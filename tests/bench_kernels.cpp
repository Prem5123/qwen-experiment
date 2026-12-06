// Throughput benchmark for matvec_multi on real model tensors, plus thread-pool overheads.
//
//   build/tests/bench_kernels [MODEL.gguf] [thread counts, e.g. 1,2,4,8]
//
// Reports GB/s of weight bytes streamed. Each configuration is run twice: the first pass warms
// up (and faults the mapping into the page cache); the second is reported as the best of
// several short trials, so a transient burst of other activity on the machine is filtered out.
// "rotating" cases cycle through the same tensor of every layer (and through experts) so the
// working set exceeds the on-chip caches, as in real token generation; "hot" cases repeat one
// tensor and may be partly served from the system-level cache.

#include "kernels.h"

#include <algorithm>
#include <array>
#include <memory>
#include <cmath>
#include <map>
#include <random>
#include <string>

using namespace q4;

namespace {

const char* kDefaultModel = "models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf";

// One benchmark case: a round is a sequence of matvec_multi calls, each a batch of jobs.
struct Case {
    std::string name;
    std::vector<std::vector<MatVecJob>> calls;
    uint64_t bytes_per_round = 0;
};

// Owns x / y buffers for every job so pointers stay valid.
struct Buffers {
    std::vector<FBuf> bufs;
    float* make(size_t n, bool random) {
        bufs.emplace_back(n);
        if (random) {
            std::mt19937 rng(uint32_t(bufs.size()));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (size_t i = 0; i < n; ++i) bufs.back()[i] = nd(rng);
        }
        return bufs.back().data();
    }
};

MatVecJob job_for(const Mat& W, Buffers& b) {
    MatVecJob j;
    j.W = W;
    j.x = b.make(W.cols, true);
    j.y = b.make(W.rows, false);
    return j;
}

void add_call(Case& c, std::vector<MatVecJob> jobs) {
    for (const auto& j : jobs) c.bytes_per_round += j.W.nbytes();
    c.calls.push_back(std::move(jobs));
}

std::vector<const Tensor*> all_layers(const GGUFFile& gf, const std::string& suffix) {
    std::vector<const Tensor*> v;
    for (int l = 0; l < 1000; ++l)
        if (const Tensor* t = gf.find("blk." + std::to_string(l) + "." + suffix)) v.push_back(t);
    return v;
}

double run_case(ThreadPool& tp, const Case& c, double min_sec) {
    uint64_t rounds = 0;
    const double t0 = now_sec();
    double t = t0;
    do {
        for (const auto& call : c.calls) matvec_multi(tp, call.data(), int(call.size()));
        ++rounds;
        t = now_sec();
    } while (t - t0 < min_sec);
    return double(rounds) * double(c.bytes_per_round) / (t - t0) / 1e9;
}


// ---- fixed-point matvec (matvec_q) ------------------------------------------------------------------
// Same expert rotation as the float cases. gate+up of the 8 experts share one quantized input;
// each down projection has its own. Activations are quantized once up front (kernel-only
// numbers); quantize_act's own cost is reported separately.
struct QCase {
    std::string name;
    std::vector<std::vector<MatVecQJob>> calls;
    uint64_t bytes_per_round = 0;
};

double run_qcase(ThreadPool& tp, const QCase& c, double min_sec) {
    uint64_t rounds = 0;
    const double t0 = now_sec();
    double t = t0;
    do {
        for (const auto& call : c.calls) matvec_q_multi(tp, call.data(), int(call.size()));
        ++rounds;
        t = now_sec();
    } while (t - t0 < min_sec);
    return double(rounds) * double(c.bytes_per_round) / (t - t0) / 1e9;
}

// Float vs 3-plane vs 2-plane fixed-point on identical job lists (rotating layers, so weights
// come from DRAM as in decoding).
struct Trio {
    std::string name;
    Case f;
    QCase q[2];  // 3 planes, 2 planes
};

void bench_q(const GGUFFile& gf, const std::vector<int>& thread_counts, Buffers& buf) {
    std::vector<std::unique_ptr<QAct>> qacts;
    // One random input per (call, x-slot), quantized with both plane counts.
    auto qact_pair = [&](uint32_t n) {
        float* x = buf.make(n, true);
        std::array<const QAct*, 2> r;
        for (int k = 0; k < 2; ++k) {
            qacts.push_back(std::make_unique<QAct>());
            quantize_act(x, n, *qacts.back(), k ? 2 : 3);
            r[k] = qacts.back().get();
        }
        return r;
    };
    // Adds one call; jobs with the same x-slot share an input (e.g. gate and up).
    auto add3 = [&](Trio& t, const std::vector<std::pair<Mat, int>>& mats) {
        std::map<int, std::array<const QAct*, 2>> xs;
        std::vector<MatVecJob> fj;
        std::vector<MatVecQJob> qj[2];
        for (const auto& [W, slot] : mats) {
            if (!xs.count(slot)) xs[slot] = qact_pair(W.cols);
            MatVecJob j;
            j.W = W;
            j.x = xs[slot][0]->xf.data();
            j.y = buf.make(W.rows, false);
            fj.push_back(j);
            for (int k = 0; k < 2; ++k) {
                qj[k].push_back({W, xs[slot][k], buf.make(W.rows, false)});
                t.q[k].bytes_per_round += W.nbytes();
            }
        }
        add_call(t.f, std::move(fj));
        for (int k = 0; k < 2; ++k) t.q[k].calls.push_back(std::move(qj[k]));
    };
    std::vector<Trio> trios(6);
    trios[0].name = "experts gate+up Q6_K 8x2x512x2048";
    trios[1].name = "experts down Q6_K 8x2048x512";
    trios[2].name = "attn_qkv_gate Q8_0 12288x2048";
    trios[3].name = "hc_*_down_inject Q8_0 260x8192";
    trios[4].name = "hc_*_up Q8_0 8192x256";
    trios[5].name = "output Q8_0 248320x2048";
    const auto gates = all_layers(gf, "ffn_gate_exps.weight");
    const auto ups = all_layers(gf, "ffn_up_exps.weight");
    const auto downs = all_layers(gf, "ffn_down_exps.weight");
    std::mt19937 rng(1);
    for (size_t l = 0; l < gates.size() && l < ups.size() && l < downs.size(); ++l) {
        if (gates[l]->type != GType::Q6_K) continue;  // layer 40's Q8_0 experts excluded
        std::vector<std::pair<Mat, int>> gu, dn;
        for (int e = 0; e < 8; ++e) {
            const uint64_t ex = rng() % gates[l]->dim[2];
            gu.push_back({mat_from(*gates[l], ex), 0});
            gu.push_back({mat_from(*ups[l], ex), 0});
            dn.push_back({mat_from(*downs[l], ex), e});
        }
        add3(trios[0], gu);
        add3(trios[1], dn);
    }
    for (const Tensor* t : all_layers(gf, "attn_qkv_gate.weight")) add3(trios[2], {{mat_from(*t), 0}});
    for (const char* k : {"hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"})
        for (const Tensor* t : all_layers(gf, k)) add3(trios[3], {{mat_from(*t), 0}});
    for (const char* k : {"hc_attn_up.weight", "hc_ffn_up.weight"})
        for (const Tensor* t : all_layers(gf, k)) add3(trios[4], {{mat_from(*t), 0}});
    if (const Tensor* t = gf.find("output.weight")) add3(trios[5], {{mat_from(*t), 0}});
    // Fault everything in.
    {
        ThreadPool tp(16);
        for (const Trio& t : trios) run_case(tp, t.f, 0.0);
    }
    std::printf("\nfloat vs fixed-point (3 / 2 planes), GB/s of weight bytes (best of 5 trials)\n");
    std::printf("%-36s %-7s %9s", "case", "path", "MB/round");
    for (int nt : thread_counts) std::printf(" %6dT", nt);
    std::printf("\n");
    for (const Trio& t : trios) {
        if (t.f.calls.empty()) continue;
        for (int which = 0; which < 3; ++which) {
            static const char* names[] = {"float", "q 3pl", "q 2pl"};
            std::printf("%-36s %-7s %9.1f", which ? "" : t.name.c_str(), names[which], t.f.bytes_per_round / 1e6);
            for (int nt : thread_counts) {
                ThreadPool tp(nt);
                double best = 0;
                const double warm = 0.05, trial_sec = t.f.bytes_per_round > 200e6 ? 0.15 : 0.06;
                if (which) {
                    run_qcase(tp, t.q[which - 1], warm);
                    for (int trial = 0; trial < 5; ++trial) best = std::max(best, run_qcase(tp, t.q[which - 1], trial_sec));
                } else {
                    run_case(tp, t.f, warm);
                    for (int trial = 0; trial < 5; ++trial) best = std::max(best, run_case(tp, t.f, trial_sec));
                }
                std::printf(" %7.1f", best);
            }
            std::printf("\n");
        }
    }
    // quantize_act cost (one thread).
    for (uint32_t n : {512u, 2048u, 8192u}) {
        float* x = buf.make(n, true);
        std::printf("quantize_act n=%-5u", n);
        for (int planes : {3, 2}) {
            QAct q;
            quantize_act(x, n, q, planes);
            double best = 1e9;
            for (int trial = 0; trial < 5; ++trial) {
                const double t0 = now_sec();
                for (int i = 0; i < 2000; ++i) quantize_act(x, n, q, planes);
                best = std::min(best, (now_sec() - t0) / 2000 * 1e9);
            }
            std::printf("  %d planes %6.0f ns", planes, best);
        }
        std::printf("\n");
    }
}

// ---- SME batched products (matmat_sme_multi vs matmat_multi) -----------------------------------------
// GMAC/s (rows x cols x nb per second, real nb) through the thread pool; layer tensors rotate.
// Experts: each call is one layer's 8 experts (distinct expert matrices and inputs), nb tokens
// each, as in a prefill pass.
void bench_sme(const GGUFFile& gf, const std::vector<int>& thread_counts, const std::string& filter) {
    struct Class {
        std::string name;
        std::vector<std::vector<Mat>> calls;  // each call: several jobs (one per matrix)
        std::vector<uint32_t> nbs;
    };
    const std::vector<uint32_t> dense_nb = {16, 32, 64, 128, 256, 512, 1024};
    const std::vector<uint32_t> exp_nb = {1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64};
    std::vector<Class> classes;
    auto layers = [&](const char* suffix, size_t max_n) {
        std::vector<std::vector<Mat>> c;
        for (const Tensor* t : all_layers(gf, suffix)) {
            if (c.size() >= max_n) break;
            c.push_back({mat_from(*t)});
        }
        return c;
    };
    classes.push_back({"attn_qkv_gate Q8_0 12288x2048", layers("attn_qkv_gate.weight", 8), dense_nb});
    classes.push_back({"attn_q Q8_0 8192x2048", layers("attn_q.weight", 8), dense_nb});
    classes.push_back({"ssm_out Q8_0 2048x4096", layers("ssm_out.weight", 8), dense_nb});
    classes.push_back({"shexp gate Q8_0 512x2048", layers("ffn_gate_shexp.weight", 30), dense_nb});
    classes.push_back({"shexp down Q8_0 2048x512", layers("ffn_down_shexp.weight", 30), dense_nb});
    classes.push_back({"hc down_inject Q8_0 260x8192", layers("hc_attn_down_inject.weight", 30), dense_nb});
    classes.push_back({"hc up Q8_0 8192x256", layers("hc_attn_up.weight", 30), dense_nb});
    classes.push_back({"router F32 256x2048", layers("ffn_gate_inp.weight", 30), dense_nb});
    classes.push_back({"ple_key BF16 8192x2048", layers("ple_key.weight", 1), dense_nb});
    // Attention score product: keys as an F32 matrix [positions][256] (synthetic, 4 heads/call).
    static std::vector<std::vector<float>> keys;
    if (keys.empty()) {
        std::mt19937 rng(3);
        std::normal_distribution<float> nd;
        keys.assign(4, std::vector<float>(size_t(4096) * 256));
        for (auto& k : keys)
            for (auto& v : k) v = nd(rng);
    }
    {
        std::vector<Mat> call;
        for (auto& k : keys) call.push_back(Mat{GType::F32, reinterpret_cast<const uint8_t*>(k.data()), 4096, 256, 256 * 4});
        classes.push_back({"scores F32 4096x256 (4 heads/call)", {call}, dense_nb});
    }
    for (const char* k : {"ffn_gate_exps.weight", "ffn_down_exps.weight"}) {
        Class c{std::string(k[4] == 'g' ? "experts gate Q6_K 512x2048" : "experts down Q6_K 2048x512") + " (8/call)", {}, exp_nb};
        std::mt19937 rng(5);
        for (const Tensor* t : all_layers(gf, k)) {
            if (t->type != GType::Q6_K || c.calls.size() >= 8) continue;
            std::vector<Mat> call;
            for (int e = 0; e < 8; ++e) call.push_back(mat_from(*t, rng() % t->dim[2]));
            c.calls.push_back(call);
        }
        classes.push_back(c);
    }
    std::printf("\nmatmat_sme_multi vs matmat_multi, GMAC/s (best of 3); SME %s\n", sme_available() ? "on" : "OFF");
    for (const Class& c : classes) {
        if (!filter.empty() && c.name.find(filter) == std::string::npos) continue;
        if (c.calls.empty()) continue;
        const uint32_t K = c.calls[0][0].cols;
        size_t max_jobs = 0, max_rows = 0;
        uint64_t elems_per_round = 0;  // rows x cols summed over the round
        for (const auto& call : c.calls) {
            max_jobs = std::max(max_jobs, call.size());
            for (const Mat& W : call) {
                max_rows = std::max<size_t>(max_rows, W.rows);
                elems_per_round += uint64_t(W.rows) * W.cols;
            }
        }
        // Touch all weights once.
        {
            ThreadPool tp(16);
            std::vector<float> x(K, 1.0f), y(max_rows);
            for (const auto& call : c.calls)
                for (const Mat& W : call) matvec_mt(tp, W, x.data(), y.data());
        }
        std::printf("%-40s %4s", c.name.c_str(), "nb");
        for (int nt : thread_counts) std::printf("   %2dT neon   sme ", nt);
        std::printf("\n");
        for (uint32_t nb : c.nbs) {
            // One input (and XT) per job slot.
            std::vector<std::vector<float>> X(max_jobs, std::vector<float>(size_t(nb) * K));
            std::vector<XT> xt(max_jobs);
            std::mt19937 rng(nb);
            std::normal_distribution<float> nd;
            for (size_t j = 0; j < max_jobs; ++j) {
                for (auto& v : X[j]) v = nd(rng);
                xt_begin(xt[j], K, nb);
                xt_range(X[j].data(), K, xt[j], 0, K);
            }
            std::vector<std::vector<float>> Y(max_jobs, std::vector<float>(size_t(nb) * max_rows));
            std::printf("%-40s %4u", "", nb);
            for (int nt : thread_counts) {
                ThreadPool tp(nt);
                for (int path = 0; path < 2; ++path) {
                    std::vector<MatMatJob> mj;
                    std::vector<MatMatSmeJob> sj;
                    auto round = [&] {
                        for (const auto& call : c.calls) {
                            if (path == 0) {
                                mj.clear();
                                for (size_t j = 0; j < call.size(); ++j)
                                    mj.push_back({call[j], X[j].data(), K, Y[j].data(), call[j].rows, nb});
                                matmat_multi(tp, mj.data(), int(mj.size()));
                            } else {
                                sj.clear();
                                for (size_t j = 0; j < call.size(); ++j) sj.push_back({call[j], &xt[j], Y[j].data(), call[j].rows});
                                matmat_sme_multi(tp, sj.data(), int(sj.size()));
                            }
                        }
                    };
                    round();
                    double best = 0;
                    for (int trial = 0; trial < 3; ++trial) {
                        int rounds = 0;
                        const double t0 = now_sec();
                        double t = t0;
                        do {
                            round();
                            ++rounds;
                            t = now_sec();
                        } while (t - t0 < 0.04);
                        best = std::max(best, double(rounds) * elems_per_round * nb / (t - t0) / 1e9);
                    }
                    std::printf(" %6.0f", best);
                }
                std::printf("    ");
            }
            std::printf("\n");
        }
    }
    // Attention value mixing: matmat_sme_t on V [positions][256] read in place (4 heads/call).
    if (filter.empty() || std::string("value mixing matmat_sme_t").find(filter) != std::string::npos) {
        std::printf("\nmatmat_sme_t_multi, value mixing out[b][d] = sum_j p[b][j] V[j][d], 256 rows, 4 heads/call, GMAC/s (best of 3)\n");
        std::printf("%-12s %4s", "K", "nb");
        for (int nt : thread_counts) std::printf("  %2dT", nt);
        std::printf("\n");
        for (uint32_t K : {512u, 2048u, 8192u}) {
            std::mt19937 rng(K);
            std::normal_distribution<float> nd;
            std::vector<std::vector<float>> V(4, std::vector<float>(size_t(K) * 256 + 64));
            for (auto& v : V)
                for (auto& e : v) e = nd(rng);
            for (uint32_t nb : {16u, 64u, 256u, 1024u}) {
                std::vector<float> P(size_t(nb) * K);
                for (auto& e : P) e = std::fabs(nd(rng)) / float(K);
                std::vector<XT> xt(4);
                std::vector<std::vector<float>> Y(4, std::vector<float>(size_t(nb) * 256));
                std::vector<MatMatSmeTJob> jobs;
                for (int h = 0; h < 4; ++h) {
                    xt_begin(xt[h], K, nb);
                    xt_range(P.data(), K, xt[h], 0, K);
                    jobs.push_back({V[h].data(), 256, 256, &xt[h], Y[h].data(), 256});
                }
                std::printf("%-12u %4u", K, nb);
                for (int nt : thread_counts) {
                    ThreadPool tp(nt);
                    matmat_sme_t_multi(tp, jobs.data(), 4);
                    double best = 0;
                    for (int trial = 0; trial < 3; ++trial) {
                        int rounds = 0;
                        const double t0 = now_sec();
                        double t = t0;
                        do {
                            matmat_sme_t_multi(tp, jobs.data(), 4);
                            ++rounds;
                            t = now_sec();
                        } while (t - t0 < 0.04);
                        best = std::max(best, double(rounds) * 4.0 * 256 * K * nb / (t - t0) / 1e9);
                    }
                    std::printf(" %5.0f", best);
                }
                std::printf("\n");
            }
        }
    }
    // Transposition cost (one thread).
    for (uint32_t nb : {64u, 256u}) {
        const uint32_t K = 2048;
        std::vector<float> X(size_t(nb) * K, 1.0f);
        XT x;
        xt_begin(x, K, nb);
        double best = 1e9;
        for (int t = 0; t < 5; ++t) {
            const double t0 = now_sec();
            xt_range(X.data(), K, x, 0, K);
            best = std::min(best, now_sec() - t0);
        }
        std::printf("xt_range K=%u nb=%u: %.1f us (one thread)\n", K, nb, best * 1e6);
    }
}

// ---- batched products (matmat_multi) ------------------------------------------------------------------
// Time per call for nb = 1, 2, 4, ..., 64 vectors, reported as time per vector relative to nb = 1
// (lower is better; 1/nb would mean the extra vectors are free) plus the absolute nb = 1 time.
// Layer tensors rotate across layers so the weights come from DRAM, as in decoding.
void bench_mm(const GGUFFile& gf, const std::vector<int>& thread_counts, const std::string& filter) {
    struct MMCase {
        std::string name;
        std::vector<Mat> mats;
    };
    std::vector<MMCase> cases;
    auto layers = [&](const char* label, const char* suffix, uint64_t slice_mod = 0) {
        MMCase c{label, {}};
        std::mt19937 rng(5);
        for (const Tensor* t : all_layers(gf, suffix)) {
            if (slice_mod) {
                if (t->type != GType::Q6_K) continue;
                for (int e = 0; e < 4; ++e) c.mats.push_back(mat_from(*t, rng() % t->dim[2]));
            } else {
                c.mats.push_back(mat_from(*t));
            }
        }
        if (!c.mats.empty()) cases.push_back(std::move(c));
    };
    layers("Q8_0 12288x2048 attn_qkv_gate", "attn_qkv_gate.weight");
    layers("Q8_0 8192x256 hc_attn_up", "hc_attn_up.weight");
    layers("Q8_0 260x8192 hc_attn_down_inject", "hc_attn_down_inject.weight");
    layers("Q8_0 2048x4096 ssm_out", "ssm_out.weight");
    if (const Tensor* t = gf.find("output.weight")) cases.push_back({"Q8_0 248320x2048 output", {mat_from(*t)}});
    layers("Q6_K 512x2048 expert gate", "ffn_gate_exps.weight", 1);
    layers("Q6_K 2048x512 expert down", "ffn_down_exps.weight", 1);
    if (const Tensor* t = gf.find("blk.1.ple_key.weight")) cases.push_back({"BF16 8192x2048 ple_key", {mat_from(*t)}});
    layers("BF16 512x2048 indexer.q_proj", "indexer.q_proj.weight");
    layers("F32 256x2048 ffn_gate_inp", "ffn_gate_inp.weight");

    const uint32_t nbs[] = {1, 2, 4, 8, 16, 32, 64};
    uint32_t max_cols = 0, max_rows = 0;
    for (const auto& c : cases)
        for (const Mat& m : c.mats) {
            max_cols = std::max(max_cols, m.cols);
            max_rows = std::max(max_rows, m.rows);
        }
    FBuf X(size_t(64) * max_cols), Y(size_t(64) * max_rows);
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < X.size(); ++i) X[i] = nd(rng);
    std::map<uint32_t, std::vector<QAct>> qacts;  // per column count: the same 64 vectors, quantized
    for (const auto& c : cases) {
        const uint32_t n = c.mats[0].cols;
        if (qacts.count(n) || n % 256) continue;
        std::vector<QAct>& v = qacts[n];
        v.resize(64);
        for (uint32_t b = 0; b < 64; ++b) quantize_act(X.data() + size_t(b) * n, n, v[b]);
    }
    std::printf("\nmatmat_multi: time per vector relative to nb=1 (best of 3), and nb=1 time per call\n");
    std::printf("%-36s %4s %9s", "case", "thr", "nb=1 us");
    for (uint32_t nb : nbs)
        if (nb > 1) std::printf("  nb=%-3u", nb);
    std::printf("\n");
    for (const auto& c : cases) {
        if (!filter.empty() && c.name.find(filter) == std::string::npos) continue;
        for (int nt : thread_counts) {
            ThreadPool tp(nt);
            // Fault every matrix of the rotation into this process before timing.
            for (const Mat& W : c.mats) {
                MatVecJob j{W, X.data(), Y.data()};
                matvec_multi(tp, &j, 1);
            }
            double t1 = 0;
            // Float (exact) matmat, then the fixed-point matmat_q for Q8_0 / Q6_K (ratios of both
            // rows relative to the float nb=1 time; the first column is that row's own nb=1 time).
            for (int fixed = 0; fixed < 2; ++fixed) {
                const bool q = fixed == 1;
                if (q && !matvec_q_supported(c.mats[0].type)) break;
                std::printf("%-36s %4d", q ? "   matmat_q (fixed-point)" : c.name.c_str(), nt);
                std::vector<QAct>& qa = qacts[c.mats[0].cols];
                for (uint32_t nb : nbs) {
                    size_t idx = 0;
                    auto call = [&] {
                        const Mat& W = c.mats[idx++ % c.mats.size()];
                        if (q) {
                            MatMatQJob j{W, qa.data(), Y.data(), W.rows, nb};
                            matmat_q_multi(tp, &j, 1);
                        } else {
                            MatMatJob j{W, X.data(), W.cols, Y.data(), W.rows, nb};
                            matmat_multi(tp, &j, 1);
                        }
                    };
                    call();
                    double best = 1e30;
                    for (int trial = 0; trial < 3; ++trial) {
                        int calls = 0;
                        const double t0 = now_sec();
                        double t = t0;
                        do {
                            call();
                            ++calls;
                            t = now_sec();
                        } while (t - t0 < 0.03 || calls < 2);
                        best = std::min(best, (t - t0) / calls);
                    }
                    if (nb == 1) {
                        if (!q) t1 = best;
                        std::printf(" %9.1f", best * 1e6);
                        if (q) std::printf("  ");
                    }
                    if (nb > 1 || q) std::printf("  %6.3f", best / nb / t1);
                    std::fflush(stdout);
                }
                std::printf("\n");
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    // bench_kernels [MODEL] [threads, e.g. 1,16] [groups: mv,q,mm,ov] [matmat case filter]
    const std::string model = argc > 1 && argv[1][0] ? argv[1] : kDefaultModel;
    std::vector<int> thread_counts = {1, 2, 4, 6, 8, 12, 16, 18};
    if (argc > 2) {
        thread_counts.clear();
        for (const char* p = argv[2]; *p;) {
            thread_counts.push_back(std::atoi(p));
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
    }
    const std::string groups = argc > 3 ? argv[3] : "mv,ov,q,mm,sme";
    const std::string filter = argc > 4 ? argv[4] : "";
    auto want = [&](const char* g) { return groups.find(g) != std::string::npos; };
    std::string err;
    auto gf = GGUFFile::open(model, &err);
    if (!gf) fatal("cannot open %s: %s", model.c_str(), err.c_str());

    Buffers buf;
    if (want("q")) bench_q(*gf, thread_counts, buf);
    if (want("mm")) bench_mm(*gf, thread_counts, filter);
    if (want("sme")) bench_sme(*gf, thread_counts, filter);
    if (!want("mv") && !want("ov")) return 0;
    std::vector<Case> cases;
    auto need = [&](const char* name) {
        const Tensor* t = gf->find(name);
        if (!t) fatal("tensor %s not found", name);
        return t;
    };
    {
        Case c{"output.weight Q8_0 2048x248320", {}, 0};
        add_call(c, {job_for(mat_from(*need("output.weight")), buf)});
        cases.push_back(std::move(c));
    }
    {
        Case c{"attn_qkv_gate Q8_0 2048x12288 hot", {}, 0};
        add_call(c, {job_for(mat_from(*need("blk.0.attn_qkv_gate.weight")), buf)});
        cases.push_back(std::move(c));
    }
    {
        Case c{"attn_qkv_gate Q8_0 rotating layers", {}, 0};
        for (const Tensor* t : all_layers(*gf, "attn_qkv_gate.weight")) add_call(c, {job_for(mat_from(*t), buf)});
        cases.push_back(std::move(c));
    }
    {
        Case c{"hc_attn_up Q8_0 256x8192 rotating", {}, 0};
        for (const Tensor* t : all_layers(*gf, "hc_attn_up.weight")) add_call(c, {job_for(mat_from(*t), buf)});
        cases.push_back(std::move(c));
    }
    {
        // MoE expert matvecs as issued per token: one call with gate+up of 8 experts (16 jobs of
        // 512x2048), one call with down of 8 experts (8 jobs of 2048x512); experts and layers
        // rotate so weights come from DRAM.
        Case gu{"experts gate+up Q6_K 16x(512x2048)", {}, 0};
        Case dn{"experts down Q6_K 8x(2048x512)", {}, 0};
        const auto gates = all_layers(*gf, "ffn_gate_exps.weight");
        const auto ups = all_layers(*gf, "ffn_up_exps.weight");
        const auto downs = all_layers(*gf, "ffn_down_exps.weight");
        std::mt19937 rng(1);
        for (size_t l = 0; l < gates.size() && l < ups.size() && l < downs.size(); ++l) {
            std::vector<MatVecJob> a, d;
            for (int e = 0; e < 8; ++e) {
                const uint64_t ex = rng() % gates[l]->dim[2];
                a.push_back(job_for(mat_from(*gates[l], ex), buf));
                a.push_back(job_for(mat_from(*ups[l], ex), buf));
                d.push_back(job_for(mat_from(*downs[l], ex), buf));
            }
            add_call(gu, std::move(a));
            add_call(dn, std::move(d));
        }
        cases.push_back(std::move(gu));
        cases.push_back(std::move(dn));
    }
    if (!want("mv")) cases.clear();

    std::printf("matvec_multi throughput, GB/s of weight bytes (warm-up run, then best of 5 trials)\n");
    std::printf("%-38s %9s", "case", "MB/round");
    for (int nt : thread_counts) std::printf(" %6dT", nt);
    std::printf("\n");
    std::vector<std::vector<double>> results(cases.size(), std::vector<double>(thread_counts.size()));
    for (size_t ti = 0; ti < thread_counts.size(); ++ti) {
        ThreadPool tp(thread_counts[ti]);
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            run_case(tp, cases[ci], 0.25);
            double best = 0;
            for (int trial = 0; trial < 5; ++trial) best = std::max(best, run_case(tp, cases[ci], 0.15));
            results[ci][ti] = best;
        }
    }
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        std::printf("%-38s %9.1f", cases[ci].name.c_str(), cases[ci].bytes_per_round / 1e6);
        for (double r : results[ci]) std::printf(" %7.1f", r);
        std::printf("\n");
    }

    // Per-call overhead of matvec_multi.
    if (!want("ov")) return 0;
    std::printf("\nper-call overhead (ns/call)\n");
    std::vector<uint8_t> small(64 * 34 * 16, 1);  // tiny Q8_0 matrices; contents irrelevant
    auto q8 = [&](uint32_t rows, uint32_t cols) {
        Mat m;
        m.type = GType::Q8_0;
        m.data = small.data();
        m.rows = rows;
        m.cols = cols;
        m.row_bytes = cols / 32 * 34;
        return m;
    };
    MatVecJob tiny = job_for(q8(4, 128), buf);       // 544 bytes: runs inline on the caller
    MatVecJob region = job_for(q8(64, 1024), buf);   // 68 KB: smallest job that goes parallel
    std::printf("%-38s", "case");
    for (int nt : thread_counts) std::printf(" %6dT", nt);
    std::printf("\n");
    struct OvCase { const char* name; int kind; };
    const OvCase ov[] = {{"matvec_multi tiny job (4x128 Q8_0)", 0},
                         {"matvec_multi 68 KB job (64x1024 Q8_0)", 1},
                         {"ThreadPool::run, n_threads empty tasks", 2}};
    for (const OvCase& o : ov) {
        std::printf("%-38s", o.name);
        for (int nt : thread_counts) {
            ThreadPool tp(nt);
            auto once = [&] {
                if (o.kind == 0) matvec_multi(tp, &tiny, 1);
                else if (o.kind == 1) matvec_multi(tp, &region, 1);
                else tp.run(uint32_t(tp.size()), [](void*, uint32_t, int) {}, nullptr);
            };
            for (int i = 0; i < 2000; ++i) once();
            const int iters = 5000;
            double best = 1e9;
            for (int trial = 0; trial < 5; ++trial) {
                const double t0 = now_sec();
                for (int i = 0; i < iters; ++i) once();
                best = std::min(best, (now_sec() - t0) / iters * 1e9);
            }
            std::printf(" %7.0f", best);
        }
        std::printf("\n");
    }
    return 0;
}
