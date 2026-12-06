// Self-check: evaluates one text through every evaluation path of the engine and reports how
// closely their predicted distributions agree. Needs only the model files (no reference
// implementation), so it can be run on any machine to confirm the fast paths are exact there.
//
//   selfcheck --model M.gguf [--threads N] [--tokens N]
//
// Reference: one token at a time with float32 kernels (the --exact path). Compared with it:
//   fixed-point    one token at a time, 24-bit fixed-point activations (the default for generation)
//   batch 8        prompt reading in narrow passes (NEON batch kernel)
//   batch 1024     prompt reading in wide passes (matrix unit where available)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "model.h"
#include "tokenizer.h"

using namespace q4;

namespace {

const char* kText =
    "The lighthouse at the end of the breakwater had not been lit for eleven years when Maren took the job. "
    "The harbour board paid her to keep the lens clean and the logbook current, nothing more, and for the first "
    "winter that was all she did. Then, in March, a fishing boat came in through fog on the wrong side of the "
    "channel marker, and she decided the board did not need to know everything.\n\n"
    "def moving_average(values, window):\n"
    "    if window <= 0:\n"
    "        raise ValueError(\"window must be positive\")\n"
    "    total, out = 0.0, []\n"
    "    for i, v in enumerate(values):\n"
    "        total += v\n"
    "        if i >= window:\n"
    "            total -= values[i - window]\n"
    "        if i >= window - 1:\n"
    "            out.append(total / window)\n"
    "    return out\n\n"
    "Question: a train leaves at 14:05 and arrives at 16:50 after covering 220 km; what is its average speed? "
    "Answer: the journey takes 2 hours 45 minutes, which is 2.75 hours, so the speed is 220 / 2.75 = 80 km/h.\n";

struct Agreement {
    double kl_sum = 0, kl_max = 0;
    float dmax = 0;
    size_t same_top1 = 0, n = 0;
};

// KL(ref || x) of the softmax distributions, largest logit difference and top-1 agreement.
void compare(const float* ref, const float* x, uint32_t nv, Agreement& a) {
    float mr = ref[0], mx = x[0];
    uint32_t ar = 0, ax = 0;
    for (uint32_t i = 1; i < nv; i++) {
        if (ref[i] > mr) { mr = ref[i]; ar = i; }
        if (x[i] > mx) { mx = x[i]; ax = i; }
    }
    double zr = 0, zx = 0;
    for (uint32_t i = 0; i < nv; i++) {
        zr += std::exp(double(ref[i] - mr));
        zx += std::exp(double(x[i] - mx));
    }
    const double lr = std::log(zr), lx = std::log(zx);
    double kl = 0;
    float d = 0;
    for (uint32_t i = 0; i < nv; i++) {
        const double pr = double(ref[i] - mr) - lr, px = double(x[i] - mx) - lx;
        kl += std::exp(pr) * (pr - px);
        d = std::max(d, std::fabs(ref[i] - x[i]));
    }
    a.kl_sum += kl;
    a.kl_max = std::max(a.kl_max, kl);
    a.dmax = std::max(a.dmax, d);
    a.same_top1 += ar == ax;
    a.n++;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    int threads = 0;
    size_t max_tokens = 0;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) fatal("missing value for %s", a.c_str());
            return argv[++i];
        };
        if (a == "--model" || a == "-m") model_path = next();
        else if (a == "--threads" || a == "-t") threads = std::stoi(next());
        else if (a == "--tokens") max_tokens = std::stoul(next());
        else fatal("usage: selfcheck --model M.gguf [--threads N] [--tokens N]");
    }
    if (model_path.empty()) fatal("usage: selfcheck --model M.gguf [--threads N] [--tokens N]");

    std::string err;
    auto model = Model::load({model_path}, &err);
    if (!model) fatal("%s", err.c_str());
    auto tok = Tokenizer::from_gguf(model->meta_file(), &err);
    if (!tok) fatal("%s", err.c_str());
    const uint32_t nv = model->cfg().n_vocab;

    std::vector<int32_t> ids;
    tok->encode_text(kText, ids);
    if (max_tokens && ids.size() > max_tokens) ids.resize(max_tokens);
    const size_t n = ids.size();

    ThreadPool tp(threads);
    std::printf("selfcheck: %zu tokens, %d threads\n", n, tp.size());

    std::vector<float> ref(n * nv), cur(n * nv);
    auto run = [&](bool fast, uint32_t batch, std::vector<float>& out) {
        Context ctx(*model, tp);
        ctx.set_fast(fast);
        const double t0 = now_sec();
        if (batch <= 1) {
            for (size_t i = 0; i < n; i++) ctx.eval(ids[i], out.data() + i * nv);
        } else {
            ctx.set_batch_size(batch);
            ctx.eval_all(ids.data(), n, out.data());
        }
        return now_sec() - t0;
    };

    const double t_ref = run(false, 1, ref);
    std::printf("%-34s %8.1f tok/s   (reference)\n", "one token at a time, float32", n / t_ref);

    struct Config {
        const char* name;
        bool fast;
        uint32_t batch;
    };
    const Config configs[] = {
        {"one token at a time, fixed-point", true, 1},
        {"batch 8", true, 8},
        {"batch 1024", true, 1024},
    };
    bool ok = true;
    for (const Config& c : configs) {
        const double t = run(c.fast, c.batch, cur);
        Agreement a;
        for (size_t i = 0; i < n; i++) compare(ref.data() + i * nv, cur.data() + i * nv, nv, a);
        std::printf("%-34s %8.1f tok/s   mean KL %.2e  max KL %.2e  max |dlogit| %.2e  same top-1 %zu/%zu\n", c.name, n / t,
                    a.kl_sum / double(a.n), a.kl_max, double(a.dmax), a.same_top1, a.n);
        // float32 round-off through 40 layers leaves logit differences around 1e-4 on a text of
        // this length; anything near 1e-2 would mean a path computes something else
        if (a.dmax > 1e-2f || a.kl_max > 1e-6) ok = false;
    }
    std::printf(ok ? "PASS: all paths agree to float32 round-off\n" : "FAIL: a path disagrees with the reference\n");
    return ok ? 0 : 1;
}
