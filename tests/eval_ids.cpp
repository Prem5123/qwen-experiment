// Validation tool: evaluates a list of token ids and writes the logits in the Q4REF1 format
// (see tools/oracle/README.md) so they can be compared against an independent implementation.
//
//   eval_ids --model M.gguf --ids prompt.ids --out out.q4ref [--mode 0|1] [--topk 64]
//            [--threads N] [--nodes DIR] [--limit N]
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "model.h"

using namespace q4;

namespace {

struct NodeDump {
    FILE* blob = nullptr;
    FILE* index = nullptr;
    uint32_t pos = 0;
    uint64_t off = 0;
    std::string filter;  // if set, only nodes whose name starts with this are written
    uint32_t from_pos = 0;  // only positions in [from_pos, to_pos] are written (batch mode: batch start)
    uint32_t to_pos = UINT32_MAX;
};

void node_cb(void* ud, const char* name, int layer, const float* data, size_t n) {
    NodeDump* d = static_cast<NodeDump*>(ud);
    if (!d->filter.empty() && std::string_view(name).substr(0, d->filter.size()) != d->filter) return;
    if (d->pos < d->from_pos || d->pos > d->to_pos) return;
    std::fprintf(d->index, "%u %s %d %zu %llu\n", d->pos, name, layer, n, (unsigned long long)d->off);
    std::fwrite(data, sizeof(float), n, d->blob);
    d->off += n * sizeof(float);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, ids_path, out_path, nodes_dir, nd_filter;
    uint32_t nd_from = 0, nd_to = UINT32_MAX;
    bool fast = false;
    int mode = 0, topk = 64, threads = 0, batch = 1;
    size_t limit = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) fatal("missing value for %s", a.c_str());
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--ids") ids_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--mode") mode = std::stoi(next());
        else if (a == "--topk") topk = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--nodes") nodes_dir = next();
        else if (a == "--limit") limit = std::stoul(next());
        else if (a == "--batch") batch = std::stoi(next());
        else if (a == "--node-filter") nd_filter = next();
        else if (a == "--fast") fast = true;
        else if (a == "--nodes-from") nd_from = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--nodes-to") nd_to = static_cast<uint32_t>(std::stoul(next()));
        else fatal("unknown argument %s", a.c_str());
    }
    if (model_path.empty() || ids_path.empty()) fatal("usage: eval_ids --model M --ids FILE [--out FILE]");

    std::vector<int32_t> ids;
    {
        std::ifstream in(ids_path);
        if (!in) fatal("cannot open %s", ids_path.c_str());
        long long v;
        while (in >> v) ids.push_back(static_cast<int32_t>(v));
    }
    if (limit && ids.size() > limit) ids.resize(limit);
    if (ids.empty()) fatal("no token ids in %s", ids_path.c_str());

    std::string err;
    double t0 = now_sec();
    auto model = Model::load({model_path}, &err);
    if (!model) fatal("%s", err.c_str());
    const ModelConfig& c = model->cfg();
    ThreadPool tp(threads);
    Context ctx(*model, tp);
    ctx.set_fast(fast);
    std::fprintf(stderr, "loaded in %.2fs: %u layers, n_embd %u, vocab %u, threads %d\n", now_sec() - t0, c.n_layer,
                 c.n_embd, c.n_vocab, tp.size());

    NodeDump nd;
    nd.filter = nd_filter;
    nd.from_pos = nd_from;
    nd.to_pos = nd_to;
    if (!nodes_dir.empty()) {
        nd.blob = std::fopen((nodes_dir + "/nodes.bin").c_str(), "wb");
        nd.index = std::fopen((nodes_dir + "/nodes.txt").c_str(), "w");
        if (!nd.blob || !nd.index) fatal("cannot write node dumps into %s", nodes_dir.c_str());
        ctx.set_debug(node_cb, &nd);
    }

    FILE* out = nullptr;
    if (!out_path.empty()) {
        out = std::fopen(out_path.c_str(), "wb");
        if (!out) fatal("cannot write %s", out_path.c_str());
        const char magic[8] = {'Q', '4', 'R', 'E', 'F', '1', 0, 0};
        uint32_t hdr[4] = {static_cast<uint32_t>(ids.size()), c.n_vocab, static_cast<uint32_t>(mode),
                           static_cast<uint32_t>(mode == 1 ? topk : 0)};
        std::fwrite(magic, 1, 8, out);
        std::fwrite(hdr, 4, 4, out);
        std::fwrite(ids.data(), 4, ids.size(), out);
    }

    // --batch N feeds N tokens per pass over the layers (the prompt-processing path);
    // the default feeds one token at a time (the generation path).
    const size_t nb = static_cast<size_t>(std::max(1, batch));
    ctx.set_batch_size(static_cast<uint32_t>(nb));
    std::vector<float> logits(c.n_vocab * nb);
    std::vector<int32_t> order(c.n_vocab);
    double dt = 0;
    const float* last = logits.data();
    for (size_t i = 0; i < ids.size(); i += nb) {
        const size_t n = std::min(nb, ids.size() - i);
        nd.pos = static_cast<uint32_t>(i);
        t0 = now_sec();
        if (out) ctx.eval_all(ids.data() + i, n, logits.data());
        else ctx.eval(ids.data() + i, n, logits.data());
        dt += now_sec() - t0;
        if (!out) continue;
        for (size_t j = 0; j < n; j++) {
            const float* lg = logits.data() + j * c.n_vocab;
            last = lg;
            if (mode == 0) {
                std::fwrite(lg, 4, c.n_vocab, out);
            } else {
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                                  [&](int32_t a, int32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
                std::vector<float> vals(topk);
                for (int k = 0; k < topk; k++) vals[k] = lg[order[k]];
                std::fwrite(order.data(), 4, topk, out);
                std::fwrite(vals.data(), 4, topk, out);
            }
        }
    }
    if (out) {
        if (mode == 1) std::fwrite(last, 4, c.n_vocab, out);
        std::fclose(out);
    }
    if (nd.blob) { std::fclose(nd.blob); std::fclose(nd.index); }

    const Profile& p = ctx.profile();
    std::fprintf(stderr, "%zu tokens in %.2fs = %.2f tok/s\n", ids.size(), dt, ids.size() / dt);
    const double tot = p.total() / 100.0;
    std::fprintf(stderr,
                 "profile %%: embed %.1f ple %.1f hc %.1f | gdn proj %.1f state %.1f out %.1f | attn proj %.1f core %.1f "
                 "out %.1f | moe route %.1f exp %.1f down %.1f | head %.1f\n",
                 p.embed / tot, p.ple / tot, p.hc / tot, p.gdn_proj / tot, p.gdn_state / tot, p.gdn_out / tot,
                 p.attn_proj / tot, p.attn_core / tot, p.attn_out / tot, p.moe_route / tot, p.moe_exp / tot,
                 p.moe_down / tot, p.head / tot);
    return 0;
}
