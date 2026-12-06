#include "model.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <stdexcept>

#include "mathfn.h"

namespace q4 {

namespace {

// Accumulates elapsed wall time into a profile slot.
struct Tm {
    double& acc;
    double t0;
    explicit Tm(double& a) : acc(a), t0(now_sec()) {}
    ~Tm() { acc += now_sec() - t0; }
};

// Hyper-connection mixing network of one sub-block.
struct HcW {
    std::vector<float> norm;  // RMS-norm gain, hc * n_embd
    Mat down;                 // (rank + n_inject) x (hc * n_embd): bottleneck rows, then inject rows
    Mat up;                   // (hc * n_embd) x rank
    uint32_t n_inject = 0;    // hc for trunk blocks, 0 for the output mixer
};

struct LayerW {
    bool recurrent = false;
    HcW hc_attn, hc_ffn;

    // Gated DeltaNet. Value heads are stored in "tiled" order: value head h pairs with key head
    // h % k_heads.
    Mat qkv_gate;    // (2*key_dim + 2*val_dim) x n_embd: q | k | v | z rows
    Mat beta_alpha;  // (2 * v_heads) x n_embd: beta rows, then alpha rows
    Mat ssm_out;     // n_embd x val_dim
    std::vector<float> conv_w;  // [channel][tap], taps ordered oldest -> current
    std::vector<float> ssm_a;   // -exp(A_log) per value head
    std::vector<float> ssm_dt, ssm_norm;

    // Sparse attention
    Mat attn_q;  // (n_head * 2 * head_dim) x n_embd: per head [query | output gate]
    Mat attn_k, attn_v, attn_o, idx_q, idx_k;
    std::vector<float> q_norm, k_norm, idx_q_norm, idx_k_norm;

    // Mixture of experts
    Mat router;
    std::vector<float> shexp_gate;
    const Tensor* gate_exps = nullptr;
    const Tensor* up_exps = nullptr;
    const Tensor* down_exps = nullptr;
    Mat sh_gate, sh_up, sh_down;

    // Per-layer n-gram embedding injection
    bool has_ple = false;
    Mat ple_key, ple_value;
    std::vector<float> ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv_w;
};

std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

}  // namespace

// ============================================================================================
// Model
// ============================================================================================

struct Model::Impl {
    std::vector<std::unique_ptr<GGUFFile>> files;
    const GGUFFile* meta = nullptr;
    ModelConfig cfg;
    Mat tok_embd, output, ple_table;
    const Tensor* ple_table_tensor = nullptr;
    int ple_fd = -1;            // file holding the n-gram table
    uint64_t ple_file_off = 0;  // offset of the table's first row in that file
    HcW out_hc;
    std::vector<LayerW> layers;
    uint64_t weight_bytes = 0;
    mutable std::atomic<bool> stop_bg{false};

    const Tensor* find(const std::string& name) const {
        for (auto& f : files)
            if (const Tensor* t = f->find(name)) return t;
        return nullptr;
    }
    const Tensor& need(const std::string& name) const {
        const Tensor* t = find(name);
        if (!t) throw std::runtime_error("missing tensor '" + name + "'");
        return *t;
    }
    // A 2-D weight with the given logical shape (rows = outputs, cols = inputs).
    Mat mat(const std::string& name, uint64_t rows, uint64_t cols) const {
        const Tensor& t = need(name);
        if (t.ndim != 2 || t.dim[0] != cols || t.dim[1] != rows)
            throw std::runtime_error(fmt("tensor '%s' has shape {%llu, %llu}, expected {%llu, %llu}", name.c_str(),
                                         (unsigned long long)t.dim[0], (unsigned long long)t.dim[1],
                                         (unsigned long long)cols, (unsigned long long)rows));
        return mat_from(t);
    }
    std::vector<float> vec(const std::string& name, uint64_t n) const {
        const Tensor& t = need(name);
        if (t.nelem() != n)
            throw std::runtime_error(fmt("tensor '%s' has %llu elements, expected %llu", name.c_str(),
                                         (unsigned long long)t.nelem(), (unsigned long long)n));
        return tensor_to_f32(t);
    }
    const Tensor* stack(const std::string& name, uint64_t n, uint64_t rows, uint64_t cols) const {
        const Tensor& t = need(name);
        if (t.ndim != 3 || t.dim[0] != cols || t.dim[1] != rows || t.dim[2] != n)
            throw std::runtime_error("tensor '" + name + "' has an unexpected shape");
        (void)mat_from(t, 0);  // validates type / block alignment
        return &t;
    }
    HcW hc(const std::string& norm, const std::string& down, const std::string& up, uint32_t n_inject) const {
        const uint64_t HD = uint64_t(cfg.hc) * cfg.n_embd;
        HcW w;
        w.norm = vec(norm, HD);
        w.down = mat(down, cfg.hc_rank + n_inject, HD);
        w.up = mat(up, HD, cfg.hc_rank);
        w.n_inject = n_inject;
        return w;
    }

    void load_config();
    void bind();
};

namespace {

template <class T>
T meta_int(const GGUFFile& f, const std::string& key) {
    int64_t v;
    if (!f.get_i64(key, v)) throw std::runtime_error("missing metadata key '" + key + "'");
    return static_cast<T>(v);
}

}  // namespace

void Model::Impl::load_config() {
    for (auto& f : files)
        if (f->has("general.architecture") && f->has("tokenizer.ggml.tokens")) meta = f.get();
    if (!meta) throw std::runtime_error("no file carries the model metadata (general.architecture + tokenizer)");
    const GGUFFile& f = *meta;
    std::string arch;
    f.get_str("general.architecture", arch);
    if (arch != "qwen4exp")
        throw std::runtime_error("unsupported architecture '" + arch + "' (this engine implements qwen4exp only)");
    const std::string p = arch + ".";

    ModelConfig& c = cfg;
    uint32_t block_count = meta_int<uint32_t>(f, p + "block_count");
    uint32_t n_mtp = 0;
    {
        int64_t v;
        if (f.get_i64(p + "nextn_predict_layers", v)) n_mtp = static_cast<uint32_t>(v);
    }
    c.n_layer = block_count - n_mtp;
    c.has_mtp = n_mtp > 0;
    c.n_embd = meta_int<uint32_t>(f, p + "embedding_length");
    c.n_ctx_train = meta_int<uint64_t>(f, p + "context_length");
    double eps = 1e-6;
    f.get_f64(p + "attention.layer_norm_rms_epsilon", eps);
    c.norm_eps = static_cast<float>(eps);

    c.hc = meta_int<uint32_t>(f, p + "hyper_connection.count");
    c.hc_rank = meta_int<uint32_t>(f, p + "hyper_connection.low_rank");

    c.n_head = meta_int<uint32_t>(f, p + "attention.head_count");
    c.n_head_kv = meta_int<uint32_t>(f, p + "attention.head_count_kv");
    c.head_dim = meta_int<uint32_t>(f, p + "attention.key_length");
    c.rope_dim = meta_int<uint32_t>(f, p + "rope.dimension_count");
    double theta = 0;
    if (!f.get_f64(p + "rope.freq_base", theta)) throw std::runtime_error("missing rope.freq_base");
    c.rope_theta = static_cast<float>(theta);
    c.idx_heads = meta_int<uint32_t>(f, p + "attention.indexer.head_count");
    c.idx_dim = meta_int<uint32_t>(f, p + "attention.indexer.key_length");
    c.idx_budget = meta_int<uint32_t>(f, p + "attention.indexer.top_k");

    c.gdn_conv_kernel = meta_int<uint32_t>(f, p + "ssm.conv_kernel");
    c.gdn_head_dim = meta_int<uint32_t>(f, p + "ssm.state_size");
    c.gdn_k_heads = meta_int<uint32_t>(f, p + "ssm.group_count");
    c.gdn_v_heads = meta_int<uint32_t>(f, p + "ssm.time_step_rank");
    uint32_t inner = meta_int<uint32_t>(f, p + "ssm.inner_size");
    if (inner != c.gdn_v_heads * c.gdn_head_dim)
        throw std::runtime_error("Gated DeltaNet value head width differs from key head width (unsupported)");

    c.n_expert = meta_int<uint32_t>(f, p + "expert_count");
    c.n_expert_used = meta_int<uint32_t>(f, p + "expert_used_count");
    c.n_ff_exp = meta_int<uint32_t>(f, p + "expert_feed_forward_length");
    c.n_ff_shexp = meta_int<uint32_t>(f, p + "expert_shared_feed_forward_length");

    std::vector<int64_t> rec, ratios;
    if (!f.get_arr_i64(p + "attention.recurrent_layers", rec) || rec.size() < c.n_layer)
        throw std::runtime_error("missing attention.recurrent_layers");
    if (!f.get_arr_i64(p + "attention.compress_ratios", ratios) || ratios.size() < c.n_layer)
        throw std::runtime_error("missing attention.compress_ratios");
    c.recurrent.resize(c.n_layer);
    for (uint32_t l = 0; l < c.n_layer; l++) {
        c.recurrent[l] = rec[l] != 0;
        if (!c.recurrent[l]) {
            if (ratios[l] <= 1) throw std::runtime_error("attention layer without an indexer compress ratio");
            if (c.idx_ratio != 0 && c.idx_ratio != ratios[l])
                throw std::runtime_error("attention layers with different compress ratios are not supported");
            c.idx_ratio = static_cast<uint32_t>(ratios[l]);
        }
    }
    if (c.idx_ratio == 0 || c.idx_budget % c.idx_ratio != 0) throw std::runtime_error("invalid indexer configuration");

    std::vector<int64_t> ple_layers;
    if (f.get_arr_i64(p + "ple.layers", ple_layers) && !ple_layers.empty()) {
        if (ple_layers.size() != 1) throw std::runtime_error("more than one PLE layer is not supported");
        c.ple_layer = static_cast<int32_t>(ple_layers[0]);
        c.ngram_size = meta_int<uint32_t>(f, p + "ple.ngram_size");
        c.heads_per_ngram = meta_int<uint32_t>(f, p + "ple.heads_per_ngram");
        c.ple_conv_kernel = meta_int<uint32_t>(f, p + "ple.conv_kernel");
        c.ple_eos = meta_int<int32_t>(f, p + "ple.eos_token_id");
        c.ple_row_dim = meta_int<uint32_t>(f, p + "embedding_length_per_layer_input");
        if (!f.get_arr_i64(p + "ple.layer_multipliers", c.ple_mult) ||
            !f.get_arr_i64(p + "ple.head_offsets", c.ple_head_off) ||
            !f.get_arr_i64(p + "ple.head_vocab_sizes", c.ple_head_vocab))
            throw std::runtime_error("missing PLE hash constants");
        const uint32_t heads = (c.ngram_size - 1) * c.heads_per_ngram;
        if (heads > 64) throw std::runtime_error("too many PLE heads");
        if (c.ngram_size != 3 || c.ple_mult.size() != c.ngram_size || c.ple_head_off.size() != heads ||
            c.ple_head_vocab.size() != heads || heads * c.ple_row_dim != c.n_embd)
            throw std::runtime_error("unsupported PLE configuration");
    }
}

void Model::Impl::bind() {
    ModelConfig& c = cfg;
    const uint64_t D = c.n_embd, HD = D * c.hc;

    const Tensor& te = need("token_embd.weight");
    if (te.ndim != 2 || te.dim[0] != D) throw std::runtime_error("token_embd.weight has an unexpected shape");
    c.n_vocab = static_cast<uint32_t>(te.dim[1]);
    tok_embd = mat_from(te);
    output = mat("output.weight", c.n_vocab, D);
    out_hc = hc("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", 0);

    const uint64_t key_dim = uint64_t(c.gdn_k_heads) * c.gdn_head_dim;
    const uint64_t val_dim = uint64_t(c.gdn_v_heads) * c.gdn_head_dim;
    const uint64_t conv_dim = 2 * key_dim + val_dim;
    const uint64_t q_dim = uint64_t(c.n_head) * c.head_dim;
    const uint64_t kv_dim = uint64_t(c.n_head_kv) * c.head_dim;

    layers.resize(c.n_layer);
    for (uint32_t l = 0; l < c.n_layer; l++) {
        LayerW& L = layers[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        L.recurrent = c.recurrent[l];
        if (!find(b + "hc_attn_down_inject.weight"))
            throw std::runtime_error("this GGUF stores the hyper-connection down/inject weights separately "
                                     "(pre-quantized source layout), which is not supported; use a standard quant");
        L.hc_attn = hc(b + "hc_attn_norm.weight", b + "hc_attn_down_inject.weight", b + "hc_attn_up.weight", c.hc);
        L.hc_ffn = hc(b + "hc_ffn_norm.weight", b + "hc_ffn_down_inject.weight", b + "hc_ffn_up.weight", c.hc);

        if (L.recurrent) {
            L.qkv_gate = mat(b + "attn_qkv_gate.weight", conv_dim + val_dim, D);
            L.beta_alpha = mat(b + "ssm_beta_alpha.weight", 2 * c.gdn_v_heads, D);
            L.ssm_out = mat(b + "ssm_out.weight", D, val_dim);
            L.conv_w = vec(b + "ssm_conv1d.weight", conv_dim * c.gdn_conv_kernel);
            L.ssm_a = vec(b + "ssm_a", c.gdn_v_heads);
            L.ssm_dt = vec(b + "ssm_dt.bias", c.gdn_v_heads);
            L.ssm_norm = vec(b + "ssm_norm.weight", c.gdn_head_dim);
        } else {
            L.attn_q = mat(b + "attn_q.weight", 2 * q_dim, D);
            L.attn_k = mat(b + "attn_k.weight", kv_dim, D);
            L.attn_v = mat(b + "attn_v.weight", kv_dim, D);
            L.attn_o = mat(b + "attn_output.weight", D, q_dim);
            L.q_norm = vec(b + "attn_q_norm.weight", c.head_dim);
            L.k_norm = vec(b + "attn_k_norm.weight", c.head_dim);
            L.idx_q = mat(b + "indexer.q_proj.weight", uint64_t(c.idx_heads) * c.idx_dim, D);
            L.idx_k = mat(b + "indexer.k_proj.weight", c.idx_dim, D);
            L.idx_q_norm = vec(b + "indexer.q_norm.weight", c.idx_dim);
            L.idx_k_norm = vec(b + "indexer.k_norm.weight", c.idx_dim);
        }

        L.router = mat(b + "ffn_gate_inp.weight", c.n_expert, D);
        L.shexp_gate = vec(b + "ffn_gate_inp_shexp.weight", D);
        L.gate_exps = stack(b + "ffn_gate_exps.weight", c.n_expert, c.n_ff_exp, D);
        L.up_exps = stack(b + "ffn_up_exps.weight", c.n_expert, c.n_ff_exp, D);
        L.down_exps = stack(b + "ffn_down_exps.weight", c.n_expert, D, c.n_ff_exp);
        L.sh_gate = mat(b + "ffn_gate_shexp.weight", c.n_ff_shexp, D);
        L.sh_up = mat(b + "ffn_up_shexp.weight", c.n_ff_shexp, D);
        L.sh_down = mat(b + "ffn_down_shexp.weight", D, c.n_ff_shexp);

        if (static_cast<int32_t>(l) == c.ple_layer) {
            L.has_ple = true;
            L.ple_key = mat(b + "ple_key.weight", HD, D);
            L.ple_value = mat(b + "ple_value.weight", D, D);
            L.ple_norm_key = vec(b + "ple_norm_key.weight", HD);
            L.ple_norm_query = vec(b + "ple_norm_query.weight", HD);
            L.ple_norm_conv = vec(b + "ple_norm_conv.weight", HD);
            L.ple_conv_w = vec(b + "ple_conv1d.weight", HD * c.ple_conv_kernel);
        }
    }

    if (c.ple_layer >= 0) {
        const Tensor& t = need("per_layer_token_embd.weight");
        uint64_t rows = static_cast<uint64_t>(c.ple_head_off.back() + c.ple_head_vocab.back());
        if (t.ndim != 2 || t.dim[0] != c.ple_row_dim || t.dim[1] < rows)
            throw std::runtime_error("per_layer_token_embd.weight has an unexpected shape");
        if (t.dim[1] > 0xffffffffull) throw std::runtime_error("n-gram table has too many rows");
        ple_table = mat_from(t);
        ple_table_tensor = &t;
        for (auto& f : files)
            if (t.data >= f->base() && t.data < f->base() + f->size()) {
                ple_fd = f->fd();
                ple_file_off = static_cast<uint64_t>(t.data - f->base());
            }
        // Rows are read at random, a handful per token: disable read-ahead for the table.
        const uintptr_t page = 16384;
        uintptr_t a0 = reinterpret_cast<uintptr_t>(t.data) & ~(page - 1);
        uintptr_t a1 = (reinterpret_cast<uintptr_t>(t.data) + t.nbytes + page - 1) & ~(page - 1);
        madvise(reinterpret_cast<void*>(a0), a1 - a0, MADV_RANDOM);
    }

    weight_bytes = 0;
    for (auto& f : files)
        for (const Tensor& t : f->tensors())
            if (&t != ple_table_tensor) weight_bytes += t.nbytes;
}

Model::Model() : impl_(new Impl) {}
Model::~Model() = default;

std::unique_ptr<Model> Model::load(const std::vector<std::string>& paths_in, std::string* err) {
    std::unique_ptr<Model> m(new Model());
    Impl& im = *m->impl_;
    try {
        std::vector<std::string> paths = paths_in;
        if (paths.empty()) throw std::runtime_error("no model file given");
        // Discover split siblings "<stem>-NNNNN-of-MMMMM.gguf".
        {
            const std::string& p0 = paths[0];
            size_t of = p0.rfind("-of-");
            if (of != std::string::npos && of >= 6 && p0.size() == of + 4 + 5 + 5 && p0.compare(p0.size() - 5, 5, ".gguf") == 0) {
                int total = std::atoi(p0.substr(of + 4, 5).c_str());
                std::string stem = p0.substr(0, of - 5);
                for (int i = 1; i <= total; i++) {
                    char buf[32];
                    snprintf(buf, sizeof buf, "%05d-of-%05d.gguf", i, total);
                    std::string sib = stem + buf;
                    if (std::find(paths.begin(), paths.end(), sib) != paths.end()) continue;
                    struct stat st;
                    if (stat(sib.c_str(), &st) == 0) paths.push_back(sib);
                }
            }
        }
        for (const std::string& p : paths) {
            std::string e;
            auto f = GGUFFile::open(p, &e);
            if (!f) throw std::runtime_error(e);
            im.files.push_back(std::move(f));
        }
        im.load_config();
        im.bind();
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return nullptr;
    }
    return m;
}

const ModelConfig& Model::cfg() const { return impl_->cfg; }
const GGUFFile& Model::meta_file() const { return *impl_->meta; }
uint64_t Model::weight_bytes() const { return impl_->weight_bytes; }

void Model::prefault(ThreadPool& tp) const {
    struct Range { const uint8_t* p; uint64_t n; };
    std::vector<Range> ranges;
    const uint64_t chunk = 32ull << 20;
    for (auto& f : impl_->files)
        for (const Tensor& t : f->tensors()) {
            if (&t == impl_->ple_table_tensor) continue;
            for (uint64_t o = 0; o < t.nbytes; o += chunk) ranges.push_back({t.data + o, std::min(chunk, t.nbytes - o)});
        }
    std::vector<uint64_t> sink(tp.size(), 0);
    tp.parallel_for(static_cast<uint32_t>(ranges.size()), [&](uint32_t i, int tid) {
        const Range& r = ranges[i];
        uint64_t s = 0;
        for (uint64_t o = 0; o < r.n; o += 4096) s += r.p[o];
        sink[tid] += s;
    });
}

void Model::prefault_background() const {
    const uint64_t chunk = 8ull << 20;
    uint64_t sink = 0;
    for (auto& f : impl_->files)
        for (const Tensor& t : f->tensors()) {
            if (&t == impl_->ple_table_tensor) continue;
            for (uint64_t o = 0; o < t.nbytes; o += chunk) {
                if (impl_->stop_bg.load(std::memory_order_relaxed)) return;
                const uint64_t n = std::min(chunk, t.nbytes - o);
                for (uint64_t i = 0; i < n; i += 4096) sink += t.data[o + i];
            }
        }
    (void)sink;
}

void Model::stop_background() const { impl_->stop_bg.store(true); }

bool Model::lock_memory() const {
    bool ok = true;
    const uintptr_t page = 16384;
    for (auto& f : impl_->files)
        for (const Tensor& t : f->tensors()) {
            if (&t == impl_->ple_table_tensor) continue;
            uintptr_t a0 = reinterpret_cast<uintptr_t>(t.data) & ~(page - 1);
            uintptr_t a1 = (reinterpret_cast<uintptr_t>(t.data) + t.nbytes + page - 1) & ~(page - 1);
            if (mlock(reinterpret_cast<void*>(a0), a1 - a0) != 0) ok = false;
        }
    return ok;
}

// ============================================================================================
// Context
// ============================================================================================

struct Context::Snapshot {
    uint64_t epoch = 0;
    uint32_t n_past = 0;
    int32_t tok1 = 0, tok2 = 0;
    std::vector<std::vector<float>> gdn_S, gdn_hist, attn_tail;
    std::vector<uint32_t> gdn_head, attn_tail_n;
    std::vector<float> ple_hist;
    uint32_t ple_head = 0;
};

struct Context::Impl {
    const Model::Impl& m;
    const ModelConfig& c;
    ThreadPool& tp;
    Profile prof;
    DebugFn dbg = nullptr;
    void* dbg_ud = nullptr;

    uint32_t n_past = 0;
    uint64_t epoch = 0;          // bumped by reset(); snapshots of older epochs are invalid
    int32_t tok1 = 0, tok2 = 0;  // previous two tokens (n-gram context)
    uint32_t batch_size = 1024;  // most tokens per layer pass when several tokens are fed at once

    // All scratch buffers hold `cap` tokens, token-major: buf[b * stride + i].
    uint32_t cap = 0;

    // residual streams and hyper-connection scratch
    FBuf hc, normed, mixm, hc_t, hc_u, mixed, out, emb, inj;

    // Gated DeltaNet
    struct Gdn {
        FBuf S;     // [v_head][k_dim][v_dim] associative memory
        FBuf hist;  // ring of the last (kernel - 1) conv inputs
        uint32_t head = 0;  // ring slot holding the oldest input
    };
    std::vector<Gdn> gdn;
    FBuf qkvz, ba, conv_out, gdn_o;

    // Sparse attention
    struct Attn {
        std::vector<std::vector<float>> K, V;  // per kv head: [token][head_dim]
        std::vector<float> pooled;             // compressed indexer keys: [block][idx_dim]
        FBuf tail;                             // running sum of raw indexer keys of the open block
        uint32_t tail_n = 0;
    };
    std::vector<Attn> attn;
    FBuf qg, kcur, vcur, iq, ik, qn, oh, iqn, itmp, rcos, rsin;
    std::vector<FBuf> thr_scores;
    FBuf a_sc, a_out, a_vt;                  // batched attention: scores/weights, mixed values, values transposed
    std::vector<const float*> a_q;           // ... and the query vectors by pointer
    std::vector<std::vector<uint32_t>> sel;  // per batch token: attended positions when sparse
    std::vector<uint8_t> sel_full;           // per batch token: 1 = attend to the whole prefix
    std::vector<std::pair<float, uint32_t>> grp;
    std::vector<float> inv_freq, rcos2, rsin2;

    // Mixture of experts
    struct Slot {
        uint32_t expert, b, k;
    };
    FBuf rl, sg, su, sh_h, sd, xg, eg, eu, eh, ed;
    std::vector<uint32_t> top;    // [cap][n_expert_used] selected experts
    std::vector<float> topw;      // [cap][n_expert_used] their weights
    std::vector<uint32_t> order;  // scratch for the top-k selection
    std::vector<Slot> slots;      // (expert, token, k) sorted by expert
    std::vector<uint32_t> slot_of;  // [cap][n_expert_used] -> slot index
    std::vector<const float*> xrows;  // [slot] -> the slot's input vector
    std::vector<uint32_t> ecount;     // [n_expert + 1] slots per expert (counting sort)

    // One product of a parallel region: Y[b * ys + r] = W[r] . x_b for nb input vectors. The
    // vectors are X + b * xs or, when `rows` is set, rows[b]; `gather` is then where a
    // contiguous copy (stride xs) may be put for kernels that need one.
    struct Job {
        Mat W;
        const float* X = nullptr;
        size_t xs = 0;
        float* Y = nullptr;
        size_t ys = 0;
        uint32_t nb = 0;
        const float* const* rows = nullptr;
        float* gather = nullptr;
    };
    std::vector<Job> jobs;

    // Fixed-point activations (fast mode, single-token products)
    bool fast = false;
    std::vector<QAct> qpool;
    uint32_t q_used = 0;
    std::vector<const QAct*> qptr;

    // Matrix-unit (SME) products for batches: the inputs of a region are transposed once (XT)
    bool sme = false;
    std::vector<std::unique_ptr<XT>> xtpool;
    uint32_t xt_used = 0;
    struct In {  // how a job's input reaches its kernel
        const QAct* q = nullptr;   // fixed-point copy (one vector)
        const XT* t = nullptr;     // transposed copy (matrix unit)
        const float* X = nullptr;  // float vectors
    };
    std::vector<In> jin;
    struct Prep {  // an input copy to make before a region's products run
        XT* x = nullptr;                     // transposed copy of X / rows, or
        float* dst = nullptr;                // contiguous copy of rows[0 .. nb)
        const float* X = nullptr;
        size_t xs = 0;
        const float* const* rows = nullptr;
        uint32_t nb = 0;
        size_t cols = 0;
    };
    std::vector<Prep> preps;
    struct PrepTask {
        uint32_t i, k0, k1;
    };
    std::vector<PrepTask> ptasks;

    // Parallel-region planning
    struct Task {
        uint32_t job, r0, r1;
        uint32_t v0 = 0, v1 = 0;  // vector range (matrix-unit products)
    };
    std::vector<Task> tasks;
    uint32_t chunks_per_thread = 8;
    uint64_t min_chunk = 16u << 10, max_chunk = 256u << 10, serial_work = 48u << 10;
    uint64_t min_cost = 1u << 20;  // smallest task of a matrix-unit region (see neon_cost)

    // PLE
    FBuf ple_emb, ple_key, ple_val, ple_keyn, ple_qn, ple_gv, ple_gvn, ple_y, ple_hist;
    uint32_t ple_head = 0;
    std::vector<uint32_t> ple_rows;  // [cap][heads]

    // derived sizes
    uint32_t D, H, HD, R, TW;                       // n_embd, streams, H*D, hc rank, R + H
    uint32_t KH, VH, hk, CK, key_dim, val_dim, conv_dim, QZ;  // Gated DeltaNet
    uint32_t NH, NKV, hd, QG, KVW, IH, idim, IQ, half;        // attention / indexer
    uint32_t E, KU, F, Fs;                          // experts
    uint32_t ple_heads = 0, ple_slots = 0;

    Impl(const Model& model, ThreadPool& pool) : m(model.impl()), c(m.cfg), tp(pool) {
        D = c.n_embd; H = c.hc; HD = D * H; R = c.hc_rank; TW = R + H;
        KH = c.gdn_k_heads; VH = c.gdn_v_heads; hk = c.gdn_head_dim; CK = c.gdn_conv_kernel;
        key_dim = KH * hk; val_dim = VH * hk; conv_dim = 2 * key_dim + val_dim; QZ = conv_dim + val_dim;
        NH = c.n_head; NKV = c.n_head_kv; hd = c.head_dim; QG = 2 * hd * NH; KVW = hd * NKV;
        IH = c.idx_heads; idim = c.idx_dim; IQ = IH * idim; half = c.rope_dim / 2;
        E = c.n_expert; KU = c.n_expert_used; F = c.n_ff_exp; Fs = c.n_ff_shexp;
        if (H > 16) fatal("too many hyper-connection streams");
        if (hk > 256) fatal("Gated DeltaNet head dimension too large");
        if (hd > 512) fatal("attention head dimension too large");
        if (CK < 2 || CK > 8) fatal("unsupported Gated DeltaNet conv kernel");

        gdn.resize(c.n_layer);
        attn.resize(c.n_layer);
        for (uint32_t l = 0; l < c.n_layer; l++) {
            if (c.recurrent[l]) {
                gdn[l].S.resize(size_t(VH) * hk * hk);
                gdn[l].hist.resize(size_t(CK - 1) * conv_dim);
            } else {
                attn[l].K.resize(NKV);
                attn[l].V.resize(NKV);
                attn[l].tail.resize(idim);
            }
        }
        thr_scores.resize(tp.size());
        inv_freq.resize(half); rcos2.resize(half); rsin2.resize(half);
        for (uint32_t i = 0; i < half; i++)
            inv_freq[i] = 1.0f / std::pow(c.rope_theta, static_cast<float>(2 * i) / static_cast<float>(c.rope_dim));
        emb.resize(D); itmp.resize(idim);
        order.resize(E);
        if (c.ple_layer >= 0) {
            ple_heads = (c.ngram_size - 1) * c.heads_per_ngram;
            ple_slots = (c.ple_conv_kernel - 1) * c.ngram_size;
            if (c.ple_conv_kernel < 2 || c.ple_conv_kernel > 8) fatal("unsupported PLE conv kernel");
            ple_hist.resize(size_t(ple_slots) * HD);
        }
        qpool.resize(2 * KU + 16);
        ecount.resize(E + 1);
        sme = sme_available();
        register_hints();
        ensure(1);
        reset();
    }

    // Grows the per-token scratch buffers to hold a batch of B tokens.
    void ensure(uint32_t B) {
        if (B <= cap) return;
        // the residual streams carry state between calls only within one forward(), so
        // reallocating between calls is safe
        cap = B;
        const size_t b = B;
        hc.resize(b * HD); normed.resize(b * HD); mixm.resize(b * HD);
        hc_t.resize(b * TW); hc_u.resize(b * R); mixed.resize(b * D); out.resize(b * D); inj.resize(b * H);
        qkvz.resize(b * QZ); ba.resize(b * 2 * VH); conv_out.resize(b * conv_dim); gdn_o.resize(b * val_dim);
        qg.resize(b * QG); kcur.resize(b * KVW); vcur.resize(b * KVW); iq.resize(b * IQ); ik.resize(b * idim);
        qn.resize(b * NH * hd); oh.resize(b * NH * hd); iqn.resize(b * IQ);
        rcos.resize(b * half); rsin.resize(b * half);
        sel.resize(B); sel_full.resize(B);
        rl.resize(b * E); sg.resize(b * Fs); su.resize(b * Fs); sh_h.resize(b * Fs); sd.resize(b * D);
        xg.resize(b * KU * D); eg.resize(b * KU * F); eu.resize(b * KU * F); eh.resize(b * KU * F);
        ed.resize(b * KU * D);
        top.resize(b * KU); topw.resize(b * KU); slot_of.resize(b * KU);
        slots.resize(b * KU); xrows.resize(b * KU);
        jobs.resize(2 * b * KU + 8);
        if (c.ple_layer >= 0) {
            ple_emb.resize(b * D); ple_key.resize(b * HD); ple_val.resize(b * D);
            ple_keyn.resize(HD); ple_qn.resize(HD); ple_gv.resize(HD); ple_y.resize(HD);
            ple_gvn.resize(b * HD);
            ple_rows.resize(b * ple_heads);
        }
    }

    std::shared_ptr<const Snapshot> save() const {
        auto sp = std::make_shared<Snapshot>();
        Snapshot& s = *sp;
        s.epoch = epoch; s.n_past = n_past; s.tok1 = tok1; s.tok2 = tok2;
        s.gdn_S.resize(c.n_layer); s.gdn_hist.resize(c.n_layer); s.attn_tail.resize(c.n_layer);
        s.gdn_head.resize(c.n_layer); s.attn_tail_n.resize(c.n_layer);
        for (uint32_t l = 0; l < c.n_layer; l++) {
            if (c.recurrent[l]) {
                s.gdn_S[l].assign(gdn[l].S.p, gdn[l].S.p + gdn[l].S.n);
                s.gdn_hist[l].assign(gdn[l].hist.p, gdn[l].hist.p + gdn[l].hist.n);
                s.gdn_head[l] = gdn[l].head;
            } else {
                s.attn_tail[l].assign(attn[l].tail.p, attn[l].tail.p + attn[l].tail.n);
                s.attn_tail_n[l] = attn[l].tail_n;
            }
        }
        s.ple_hist.assign(ple_hist.p, ple_hist.p + ple_hist.n);
        s.ple_head = ple_head;
        return sp;
    }

    // Rewinds to the snapshot's position. Attention caches are append-only, so truncating them
    // restores their earlier contents exactly.
    bool restore(const Snapshot& s) {
        if (s.epoch != epoch || s.n_past > n_past) return false;
        n_past = s.n_past; tok1 = s.tok1; tok2 = s.tok2;
        for (uint32_t l = 0; l < c.n_layer; l++) {
            if (c.recurrent[l]) {
                std::memcpy(gdn[l].S.p, s.gdn_S[l].data(), s.gdn_S[l].size() * sizeof(float));
                std::memcpy(gdn[l].hist.p, s.gdn_hist[l].data(), s.gdn_hist[l].size() * sizeof(float));
                gdn[l].head = s.gdn_head[l];
            } else {
                for (auto& k : attn[l].K) k.resize(size_t(n_past) * hd);
                for (auto& v : attn[l].V) v.resize(size_t(n_past) * hd);
                attn[l].pooled.resize(size_t(n_past / c.idx_ratio) * idim);
                std::memcpy(attn[l].tail.p, s.attn_tail[l].data(), s.attn_tail[l].size() * sizeof(float));
                attn[l].tail_n = s.attn_tail_n[l];
            }
        }
        if (!s.ple_hist.empty()) std::memcpy(ple_hist.p, s.ple_hist.data(), s.ple_hist.size() * sizeof(float));
        ple_head = s.ple_head;
        return true;
    }

    void reset() {
        n_past = 0;
        epoch++;
        tok1 = tok2 = c.ple_eos;
        for (auto& g : gdn) { g.S.zero(); g.hist.zero(); g.head = 0; }
        for (auto& a : attn) {
            for (auto& k : a.K) k.clear();
            for (auto& v : a.V) v.clear();
            a.pooled.clear();
            a.tail.zero();
            a.tail_n = 0;
        }
        ple_hist.zero();
        ple_head = 0;
    }

    void debug(const char* name, int layer, const float* p, size_t n) {
        if (dbg) dbg(dbg_ud, name, layer, p, n);
    }

    // Runs f(b) for every token of the batch, in parallel when there is more than one.
    template <class Fn>
    void each_token(uint32_t b0, uint32_t B, Fn&& f) {
        if (B - b0 == 1) {
            f(b0);
            return;
        }
        tp.parallel_for(B - b0, [&](uint32_t i, int) { f(b0 + i); });
    }

    // Work per parallel task for a region of `total` weight-bytes-times-vectors: several tasks
    // per thread, so that the cores (which differ in speed) finish together, within bounds
    // that keep the per-task overhead negligible.
    uint64_t chunk_work(uint64_t total) const {
        return std::clamp<uint64_t>(total / (uint64_t(tp.size()) * chunks_per_thread), min_chunk, max_chunk);
    }
    // Rows per task for W applied to nb vectors, given the region's work per task.
    static uint32_t rows_per_task(const Mat& W, uint32_t nb, uint64_t chunk) {
        uint64_t r = chunk / (std::max<uint64_t>(1, W.row_bytes) * std::max<uint32_t>(1, nb));
        if (nb > 8) r = std::max<uint64_t>(r, 16);  // batched kernels amortise their setup over rows
        r = std::clamp<uint64_t>(r, 4, std::max<uint32_t>(W.rows, 4));
        return static_cast<uint32_t>(r & ~uint64_t(3));
    }
    uint32_t chunk_rows(const Mat& W, uint32_t nb) const {
        return rows_per_task(W, nb, chunk_work(W.nbytes() * std::max<uint32_t>(1, nb)));
    }

    // Fixed-point copy of one activation vector for the integer kernels, or null when the
    // float path applies (exact mode, batches, unsupported sizes). Copies stay valid until the
    // next q_begin().
    void q_begin() { q_used = 0; }
    const QAct* qact(const float* x, size_t n, uint32_t nb) {
        if (!fast || nb != 1 || (n & 255) != 0 || q_used == qpool.size()) return nullptr;
        QAct& q = qpool[q_used++];
        quantize_act(x, n, q);
        return &q;
    }
    // Rows [r0, r1) of W times the activations: fixed-point when `q` is set, float otherwise.
    static void mm(const Mat& W, const QAct* q, const float* X, size_t xs, float* Y, size_t ys, uint32_t nb,
                   uint32_t r0, uint32_t r1) {
        if (q) matvec_q(W, *q, Y, r0, r1);
        else matmat(W, X, xs, Y, ys, nb, r0, r1);
    }
    // ---- read-ahead hints ---------------------------------------------------------------------
    // When one token is fed, the serial work between two products (norms, activations, top-k)
    // takes microseconds during which every other core idles. Each product therefore names the
    // weights of the product that follows it, and workers that finish early start reading them
    // (ThreadPool::add_hint / hint_next). The ids are registered once per context.
    struct LayerHints {
        int mixer = 0;   // first product of the sequence mixer   (after the attention-side hc read)
        int mix_out = 0; // its output projection                  (after the projections / state update)
        int state = 0;   // the DeltaNet memories                  (after the DeltaNet projections)
        int hc_ffn = 0;  // hc read before the MoE                 (after the mixer's output projection)
        int route = 0;   // router + shared expert input           (after the MoE-side hc read)
        int next = 0;    // whatever the next layer starts with    (after the expert down projections)
        int ple_next = 0;  // attention-side hc read               (after the n-gram projections)
        int attn_down = 0, attn_up = 0, ffn_up = 0;  // the hc reads' own matrices
    };
    std::vector<LayerHints> lhint;
    int hint_head = 0, hint_first = 0, hint_out_down = 0, hint_out_up = 0;
    bool single = false;  // the current pass feeds a single token on several threads
    bool injected = false;  // the stage just run has already written its output into the streams
    bool hints = false;   // ... and read-ahead hints are in use
    int add_hint(std::initializer_list<const Mat*> ws) {
        ThreadPool::Span sp[8];
        int k = 0;
        for (const Mat* w : ws)
            if (w && w->data && w->rows && k < 8) sp[k++] = {w->data, size_t(w->nbytes())};
        return tp.add_hint(sp, k);
    }
    void register_hints() {
        lhint.resize(c.n_layer);
        for (uint32_t l = 0; l < c.n_layer; l++) {
            const LayerW& L = m.layers[l];
            LayerHints& h = lhint[l];
            if (L.recurrent) {
                h.mixer = add_hint({&L.qkv_gate, &L.beta_alpha});
                h.mix_out = add_hint({&L.ssm_out});
                const ThreadPool::Span sp{gdn[l].S.p, gdn[l].S.n * sizeof(float)};
                h.state = tp.add_hint(&sp, 1);
            } else {
                h.mixer = add_hint({&L.attn_q, &L.attn_k, &L.attn_v, &L.idx_q, &L.idx_k});
                h.mix_out = add_hint({&L.attn_o});
            }
            h.hc_ffn = add_hint({&L.hc_ffn.down});
            h.attn_down = add_hint({&L.hc_attn.down});
            h.attn_up = add_hint({&L.hc_attn.up});
            h.ffn_up = add_hint({&L.hc_ffn.up});
            h.route = add_hint({&L.router, &L.sh_gate, &L.sh_up});
            if (L.has_ple) h.ple_next = add_hint({&L.hc_attn.down});
            if (l + 1 < c.n_layer) {
                const LayerW& N = m.layers[l + 1];
                h.next = N.has_ple ? add_hint({&N.ple_key, &N.ple_value}) : add_hint({&N.hc_attn.down});
            } else {
                h.next = add_hint({&m.out_hc.down});
            }
        }
        hint_head = add_hint({&m.output});
        hint_first = add_hint({&m.layers[0].hc_attn.down});
        hint_out_down = add_hint({&m.out_hc.down});
        hint_out_up = add_hint({&m.out_hc.up});
    }
    int after_stage = 0;  // hint for the last product of the stage being run
    // Attaches hint `id` to the next parallel region.
    void then(int id) {
        if (hints) tp.hint_next(id);
    }

    // ---- batches on the matrix unit ------------------------------------------------------------
    // Whether nb vectors against W are faster on the matrix unit than in the NEON batch kernel
    // (measured crossovers; below them a 16-vector tile is too empty to pay for the row panel).
    bool sme_wins(const Mat& W, uint32_t nb) const {
        if (!sme) return false;
        if (W.type == GType::Q6_K) return nb >= 12;
        if (W.type == GType::F32 || W.rows < 512) return nb >= 32;
        return nb >= 16;
    }
    // Relative cost of one row of W against nb vectors in the two batch kernels (unit: one
    // multiply-add of the NEON kernel), fitted to their measured throughput.
    static uint64_t neon_cost(const Mat& W, uint32_t nb) { return uint64_t(W.cols) * (5 + nb + nb / 4); }
    static uint64_t sme_cost(const Mat& W, uint32_t nb) { return uint64_t(W.cols) * (10 + ((nb + 15) & ~15u) / 2); }
    // Rows per task for a region that is one matrix on the matrix unit. Narrow batches use the
    // kernel's 4-row-group tile layout, so their tasks are whole 64-row panels.
    static uint32_t sme_unit(uint32_t nb) { return nb <= 32 ? 64 : 16; }
    uint32_t sme_rows(const Mat& W, uint32_t nb, uint64_t target = 0) const {
        const uint64_t cr = sme_cost(W, nb);
        if (!target) target = std::max<uint64_t>(uint64_t(W.rows) * cr / (uint64_t(tp.size()) * chunks_per_thread), min_cost);
        const uint32_t unit = sme_unit(nb);
        const uint64_t r = std::max<uint64_t>(unit, target / cr / unit * unit);
        return static_cast<uint32_t>(std::min<uint64_t>(r, (uint64_t(W.rows) + unit - 1) / unit * unit));
    }

    // Input copies for the next region: prep_reset(), any number of prep_xt() / prep_gather(),
    // then prep_run() makes them all in one parallel region. Copies stay valid until the next
    // prep_reset().
    void prep_reset() {
        preps.clear();
        xt_used = 0;
    }
    const XT* prep_xt(const float* X, size_t xs, const float* const* rows, size_t cols, uint32_t nb) {
        if (xt_used == xtpool.size()) xtpool.emplace_back(new XT);
        XT* x = xtpool[xt_used++].get();
        xt_begin(*x, cols, nb);
        preps.push_back({x, nullptr, X, xs, rows, nb, cols});
        return x;
    }
    void prep_gather(const float* const* rows, float* dst, size_t xs, size_t cols, uint32_t nb) {
        preps.push_back({nullptr, dst, nullptr, xs, rows, nb, cols});
    }
    void prep_run() {
        if (preps.empty()) return;
        ptasks.clear();
        const uint32_t per_task = 16u << 10;  // floats
        for (uint32_t i = 0; i < preps.size(); i++) {
            const Prep& p = preps[i];
            // a transposed copy is cut by columns, a gathered one by vectors
            const uint32_t n = p.x ? static_cast<uint32_t>(p.cols) : p.nb;
            const uint32_t width = p.x ? std::max<uint32_t>(16, p.x->nbp) : static_cast<uint32_t>(p.cols);
            const uint32_t per = p.x ? std::max<uint32_t>(16, (per_task / width) & ~3u) : std::max<uint32_t>(1, per_task / width);
            for (uint32_t k0 = 0; k0 < n; k0 += per) ptasks.push_back({i, k0, std::min(n, k0 + per)});
        }
        auto run = [&](const PrepTask& t) {
            const Prep& p = preps[t.i];
            if (p.x) {
                if (p.rows) xt_range_rows(p.rows, *p.x, t.k0, t.k1);
                else xt_range(p.X, p.xs, *p.x, t.k0, t.k1);
            } else {
                for (uint32_t b = t.k0; b < t.k1; b++) std::memcpy(p.dst + size_t(b) * p.xs, p.rows[b], p.cols * sizeof(float));
            }
        };
        if (ptasks.size() == 1 || tp.size() == 1) {
            for (const PrepTask& t : ptasks) run(t);
        } else {
            tp.parallel_for(static_cast<uint32_t>(ptasks.size()), [&](uint32_t t, int) { run(ptasks[t]); });
        }
    }
    // A transposed copy of one batch for a region with a single input, or null when the
    // matrix unit does not pay for W.
    const XT* xact(const Mat& W, const float* X, size_t xs, uint32_t nb) {
        if (!sme_wins(W, nb)) return nullptr;
        prep_reset();
        const XT* x = prep_xt(X, xs, nullptr, W.cols, nb);
        prep_run();
        return x;
    }

    static bool same_input(const Job& a, const Job& b) {
        if (a.W.cols != b.W.cols || a.nb != b.nb || a.rows != b.rows) return false;
        return a.rows ? a.gather == b.gather : (a.X == b.X && a.xs == b.xs);
    }

    // Runs the products of one parallel region: the rows of every job are cut into tasks of
    // similar work. In fast mode single-token products go through the fixed-point kernels;
    // wide batches go to the matrix unit. An input shared between jobs is converted once.
    // `hint` names what the caller's next region will read (see above).
    void run_jobs(const Job* jb, int n, int hint = 0) {
        if (n <= 0) return;
        if (jin.size() < size_t(n)) jin.resize(n);
        bool q = fast;
        for (int i = 0; q && i < n; i++) q = jb[i].nb == 1 && !jb[i].rows;
        if (q) {
            q_begin();
            for (int i = 0; q && i < n; i++) {
                const QAct* a = nullptr;
                for (int j = 0; j < i && !a; j++)
                    if (jb[j].X == jb[i].X && jb[j].W.cols == jb[i].W.cols) a = jin[j].q;
                if (!a) a = qact(jb[i].X, jb[i].W.cols, 1);
                if (!a) q = false;
                jin[i] = In{a, nullptr, jb[i].X};
            }
        }
        bool any_x = false;
        if (!q) {
            // float inputs: transposed for the matrix unit where that is faster, otherwise as
            // they are (gathered first when given by pointer)
            prep_reset();
            for (int i = 0; i < n; i++) {
                const Job& j = jb[i];
                In in{nullptr, nullptr, j.X};
                const int lo = std::max(0, i - 8);
                if (sme_wins(j.W, j.nb)) {
                    for (int p = i - 1; p >= lo && !in.t; p--)
                        if (jin[p].t && same_input(jb[p], j)) in.t = jin[p].t;
                    if (!in.t) in.t = prep_xt(j.X, j.xs, j.rows, j.W.cols, j.nb);
                    any_x = true;
                } else if (j.rows) {
                    if (j.nb == 1) {
                        in.X = j.rows[0];
                    } else {
                        bool have = false;
                        for (int p = i - 1; p >= lo && !have; p--) have = !jin[p].t && jb[p].rows && same_input(jb[p], j);
                        if (!have) prep_gather(j.rows, j.gather, j.xs, j.W.cols, j.nb);
                        in.X = j.gather;
                    }
                }
                jin[i] = in;
            }
            prep_run();
        }
        auto run = [&](const Task& t) {
            const Job& j = jb[t.job];
            const In& in = jin[t.job];
            if (in.t) matmat_sme(j.W, *in.t, j.Y, j.ys, t.r0, t.r1, t.v0, t.v1);
            else if (in.q) matvec_q(j.W, *in.q, j.Y, t.r0, t.r1);
            else matmat(j.W, in.X, j.xs, j.Y, j.ys, j.nb, t.r0, t.r1);
        };
        tasks.clear();
        if (!any_x) {
            uint64_t total = 0;
            for (int i = 0; i < n; i++) total += jb[i].W.nbytes() * std::max<uint32_t>(1, jb[i].nb);
            if (total <= serial_work || tp.size() == 1) {
                for (int i = 0; i < n; i++) run(Task{uint32_t(i), 0, jb[i].W.rows});
                return;
            }
            const uint64_t chunk = chunk_work(total);
            for (int i = 0; i < n; i++) {
                const uint32_t rpt = rows_per_task(jb[i].W, jb[i].nb, chunk), rows = jb[i].W.rows;
                for (uint32_t r0 = 0; r0 < rows; r0 += rpt) tasks.push_back({uint32_t(i), r0, std::min(rows, r0 + rpt)});
            }
        } else {
            // a region with matrix-unit products: tasks of similar estimated cost. Matrices
            // with too few rows to fill their share of the tasks are also cut by vectors.
            uint64_t total = 0;
            for (int i = 0; i < n; i++)
                total += uint64_t(jb[i].W.rows) * (jin[i].t ? sme_cost(jb[i].W, jb[i].nb) : neon_cost(jb[i].W, jb[i].nb));
            const uint64_t target = std::max<uint64_t>(total / (uint64_t(tp.size()) * chunks_per_thread), min_cost);
            for (int i = 0; i < n; i++) {
                const Mat& W = jb[i].W;
                const uint32_t rows = W.rows, nb = jb[i].nb;
                if (!rows || !nb) continue;
                if (!jin[i].t) {
                    uint64_t r = std::max<uint64_t>(target / neon_cost(W, nb), nb > 8 ? 16 : 4);
                    r = std::min<uint64_t>(r, std::max<uint32_t>(rows, 4)) & ~uint64_t(3);
                    for (uint32_t r0 = 0; r0 < rows; r0 += uint32_t(r)) tasks.push_back({uint32_t(i), r0, std::min(rows, r0 + uint32_t(r))});
                    continue;
                }
                const uint32_t rpt = sme_rows(W, nb, target), row_tasks = (rows + rpt - 1) / rpt;
                const uint64_t want = uint64_t(rows) * sme_cost(W, nb) / target;
                uint32_t vpt = nb;
                if (row_tasks < want && nb >= 128) {
                    const uint32_t parts = static_cast<uint32_t>(std::min<uint64_t>((want + row_tasks - 1) / row_tasks, nb / 64));
                    vpt = ((nb + parts - 1) / parts + 63) & ~63u;
                }
                for (uint32_t v0 = 0; v0 < nb; v0 += vpt)
                    for (uint32_t r0 = 0; r0 < rows; r0 += rpt)
                        tasks.push_back({uint32_t(i), r0, std::min(rows, r0 + rpt), v0, std::min(nb, v0 + vpt)});
            }
            if (tasks.size() <= 1 || tp.size() == 1) {
                for (const Task& t : tasks) run(t);
                return;
            }
        }
        then(hint);
        tp.parallel_for(static_cast<uint32_t>(tasks.size()), [&](uint32_t t, int) { run(tasks[t]); });
    }

    void rope_table(uint32_t pos, float* cs, float* sn) const {
        for (uint32_t i = 0; i < half; i++) {
            float a = static_cast<float>(pos) * inv_freq[i];
            cs[i] = std::cos(a);
            sn[i] = std::sin(a);
        }
    }
    // Rotates the first rope_dim elements of x; element i pairs with element i + rope_dim/2.
    void rope(float* x, const float* cs, const float* sn) const {
        for (uint32_t i = 0; i < half; i++) {
            float a = x[i], b = x[i + half];
            x[i] = a * cs[i] - b * sn[i];
            x[i + half] = b * cs[i] + a * sn[i];
        }
    }

    // Hyper-connection read for tokens [b0, B): mixed = mean_s sigmoid(up(silu(down(n)/hc)))_s * n_s
    // over the normalised streams n; inj[s] = 2*sigmoid(inject(n)_s / hc) are the write-back gains.
    // hint_down / hint_up name this mixer's own matrices (see the read-ahead hints).
    void hc_mix(const HcW& w, uint32_t b0, uint32_t B, int hint_down, int hint_up) {
        Tm tm(prof.hc);
        const uint32_t nb = B - b0;
        if (nb == 1 && single) {
            hc_mix1(w, b0, hint_down, hint_up);
            return;
        }
        const float inv = 1.0f / static_cast<float>(H);
        each_token(b0, B, [&](uint32_t b) {
            for (uint32_t s = 0; s < H; s++)
                rmsnorm(normed.p + size_t(b) * HD + s * D, hc.p + size_t(b) * HD + s * D, w.norm.data() + s * D, D, c.norm_eps);
        });
        Job jd{w.down, normed.p + size_t(b0) * HD, HD, hc_t.p + size_t(b0) * TW, TW, nb};
        run_jobs(&jd, 1);
        each_token(b0, B, [&](uint32_t b) {
            float* u = hc_u.p + size_t(b) * R;
            const float* t = hc_t.p + size_t(b) * TW;
            for (uint32_t i = 0; i < R; i++) u[i] = t[i] * inv;
            silu_inplace(u, R);
        });
        const XT* xu = xact(w.up, hc_u.p + size_t(b0) * R, R, nb);
        const uint32_t rpt = xu ? sme_rows(w.up, nb) : chunk_rows(w.up, nb);
        const uint32_t nt = (w.up.rows + rpt - 1) / rpt;
        q_begin();
        const QAct* qu = xu ? nullptr : qact(hc_u.p + size_t(b0) * R, R, nb);
        tp.parallel_for(nt, [&](uint32_t t, int) {
            const uint32_t r0 = t * rpt, r1 = std::min(w.up.rows, r0 + rpt);
            if (xu) matmat_sme(w.up, *xu, mixm.p + size_t(b0) * HD, HD, r0, r1);
            else mm(w.up, qu, hc_u.p + size_t(b0) * R, R, mixm.p + size_t(b0) * HD, HD, nb, r0, r1);
            // gate = sigmoid(.), applied to the normalised streams, in the same pass
            for (uint32_t b = b0; b < B; b++) {
                float* mm = mixm.p + size_t(b) * HD + r0;
                sigmoid_inplace(mm, r1 - r0);
                vmul(mm, mm, normed.p + size_t(b) * HD + r0, r1 - r0);
            }
        });
        each_token(b0, B, [&](uint32_t b) {
            stream_mean(mixed.p + size_t(b) * D, mixm.p + size_t(b) * HD, D, D, H, inv);
            const float* t = hc_t.p + size_t(b) * TW;
            for (uint32_t s = 0; s < w.n_inject; s++) inj[size_t(b) * H + s] = 2.0f * sigmoid1(t[R + s] * inv);
        });
    }

    // hc_mix for one token. Same arithmetic; the steps that would otherwise run on the calling
    // thread between the two products (normalising and converting the streams, gating and
    // averaging them) are done inside the parallel regions, by the cores that hold the data.
    void hc_mix1(const HcW& w, uint32_t b, int hint_down, int hint_up) {
        const float inv = 1.0f / static_cast<float>(H);
        float* nrm = normed.p + size_t(b) * HD;
        const float* h = hc.p + size_t(b) * HD;
        // normalise the streams and convert them for the integer kernels: one task per stream
        q_begin();
        QAct* qn = nullptr;
        if (fast && (D & 255) == 0 && q_used < qpool.size()) {
            qn = &qpool[q_used++];
            quantize_act_begin(*qn, HD);
        }
        then(hint_down);
        tp.parallel_for(H, [&](uint32_t s, int) {
            rmsnorm(nrm + s * D, h + s * D, w.norm.data() + s * D, D, c.norm_eps);
            if (qn) quantize_act_range(nrm, *qn, size_t(s) * D, size_t(s + 1) * D);
        });
        if (qn) quantize_act_end(*qn);
        // bottleneck and inject rows
        float* t = hc_t.p + size_t(b) * TW;
        {
            const uint32_t rpt = chunk_rows(w.down, 1), nt = (w.down.rows + rpt - 1) / rpt;
            then(hint_up);
            tp.parallel_for(nt, [&](uint32_t i, int) {
                const uint32_t r0 = i * rpt, r1 = std::min(w.down.rows, r0 + rpt);
                mm(w.down, qn, nrm, HD, t, TW, 1, r0, r1);
            });
        }
        float* u = hc_u.p + size_t(b) * R;
        for (uint32_t i = 0; i < R; i++) u[i] = t[i] * inv;
        silu_inplace(u, R);
        const QAct* qu = qact(u, R, 1);
        // gates of all streams for a range of channels, applied and averaged in the same task
        float* mx = mixm.p + size_t(b) * HD;
        float* mo = mixed.p + size_t(b) * D;
        const uint32_t dpt = std::max<uint32_t>(4, (chunk_rows(w.up, 1) / H) & ~3u), nt = (D + dpt - 1) / dpt;
        then(after_stage);
        tp.parallel_for(nt, [&](uint32_t i, int) {
            const uint32_t d0 = i * dpt, d1 = std::min(D, d0 + dpt);
            for (uint32_t s = 0; s < H; s++) {
                const uint32_t r0 = s * D + d0, r1 = s * D + d1;
                mm(w.up, qu, u, R, mx, HD, 1, r0, r1);
                sigmoid_inplace(mx + r0, r1 - r0);
                vmul(mx + r0, mx + r0, nrm + r0, r1 - r0);
            }
            stream_mean(mo + d0, mx + d0, d1 - d0, D, H, inv);
        });
        for (uint32_t s = 0; s < w.n_inject; s++) inj[size_t(b) * H + s] = 2.0f * sigmoid1(t[R + s] * inv);
    }

    // Output projection of a block for one token, out = W x, with the write-back into the
    // residual streams (hc_inject) done per row range inside the region.
    void project_inject1(const Mat& W, const float* x, int hint) {
        q_begin();
        const QAct* q = qact(x, W.cols, 1);
        const uint32_t rpt = chunk_rows(W, 1), nt = (W.rows + rpt - 1) / rpt;
        then(hint);
        tp.parallel_for(nt, [&](uint32_t i, int) {
            const uint32_t r0 = i * rpt, r1 = std::min(W.rows, r0 + rpt);
            mm(W, q, x, W.cols, out.p, D, 1, r0, r1);
            for (uint32_t s = 0; s < H; s++) vaxpy(hc.p + s * D + r0, inj[s], out.p + r0, r1 - r0);
        });
        injected = true;
    }

    void hc_inject(uint32_t B) {
        each_token(0, B, [&](uint32_t b) {
            for (uint32_t s = 0; s < H; s++)
                vaxpy(hc.p + size_t(b) * HD + s * D, inj[size_t(b) * H + s], out.p + size_t(b) * D, D);
        });
    }

    // ---- Gated DeltaNet (linear attention with a fixed-size associative memory) -------------
    void gdn_forward(uint32_t l, const LayerW& L, uint32_t B) {
        Gdn& st = gdn[l];
        const float* x = mixed.p;
        float* raw = qkvz.p;
        float* co = conv_out.p;
        {
            Tm tm(prof.gdn_proj);
            // conv input `lag` steps before batch token b: an earlier token of this batch or
            // the history ring (whose slot `head` is the oldest entry)
            auto prev = [&](uint32_t b, uint32_t lag) -> const float* {
                if (b >= lag) return raw + size_t(b - lag) * QZ;
                return st.hist.p + size_t((st.head + (CK - 1) - (lag - b)) % (CK - 1)) * conv_dim;
            };
            const float* cw = L.conv_w.data();
            const XT* xx = xact(L.qkv_gate, x, D, B);
            const uint32_t rpt = xx ? sme_rows(L.qkv_gate, B) : chunk_rows(L.qkv_gate, B);
            const uint32_t nt = (L.qkv_gate.rows + rpt - 1) / rpt;
            // (beta_alpha has few rows: on the matrix unit its vectors are cut into tasks)
            const uint32_t bav = xx ? 256 : B, nba = (B + bav - 1) / bav;
            q_begin();
            const QAct* qx = xx ? nullptr : qact(x, D, B);
            then(lhint[l].state);
            tp.parallel_for(nt + nba, [&](uint32_t t, int) {
                if (t >= nt) {
                    const uint32_t v0 = (t - nt) * bav;
                    if (xx) matmat_sme(L.beta_alpha, *xx, ba.p, 2 * VH, 0, L.beta_alpha.rows, v0, std::min(B, v0 + bav));
                    else mm(L.beta_alpha, qx, x, D, ba.p, 2 * VH, B, 0, L.beta_alpha.rows);
                    return;
                }
                const uint32_t r0 = t * rpt, r1 = std::min(L.qkv_gate.rows, r0 + rpt);
                if (xx) matmat_sme(L.qkv_gate, *xx, raw, QZ, r0, r1);
                else mm(L.qkv_gate, qx, x, D, raw, QZ, B, r0, r1);
                // causal depthwise conv over time + SiLU on the q|k|v channels
                const uint32_t c1 = std::min(r1, conv_dim);
                if (c1 > r0) {
                    for (uint32_t b = 0; b < B; b++) {
                        const float* cur = raw + size_t(b) * QZ;
                        float* cob = co + size_t(b) * conv_dim;
                        const float* hp[8];
                        for (uint32_t j = 0; j + 1 < CK; j++) hp[j] = prev(b, CK - 1 - j);
                        for (uint32_t ch = r0; ch < c1; ch++) {
                            const float* w = cw + size_t(ch) * CK;
                            float a = w[CK - 1] * cur[ch];
                            for (uint32_t j = 0; j + 1 < CK; j++) a += w[j] * hp[j][ch];
                            cob[ch] = a;
                        }
                        silu_inplace(cob + r0, c1 - r0);
                    }
                    // one token: its (pre-conv) inputs replace the oldest history entry, which
                    // the conv above has just read for these channels
                    if (single) std::memcpy(st.hist.p + size_t(st.head) * conv_dim + r0, raw + r0, (c1 - r0) * sizeof(float));
                }
                // output gate rows: sigmoid
                const uint32_t z0 = std::max(r0, conv_dim);
                if (r1 > z0)
                    for (uint32_t b = 0; b < B; b++) sigmoid_inplace(raw + size_t(b) * QZ + z0, r1 - z0);
            });
            // the newest (pre-conv) inputs replace the oldest history entries
            if (single) {
                st.head = (st.head + 1) % (CK - 1);
            } else {
                for (uint32_t b = B > CK - 1 ? B - (CK - 1) : 0; b < B; b++) {
                    std::memcpy(st.hist.p + size_t(st.head) * conv_dim, raw + size_t(b) * QZ, conv_dim * sizeof(float));
                    st.head = (st.head + 1) % (CK - 1);
                }
            }
        }
        {
            Tm tm(prof.gdn_state);
            const float qscale = 1.0f / std::sqrt(static_cast<float>(hk));
            each_token(0, B, [&](uint32_t b) {
                float* q = co + size_t(b) * conv_dim;
                float* k = q + key_dim;
                for (uint32_t h = 0; h < KH; h++) {
                    vscale(q + h * hk, qscale / std::sqrt(vsumsq(q + h * hk, hk) + 1e-6f), hk);
                    vscale(k + h * hk, 1.0f / std::sqrt(vsumsq(k + h * hk, hk) + 1e-6f), hk);
                }
            });
            // heads are independent; within a head the tokens are processed in order
            then(lhint[l].mix_out);
            tp.parallel_for(VH, [&](uint32_t h, int) {
                const uint32_t kh = h % KH;  // value heads tile over the key heads
                float* S = st.S.p + size_t(h) * hk * hk;
                const float* gn = L.ssm_norm.data();
                // key of token b scaled by its decay (an) and the decay itself
                float mem_a[256], mem_b[256], an[256], delta[256];
                float* mem = mem_a;
                float* nxt = mem_b;
                auto scaled_key = [&](uint32_t b) {
                    const float* kk = co + size_t(b) * conv_dim + key_dim + kh * hk;
                    const float decay = std::exp(L.ssm_a[h] * softplus1(ba.p[size_t(b) * 2 * VH + VH + h] + L.ssm_dt[h]));
                    for (uint32_t i = 0; i < hk; i++) an[i] = kk[i] * decay;
                    return decay;
                };
                // what the decayed memory currently returns for the first token's key
                float decay = scaled_key(0);
                gdn_read(S, hk, an, mem);
                for (uint32_t b = 0; b < B; b++) {
                    const float* q = co + size_t(b) * conv_dim;
                    const float* qh = q + kh * hk;
                    const float* kk = q + key_dim + kh * hk;
                    const float* vh = q + 2 * key_dim + h * hk;
                    const float beta = sigmoid1(ba.p[size_t(b) * 2 * VH + h]);
                    for (uint32_t j = 0; j < hk; j++) delta[j] = (vh[j] - mem[j]) * beta;
                    // delta-rule write and read with the query; the same pass over the state
                    // also answers the next token's key
                    float* o = gdn_o.p + size_t(b) * val_dim + h * hk;
                    const bool more = b + 1 < B;
                    const float decay_next = more ? scaled_key(b + 1) : 0.0f;
                    gdn_step(S, hk, decay, kk, delta, qh, o, more ? an : nullptr, nxt);
                    std::swap(mem, nxt);
                    decay = decay_next;
                    // gated RMS norm: norm, gain, then the sigmoid gate
                    const float sc = 1.0f / std::sqrt(vsumsq(o, hk) / static_cast<float>(hk) + c.norm_eps);
                    const float* z = raw + size_t(b) * QZ + conv_dim + h * hk;
                    for (uint32_t j = 0; j < hk; j++) o[j] = gn[j] * (o[j] * sc) * z[j];
                }
            });
        }
        {
            Tm tm(prof.gdn_out);
            if (single) {
                project_inject1(L.ssm_out, gdn_o.p, after_stage);
            } else {
                Job j{L.ssm_out, gdn_o.p, val_dim, out.p, D, B};
                run_jobs(&j, 1);
            }
        }
    }

    // Chooses the attended positions for a token whose prefix (n tokens, itself included) holds
    // G complete blocks, more than the budget allows: the best `max_blocks` blocks by indexer
    // score plus the still-open tail block.
    void select_blocks(const Attn& st, const float* q, uint32_t n, uint32_t G, uint32_t max_blocks,
                       std::vector<uint32_t>& out_sel) {
        const uint32_t ratio = c.idx_ratio;
        grp.resize(G);
        const uint32_t per = 512, nt = (G + per - 1) / per;
        const float* pooled = st.pooled.data();
        tp.parallel_for(nt, [&](uint32_t t, int) {
            const uint32_t g1 = std::min(G, (t + 1) * per);
            for (uint32_t g = t * per; g < g1; g++) {
                float s = 0;
                for (uint32_t h = 0; h < IH; h++)
                    s += std::max(0.0f, vdot(q + h * idim, pooled + size_t(g) * idim, idim));
                grp[g] = {s, g};
            }
        });
        auto better = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        if (dbg) {
            std::vector<float> tmp(G);
            for (uint32_t g = 0; g < G; g++) tmp[g] = grp[g].first;
            debug("idx_score", -2, tmp.data(), G);
            debug("idx_q", -2, q, IQ);
            debug("idx_k", -2, pooled, size_t(G) * idim);
        }
        std::nth_element(grp.begin(), grp.begin() + max_blocks, grp.end(), better);
        std::sort(grp.begin(), grp.begin() + max_blocks, [](const auto& a, const auto& b) { return a.second < b.second; });
        out_sel.clear();
        for (uint32_t i = 0; i < max_blocks; i++)
            for (uint32_t j = 0; j < ratio; j++) out_sel.push_back(grp[i].second * ratio + j);
        for (uint32_t i = G * ratio; i < n; i++) out_sel.push_back(i);
    }

    // Scores and value mixing of a wide batch as matrix products on the matrix unit. All query
    // heads that share a KV head form one batch against its keys (S = Q K^T); every score row
    // is turned into attention weights in place (zero outside the positions its token attends
    // to) and the weights then multiply the values (O = P V). Tokens are taken in chunks that
    // keep the score matrices in the tens of megabytes.
    void attn_core_batch(Attn& st, uint32_t B) {
        const uint32_t p0 = n_past, n_max = p0 + B, rep = NH / NKV;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        // values transposed (a_vt[g][d][j] = V[g][j][d]): the form the product kernel reads
        const size_t vt_cols = (size_t(n_max) + 63) & ~size_t(63);
        if (a_vt.n < size_t(NKV) * hd * vt_cols) a_vt.resize(size_t(NKV) * hd * vt_cols);
        {
            const uint32_t per = 64, nt = (n_max + per - 1) / per;
            tp.parallel_for(NKV * nt, [&](uint32_t i, int) {
                const uint32_t g = i / nt, j0 = (i % nt) * per, j1 = std::min(n_max, j0 + per);
                const float* v = st.V[g].data();
                float* t = a_vt.p + size_t(g) * hd * vt_cols;
                for (uint32_t j = j0; j < j1; j++)
                    for (uint32_t d = 0; d < hd; d++) t[size_t(d) * vt_cols + j] = v[size_t(j) * hd + d];
            });
        }
        const uint32_t T = std::clamp<uint32_t>(((1u << 20) / n_max) & ~15u, 16, 256);
        for (uint32_t t0 = 0; t0 < B; t0 += T) {
            const uint32_t t1 = std::min(B, t0 + T), nt = t1 - t0;
            const uint32_t nv = nt * rep;   // query vectors per KV head
            const uint32_t n_c = p0 + t1;   // positions visible to this chunk
            const size_t ys = n_c;
            if (a_sc.n < size_t(NKV) * nv * ys) a_sc.resize(size_t(NKV) * nv * ys);
            if (a_out.n < size_t(NKV) * nv * hd) a_out.resize(size_t(NKV) * nv * hd);
            if (a_q.size() < size_t(NKV) * nv) a_q.resize(size_t(NKV) * nv);
            // scores of every query of the chunk against the keys of its KV head
            Job js[8], jv[8];
            for (uint32_t g = 0; g < NKV; g++) {
                for (uint32_t v = 0; v < nv; v++)
                    a_q[size_t(g) * nv + v] = qn.p + size_t(t0 + v / rep) * NH * hd + size_t(g * rep + v % rep) * hd;
                js[g] = Job{Mat{GType::F32, reinterpret_cast<const uint8_t*>(st.K[g].data()), n_c, hd, uint64_t(hd) * 4},
                            nullptr, hd, a_sc.p + size_t(g) * nv * ys, ys, nv, a_q.data() + size_t(g) * nv, nullptr};
                jv[g] = Job{Mat{GType::F32, reinterpret_cast<const uint8_t*>(a_vt.p + size_t(g) * hd * vt_cols), hd, n_c,
                                uint64_t(vt_cols) * 4},
                            a_sc.p + size_t(g) * nv * ys, ys, a_out.p + size_t(g) * nv * hd, hd, nv};
            }
            run_jobs(js, static_cast<int>(NKV));
            // softmax over the attended positions of each query, zero elsewhere
            tp.parallel_for(NKV * nt, [&](uint32_t i, int tid) {
                const uint32_t g = i / nt, tl = i % nt, t = t0 + tl, n = p0 + t + 1;
                const bool full = sel_full[t];
                for (uint32_t r = 0; r < rep; r++) {
                    float* sc = a_sc.p + (size_t(g) * nv + size_t(tl) * rep + r) * ys;
                    if (full) {
                        float mx = sc[0];
                        for (uint32_t j = 1; j < n; j++) mx = std::max(mx, sc[j]);
                        for (uint32_t j = 0; j < n; j++) sc[j] = (sc[j] - mx) * scale;
                        exp_inplace(sc, n);
                        float sum = 0;
                        for (uint32_t j = 0; j < n; j++) sum += sc[j];
                        vscale(sc, 1.0f / sum, n);
                        std::memset(sc + n, 0, size_t(n_c - n) * sizeof(float));
                    } else {
                        const uint32_t* sl = sel[t].data();
                        const uint32_t nsel = static_cast<uint32_t>(sel[t].size());
                        float* w = thr_scores[tid].p;
                        float mx = sc[sl[0]];
                        for (uint32_t j = 1; j < nsel; j++) mx = std::max(mx, sc[sl[j]]);
                        for (uint32_t j = 0; j < nsel; j++) w[j] = (sc[sl[j]] - mx) * scale;
                        exp_inplace(w, nsel);
                        float sum = 0;
                        for (uint32_t j = 0; j < nsel; j++) sum += w[j];
                        const float inv = 1.0f / sum;
                        std::memset(sc, 0, size_t(n_c) * sizeof(float));
                        for (uint32_t j = 0; j < nsel; j++) sc[sl[j]] = w[j] * inv;
                    }
                }
            });
            run_jobs(jv, static_cast<int>(NKV));
            // per-element sigmoid output gate (second half of each head's q projection)
            tp.parallel_for(nt, [&](uint32_t tl, int) {
                const uint32_t t = t0 + tl;
                for (uint32_t h = 0; h < NH; h++) {
                    const float* a = a_out.p + (size_t(h / rep) * nv + size_t(tl) * rep + h % rep) * hd;
                    float g[512];
                    std::memcpy(g, qg.p + size_t(t) * QG + size_t(h) * 2 * hd + hd, hd * sizeof(float));
                    sigmoid_inplace(g, hd);
                    vmul(oh.p + size_t(t) * NH * hd + size_t(h) * hd, a, g, hd);
                }
            });
        }
    }

    // ---- Qwen Sparse Attention ------------------------------------------------------------
    // Causal attention where, once the context exceeds the budget, a light-weight indexer
    // scores mean-pooled blocks of `idx_ratio` tokens and only the best blocks (plus the
    // still-open tail block) are attended to.
    void attn_forward(uint32_t l, const LayerW& L, uint32_t B) {
        const uint32_t ratio = c.idx_ratio, p0 = n_past;
        const uint32_t max_blocks = c.idx_budget / ratio;
        Attn& st = attn[l];
        const float* x = mixed.p;
        {
            Tm tm(prof.attn_proj);
            Job jb[5] = {{L.attn_q, x, D, qg.p, QG, B},  {L.attn_k, x, D, kcur.p, KVW, B},
                               {L.attn_v, x, D, vcur.p, KVW, B}, {L.idx_q, x, D, iq.p, IQ, B},
                               {L.idx_k, x, D, ik.p, idim, B}};
            run_jobs(jb, 5, lhint[l].mix_out);
            for (uint32_t kh = 0; kh < NKV; kh++) {
                st.K[kh].resize(size_t(p0 + B) * hd);
                st.V[kh].resize(size_t(p0 + B) * hd);
            }
            each_token(0, B, [&](uint32_t b) {
                const float* cs = rcos.p + size_t(b) * half;
                const float* sn = rsin.p + size_t(b) * half;
                for (uint32_t h = 0; h < NH; h++) {
                    float* qh = qn.p + size_t(b) * NH * hd + h * hd;
                    rmsnorm(qh, qg.p + size_t(b) * QG + size_t(h) * 2 * hd, L.q_norm.data(), hd, c.norm_eps);
                    rope(qh, cs, sn);
                }
                for (uint32_t kh = 0; kh < NKV; kh++) {
                    float* kd = st.K[kh].data() + size_t(p0 + b) * hd;
                    rmsnorm(kd, kcur.p + size_t(b) * KVW + kh * hd, L.k_norm.data(), hd, c.norm_eps);
                    rope(kd, cs, sn);
                    std::memcpy(st.V[kh].data() + size_t(p0 + b) * hd, vcur.p + size_t(b) * KVW + kh * hd, hd * sizeof(float));
                }
                for (uint32_t h = 0; h < IH; h++) {
                    float* qi = iqn.p + size_t(b) * IQ + h * idim;
                    rmsnorm(qi, iq.p + size_t(b) * IQ + h * idim, L.idx_q_norm.data(), idim, c.norm_eps);
                    rope(qi, cs, sn);
                }
            });
            // indexer keys: raw keys are mean-pooled per block, then normalised and rotated
            // with the position of the block's first token
            for (uint32_t b = 0; b < B; b++) {
                vadd(st.tail.p, ik.p + size_t(b) * idim, idim);
                if (++st.tail_n == ratio) {
                    const uint32_t G = (p0 + b + 1) / ratio;
                    st.pooled.resize(size_t(G) * idim);
                    float* pk = st.pooled.data() + size_t(G - 1) * idim;
                    const float inv = 1.0f / static_cast<float>(ratio);
                    for (uint32_t i = 0; i < idim; i++) itmp[i] = st.tail[i] * inv;
                    rmsnorm(pk, itmp.p, L.idx_k_norm.data(), idim, c.norm_eps);
                    rope_table(p0 + b + 1 - ratio, rcos2.data(), rsin2.data());
                    rope(pk, rcos2.data(), rsin2.data());
                    st.tail.zero();
                    st.tail_n = 0;
                }
            }
            for (uint32_t b = 0; b < B; b++) {
                const uint32_t n = p0 + b + 1, G = n / ratio;  // complete blocks, this token included
                sel_full[b] = G <= max_blocks;
                if (!sel_full[b]) select_blocks(st, iqn.p + size_t(b) * IQ, n, G, max_blocks, sel[b]);
                if (dbg && !sel_full[b]) {
                    std::vector<float> tmp(sel[b].begin(), sel[b].end());
                    debug("sel", static_cast<int>(l), tmp.data(), tmp.size());
                }
            }
        }
        {
            Tm tm(prof.attn_core);
            const uint32_t n_max = p0 + B;
            for (auto& buf : thr_scores)
                if (buf.size() < n_max) buf.resize(std::max<size_t>(n_max, buf.size() * 2));
            const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
            const uint32_t rep = NH / NKV;
            // wide batches whose context is not far beyond the attention budget: dense products
            if (sme && B >= 32 && NKV <= 8 && NH % NKV == 0 && n_max <= 4 * std::max<uint32_t>(c.idx_budget, 512)) {
                attn_core_batch(st, B);
            } else {
            then(lhint[l].mix_out);
            tp.parallel_for(B * NH, [&](uint32_t i, int tid) {
                const uint32_t b = i / NH, h = i % NH, kvh = h / rep;
                const uint32_t n = p0 + b + 1;
                const bool full = sel_full[b];
                const uint32_t* sl = full ? nullptr : sel[b].data();
                const uint32_t nsel = full ? n : static_cast<uint32_t>(sel[b].size());
                const float* qh = qn.p + size_t(b) * NH * hd + h * hd;
                const float* Kb = st.K[kvh].data();
                const float* Vb = st.V[kvh].data();
                float* sc = thr_scores[tid].p;
                if (full) {
                    Mat km{GType::F32, reinterpret_cast<const uint8_t*>(Kb), n, hd, uint64_t(hd) * 4};
                    matvec(km, qh, sc, 0, n);
                } else {
                    for (uint32_t j = 0; j < nsel; j++) sc[j] = vdot(qh, Kb + size_t(sl[j]) * hd, hd);
                }
                float mx = sc[0];
                for (uint32_t j = 1; j < nsel; j++) mx = std::max(mx, sc[j]);
                for (uint32_t j = 0; j < nsel; j++) sc[j] = (sc[j] - mx) * scale;
                exp_inplace(sc, nsel);
                float sum = 0;
                for (uint32_t j = 0; j < nsel; j++) sum += sc[j];
                const float inv = 1.0f / sum;
                float* o = oh.p + size_t(b) * NH * hd + h * hd;
                std::memset(o, 0, hd * sizeof(float));
                if (full) {
                    for (uint32_t j = 0; j < nsel; j++) vaxpy(o, sc[j] * inv, Vb + size_t(j) * hd, hd);
                } else {
                    for (uint32_t j = 0; j < nsel; j++) vaxpy(o, sc[j] * inv, Vb + size_t(sl[j]) * hd, hd);
                }
                // per-element sigmoid output gate (second half of each head's q projection)
                float g[512];
                std::memcpy(g, qg.p + size_t(b) * QG + size_t(h) * 2 * hd + hd, hd * sizeof(float));
                sigmoid_inplace(g, hd);
                vmul(o, o, g, hd);
            });
            }
        }
        {
            Tm tm(prof.attn_out);
            if (single) {
                project_inject1(L.attn_o, oh.p, after_stage);
            } else {
                Job j{L.attn_o, oh.p, NH * hd, out.p, D, B};
                run_jobs(&j, 1);
            }
        }
    }

    // ---- Mixture of experts ---------------------------------------------------------------
    void moe_forward(const LayerW& L, uint32_t B) {
        const float* x = mixed.p;
        const uint32_t n_slots = B * KU;
        {
            Tm tm(prof.moe_route);
            Job jb[3] = {{L.router, x, D, rl.p, E, B}, {L.sh_gate, x, D, sg.p, Fs, B}, {L.sh_up, x, D, su.p, Fs, B}};
            run_jobs(jb, 3);
            if (dbg) debug("router", static_cast<int>(&L - m.layers.data()), rl.p, E);
            auto pick = [&](uint32_t b, uint32_t* ord) {
                const float* r = rl.p + size_t(b) * E;
                for (uint32_t e = 0; e < E; e++) ord[e] = e;
                std::partial_sort(ord, ord + KU, ord + E,
                                  [r](uint32_t a, uint32_t b2) { return r[a] > r[b2] || (r[a] == r[b2] && a < b2); });
                // softmax over all experts followed by renormalising the top-k equals a softmax
                // over the selected logits
                float* w = topw.data() + size_t(b) * KU;
                const float mx = r[ord[0]];
                float sum = 0;
                for (uint32_t k = 0; k < KU; k++) {
                    top[size_t(b) * KU + k] = ord[k];
                    w[k] = std::exp(r[ord[k]] - mx);
                    sum += w[k];
                }
                for (uint32_t k = 0; k < KU; k++) w[k] /= sum;
            };
            if (B == 1 || E > 1024) {
                for (uint32_t b = 0; b < B; b++) pick(b, order.data());
            } else {
                tp.parallel_for(B, [&](uint32_t b, int) {
                    uint32_t ord[1024];
                    pick(b, ord);
                });
            }
            // tokens that share an expert are evaluated together: order the (token, expert)
            // pairs by expert, then token (a counting sort)
            if (B == 1) {
                for (uint32_t k = 0; k < KU; k++) {
                    slots[k] = {top[k], 0, k};
                    slot_of[k] = k;
                }
            } else {
                std::fill(ecount.begin(), ecount.end(), 0u);
                for (uint32_t i = 0; i < n_slots; i++) ecount[top[i] + 1]++;
                for (uint32_t e = 0; e < E; e++) ecount[e + 1] += ecount[e];
                for (uint32_t b = 0; b < B; b++)
                    for (uint32_t k = 0; k < KU; k++) {
                        const uint32_t e = top[size_t(b) * KU + k], s = ecount[e]++;
                        slots[s] = {e, b, k};
                        slot_of[size_t(b) * KU + k] = s;
                    }
            }
        }
        if (single && KU <= 16) {
            moe_experts1(L);
            return;
        }
        {
            Tm tm(prof.moe_exp);
            // the tokens of an expert are its batch; their inputs are passed by pointer (the
            // region gathers or transposes them as its kernel needs)
            for (uint32_t s = 0; s < n_slots; s++) xrows[s] = x + size_t(slots[s].b) * D;
            int nj = 0;
            for (uint32_t s0 = 0; s0 < n_slots;) {
                uint32_t s1 = s0 + 1;
                while (s1 < n_slots && slots[s1].expert == slots[s0].expert) s1++;
                const uint32_t cnt = s1 - s0, e = slots[s0].expert;
                Job g{mat_from(*L.gate_exps, e), xrows[s0], D, eg.p + size_t(s0) * F, F, cnt};
                if (cnt > 1) {
                    g.gather = xg.p + size_t(s0) * D;
                    g.X = g.gather;
                    g.rows = xrows.data() + s0;
                }
                Job u = g;
                u.W = mat_from(*L.up_exps, e);
                u.Y = eu.p + size_t(s0) * F;
                jobs[nj++] = g;
                jobs[nj++] = u;
                s0 = s1;
            }
            run_jobs(jobs.data(), nj);
            // activations of the routed experts (one task per slot) and the shared expert (per token)
            auto act = [&](uint32_t i) {
                if (i < n_slots) {
                    silu_inplace(eg.p + size_t(i) * F, F);
                    vmul(eh.p + size_t(i) * F, eg.p + size_t(i) * F, eu.p + size_t(i) * F, F);
                } else {
                    const uint32_t b = i - n_slots;
                    silu_inplace(sg.p + size_t(b) * Fs, Fs);
                    vmul(sh_h.p + size_t(b) * Fs, sg.p + size_t(b) * Fs, su.p + size_t(b) * Fs, Fs);
                }
            };
            if (B == 1) {
                for (uint32_t i = 0; i < n_slots + B; i++) act(i);
            } else {
                tp.parallel_for(n_slots + B, [&](uint32_t i, int) { act(i); });
            }
        }
        {
            Tm tm(prof.moe_down);
            int nj = 0;
            for (uint32_t s0 = 0; s0 < n_slots;) {
                uint32_t s1 = s0 + 1;
                while (s1 < n_slots && slots[s1].expert == slots[s0].expert) s1++;
                jobs[nj++] = {mat_from(*L.down_exps, slots[s0].expert), eh.p + size_t(s0) * F, F, ed.p + size_t(s0) * D, D, s1 - s0};
                s0 = s1;
            }
            jobs[nj++] = {L.sh_down, sh_h.p, Fs, sd.p, D, B};
            run_jobs(jobs.data(), nj);
            each_token(0, B, [&](uint32_t b) {
                const float* xb = x + size_t(b) * D;
                float* y = out.p + size_t(b) * D;
                const float gs = sigmoid1(vdot(L.shexp_gate.data(), xb, D));
                const float* sdb = sd.p + size_t(b) * D;
                for (uint32_t d = 0; d < D; d++) y[d] = gs * sdb[d];
                for (uint32_t k = 0; k < KU; k++)
                    vaxpy(y, topw[size_t(b) * KU + k], ed.p + size_t(slot_of[size_t(b) * KU + k]) * D, D);
            });
        }
    }

    // The expert products of moe_forward for one token (slot k = the k-th ranked expert). The
    // activation, the weighted sum of the expert outputs and the write-back into the residual
    // streams are done per row range inside the two regions.
    void moe_experts1(const LayerW& L) {
        const float* x = mixed.p;
        {
            Tm tm(prof.moe_exp);
            q_begin();
            const QAct* qx = qact(x, D, 1);
            Mat gate[16], up[16];
            for (uint32_t k = 0; k < KU; k++) {
                gate[k] = mat_from(*L.gate_exps, slots[k].expert);
                up[k] = mat_from(*L.up_exps, slots[k].expert);
            }
            // a task = a row range of one expert's gate and up matrices, then h = silu(gate) * up
            const uint64_t total = uint64_t(KU) * (gate[0].nbytes() + up[0].nbytes());
            const uint64_t per_row = gate[0].row_bytes + up[0].row_bytes;
            const uint32_t rpt = static_cast<uint32_t>(std::clamp<uint64_t>(chunk_work(total) / per_row, 4, F)) & ~3u;
            const uint32_t per = (F + rpt - 1) / rpt;
            tp.parallel_for(KU * per, [&](uint32_t i, int) {
                const uint32_t k = i / per, r0 = (i % per) * rpt, r1 = std::min(F, r0 + rpt);
                float* g = eg.p + size_t(k) * F;
                float* u = eu.p + size_t(k) * F;
                mm(gate[k], qx, x, D, g, F, 1, r0, r1);
                mm(up[k], qx, x, D, u, F, 1, r0, r1);
                silu_inplace(g + r0, r1 - r0);
                vmul(eh.p + size_t(k) * F + r0, g + r0, u + r0, r1 - r0);
            });
            silu_inplace(sg.p, Fs);
            vmul(sh_h.p, sg.p, su.p, Fs);
        }
        {
            Tm tm(prof.moe_down);
            // (one sequential stream per thread reads fastest, so the down projections stay
            // row tasks per matrix and the mixing of their outputs is done afterwards)
            int nj = 0;
            for (uint32_t k = 0; k < KU; k++)
                jobs[nj++] = {mat_from(*L.down_exps, slots[k].expert), eh.p + size_t(k) * F, F, ed.p + size_t(k) * D, D, 1};
            jobs[nj++] = {L.sh_down, sh_h.p, Fs, sd.p, D, 1};
            run_jobs(jobs.data(), nj, after_stage);
            const float gs = sigmoid1(vdot(L.shexp_gate.data(), x, D));
            float* y = out.p;
            for (uint32_t d = 0; d < D; d++) y[d] = gs * sd[d];
            for (uint32_t k = 0; k < KU; k++) vaxpy(y, topw[k], ed.p + size_t(k) * D, D);
        }
    }

    // ---- PLE: hashed bigram / trigram embeddings injected into every residual stream --------
    // Table rows for the batch. The table is far larger than what stays in RAM, so the rows
    // are requested from the OS as soon as the tokens are known; the reads then overlap with
    // the layers that run before the injection.
    void ple_lookup(const int32_t* toks, uint32_t B) {
        const uint32_t hpn = c.heads_per_ngram;
        int32_t p1 = tok1, p2 = tok2;
        for (uint32_t b = 0; b < B; b++) {
            // n-gram context; an end-of-text token cuts the context
            const uint64_t t0 = static_cast<uint64_t>(toks[b]), t1 = static_cast<uint64_t>(p1);
            const uint64_t t2 = static_cast<uint64_t>((p1 == c.ple_eos) ? c.ple_eos : p2);
            const uint64_t bi = (t0 * static_cast<uint64_t>(c.ple_mult[0])) ^ (t1 * static_cast<uint64_t>(c.ple_mult[1]));
            const uint64_t tri = bi ^ (t2 * static_cast<uint64_t>(c.ple_mult[2]));
            for (uint32_t h = 0; h < ple_heads; h++) {
                const uint64_t mixed_id = h < hpn ? bi : tri;
                const uint32_t row = static_cast<uint32_t>(mixed_id % static_cast<uint64_t>(c.ple_head_vocab[h]) +
                                                           static_cast<uint64_t>(c.ple_head_off[h]));
                ple_rows[size_t(b) * ple_heads + h] = row;
                if (m.ple_fd >= 0) {
                    struct radvisory ra;
                    ra.ra_offset = static_cast<off_t>(m.ple_file_off + uint64_t(row) * m.ple_table.row_bytes);
                    ra.ra_count = static_cast<int>(m.ple_table.row_bytes);
                    fcntl(m.ple_fd, F_RDADVISE, &ra);
                }
            }
            p2 = p1;
            p1 = toks[b];
        }
    }

    void ple_forward(const LayerW& L, uint32_t B) {
        Tm tm(prof.ple);
        const uint32_t rd = c.ple_row_dim, PK = c.ple_conv_kernel, dil = c.ngram_size;
        each_token(0, B, [&](uint32_t b) {
            for (uint32_t h = 0; h < ple_heads; h++)
                decode_row(m.ple_table, ple_rows[size_t(b) * ple_heads + h], ple_emb.p + size_t(b) * D + size_t(h) * rd);
        });
        Job jb[2] = {{L.ple_key, ple_emb.p, D, ple_key.p, HD, B}, {L.ple_value, ple_emb.p, D, ple_val.p, D, B}};
        run_jobs(jb, 2, after_stage);
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
        const float* cw = L.ple_conv_w.data();
        for (uint32_t b = 0; b < B; b++) {
            float* hcb = hc.p + size_t(b) * HD;
            const float* key = ple_key.p + size_t(b) * HD;
            const float* val = ple_val.p + size_t(b) * D;
            float* gvn = ple_gvn.p + size_t(b) * HD;
            for (uint32_t s = 0; s < H; s++) {
                rmsnorm(ple_keyn.p + s * D, key + s * D, L.ple_norm_key.data() + s * D, D, c.norm_eps);
                rmsnorm(ple_qn.p + s * D, hcb + s * D, L.ple_norm_query.data() + s * D, D, c.norm_eps);
                float g = vdot(ple_keyn.p + s * D, ple_qn.p + s * D, D) * inv_sqrt_d;
                // signed square root, then a sigmoid gate on the shared value
                const float mag = std::sqrt(std::max(std::fabs(g), 1e-6f));
                g = g > 0 ? mag : (g < 0 ? -mag : 0.0f);
                const float gate = sigmoid1(g);
                for (uint32_t d = 0; d < D; d++) ple_gv[s * D + d] = gate * val[d];
                rmsnorm(gvn + s * D, ple_gv.p + s * D, L.ple_norm_conv.data() + s * D, D, c.norm_eps);
            }
            // dilated causal depthwise conv over time (taps `ngram_size` steps apart) + SiLU
            const float* hp[8];
            for (uint32_t j = 0; j + 1 < PK; j++) {
                const uint32_t lag = (PK - 1 - j) * dil;
                hp[j] = b >= lag ? ple_gvn.p + size_t(b - lag) * HD
                                 : ple_hist.p + size_t((ple_head + ple_slots - (lag - b)) % ple_slots) * HD;
            }
            float* yv = ple_y.p;
            for (uint32_t ch = 0; ch < HD; ch++) {
                const float* w = cw + size_t(ch) * PK;
                float a = w[PK - 1] * gvn[ch];
                for (uint32_t j = 0; j + 1 < PK; j++) a += w[j] * hp[j][ch];
                yv[ch] = a;
            }
            silu_inplace(yv, HD);
            for (uint32_t ch = 0; ch < HD; ch++) hcb[ch] += ple_gv[ch] + yv[ch];
        }
        for (uint32_t b = B > ple_slots ? B - ple_slots : 0; b < B; b++) {
            std::memcpy(ple_hist.p + size_t(ple_head) * HD, ple_gvn.p + size_t(b) * HD, HD * sizeof(float));
            ple_head = (ple_head + 1) % ple_slots;
        }
    }

    // Feeds B tokens in one pass over the layers. Logits are produced for the last n_logits
    // tokens (0, 1 or B) into logits[i * n_vocab ...].
    void forward(const int32_t* toks, uint32_t B, float* logits, uint32_t n_logits) {
        ensure(B);
        for (uint32_t b = 0; b < B; b++)
            if (toks[b] < 0 || static_cast<uint32_t>(toks[b]) >= c.n_vocab) fatal("token id %d out of range", toks[b]);
        {
            Tm tm(prof.embed);
            if (c.ple_layer >= 0) ple_lookup(toks, B);
            each_token(0, B, [&](uint32_t b) {
                float* h0 = hc.p + size_t(b) * HD;
                decode_row(m.tok_embd, static_cast<uint32_t>(toks[b]), h0);
                for (uint32_t s = 1; s < H; s++) std::memcpy(h0 + s * D, h0, D * sizeof(float));
                rope_table(n_past + b, rcos.p + size_t(b) * half, rsin.p + size_t(b) * half);
            });
        }
        if (dbg) debug("embd", -1, hc.p, D);
        single = B == 1 && tp.size() > 1;
        hints = single;
        for (uint32_t l = 0; l < c.n_layer; l++) {
            const LayerW& L = m.layers[l];
            const LayerHints& lh = lhint[l];
            if (L.has_ple) {
                after_stage = lh.ple_next;
                ple_forward(L, B);
                if (dbg) debug("ple_out", l, hc.p, HD);
            }
            after_stage = lh.mixer;
            hc_mix(L.hc_attn, 0, B, lh.attn_down, lh.attn_up);
            if (dbg) debug("attn_in", l, mixed.p, D);
            after_stage = lh.hc_ffn;
            injected = false;
            if (L.recurrent) gdn_forward(l, L, B);
            else attn_forward(l, L, B);
            if (dbg) debug("attn_out", l, out.p, D);
            if (!injected) hc_inject(B);  // (a single token's write-back happens in the projection)
            after_stage = lh.route;
            hc_mix(L.hc_ffn, 0, B, lh.hc_ffn, lh.ffn_up);
            if (dbg) debug("ffn_in", l, mixed.p, D);
            after_stage = l + 1 < c.n_layer || (logits && n_logits > 0) ? lh.next : 0;
            injected = false;
            moe_forward(L, B);
            if (dbg) debug("ffn_out", l, out.p, D);
            if (!injected) hc_inject(B);
            if (dbg) debug("l_out", l, hc.p, HD);
        }
        if (logits && n_logits > 0) {
            const uint32_t b0 = B - n_logits;
            after_stage = hint_head;
            hc_mix(m.out_hc, b0, B, hint_out_down, hint_out_up);
            if (dbg) debug("result_norm", -1, mixed.p + size_t(b0) * D, D);
            Tm tm(prof.head);
            Job j{m.output, mixed.p + size_t(b0) * D, D, logits, c.n_vocab, n_logits};
            run_jobs(&j, 1, hint_first);  // the caller samples next, then feeds the first layer
        }
        if (B >= 2) tok2 = toks[B - 2];
        else tok2 = tok1;
        tok1 = toks[B - 1];
        n_past += B;
        prof.tokens += B;
    }
};

Context::Context(const Model& model, ThreadPool& tp) : impl_(new Impl(model, tp)) {}
Context::~Context() = default;
void Context::reset() { impl_->reset(); }
uint32_t Context::n_past() const { return impl_->n_past; }
void Context::eval(int32_t token, float* logits) { impl_->forward(&token, 1, logits, logits ? 1 : 0); }
void Context::eval(const int32_t* tokens, size_t n, float* logits) {
    // passes of at most batch_size tokens, of equal size: wide batches are the efficient ones
    const size_t bs = std::max<uint32_t>(1, impl_->batch_size);
    for (size_t i = 0, left = (n + bs - 1) / bs; i < n; left--) {
        const uint32_t B = static_cast<uint32_t>((n - i + left - 1) / left);
        const bool last = i + B == n;
        impl_->forward(tokens + i, B, last ? logits : nullptr, last && logits ? 1 : 0);
        i += B;
    }
}
void Context::eval_all(const int32_t* tokens, size_t n, float* logits) {
    const size_t bs = std::max<uint32_t>(1, impl_->batch_size);
    for (size_t i = 0; i < n;) {
        const uint32_t B = static_cast<uint32_t>(std::min(bs, n - i));
        impl_->forward(tokens + i, B, logits + i * impl_->c.n_vocab, B);
        i += B;
    }
}
void Context::set_batch_size(uint32_t n) { impl_->batch_size = std::max<uint32_t>(1, n); }
uint32_t Context::batch_size() const { return impl_->batch_size; }
std::shared_ptr<const Context::Snapshot> Context::save() const { return impl_->save(); }
bool Context::restore(const Snapshot& snap) { return impl_->restore(snap); }
Profile& Context::profile() { return impl_->prof; }
void Context::set_debug(DebugFn fn, void* ud) { impl_->dbg = fn; impl_->dbg_ud = ud; }
void Context::set_fast(bool on) { impl_->fast = on; }
bool Context::fast() const { return impl_->fast; }

}  // namespace q4
