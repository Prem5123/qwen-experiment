// dump_logits: reference-logit oracle for the q4 engine.
//
// Development-only tool. Links against an unmodified upstream libllama (llama.cpp)
// and writes the logits llama.cpp computes for a prompt in the Q4REF1 format
// (see README.md next to this file). It is NOT part of the q4 product.
//
// Build: see README.md ("Rebuilding dump_logits").

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#include <sys/stat.h>

static void die(const char * fmt, ...) __attribute__((format(printf, 1, 2), noreturn));
static void die(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "dump_logits: error: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

struct args_t {
    std::string model;
    std::string text_file;
    std::string ids_file;
    std::string out;
    std::string ids_out;
    std::string dump_nodes;
    bool dump_all_nodes = false;
    bool kv_f32 = false;       // --kv-f32: keep the attention K/V cache in f32 (llama.cpp's default is f16)
    std::string node_prefix;   // --node-prefix: restrict --dump-nodes to names with this prefix
    int nodes_from = 0;        // --nodes-from: restrict --dump-nodes to decode calls >= this index
    int  mode    = 0;
    int  topk    = 64;
    int  ngl     = -1;   // -1 = all layers on GPU
    int  threads = 0;    // 0 = number of performance cores
    int  batch   = 0;    // 0 = whole prompt in one decode call
    int  ctx     = 0;    // 0 = n_tokens (rounded up by llama.cpp to a multiple of 256)
    std::string fa = "auto";
    bool repack  = false; // CPU weight repacking (extra buffer types); off by default: it copies the weights into anonymous memory
    bool verbose = false;
};

static void usage() {
    fprintf(stderr,
        "usage: dump_logits -m MODEL.gguf (--text-file F | --ids-file F) -o OUT.q4ref [options]\n"
        "  --mode 0|1          0: full logits for every position; 1: top-k per position + full last row (default 0)\n"
        "  --topk K            k for mode 1 (default 64)\n"
        "  --ngl N             layers offloaded to the GPU, -1 = all (default -1)\n"
        "  --threads N         CPU threads (default: performance-core count)\n"
        "  --batch N           tokens per llama_decode call, 0 = whole prompt (default 0); 1 = token by token\n"
        "  --ctx N             context size (default: n_tokens; llama.cpp rounds up to a multiple of 256)\n"
        "  --fa auto|on|off    flash attention (default auto)\n"
        "  --repack            allow CPU weight repacking (doubles resident memory for CPU layers; default off)\n"
        "  --ids-out F         also write the token ids (whitespace separated) to F\n"
        "  --kv-f32            f32 attention K/V cache (default: llama.cpp's f16); combine with --fa off for an all-f32 attention\n"
        "  --node-prefix P     with --dump-nodes: only nodes whose name starts with P\n"
        "  --nodes-from N      with --dump-nodes: only decode calls with index >= N\n"
        "  --dump-nodes DIR    dump every named graph node via cb_eval (use with short prompts; with --batch N each decode call is dumped)\n"
        "  --dump-all-nodes    with --dump-nodes: also dump ggml's auto-named nodes (views, reshapes, node_N, caches)\n"
        "  -v                  keep llama.cpp's log output\n");
}

static args_t parse_args(int argc, char ** argv) {
    args_t a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); die("missing value for %s", k.c_str()); }
            return argv[++i];
        };
        if      (k == "-m" || k == "--model") a.model = next();
        else if (k == "--text-file")  a.text_file = next();
        else if (k == "--ids-file")   a.ids_file = next();
        else if (k == "-o" || k == "--out") a.out = next();
        else if (k == "--ids-out")    a.ids_out = next();
        else if (k == "--dump-nodes") a.dump_nodes = next();
        else if (k == "--dump-all-nodes") a.dump_all_nodes = true;
        else if (k == "--node-prefix") a.node_prefix = next();
        else if (k == "--nodes-from") a.nodes_from = atoi(next().c_str());
        else if (k == "--mode")       a.mode = std::stoi(next());
        else if (k == "--topk")       a.topk = std::stoi(next());
        else if (k == "--ngl")        a.ngl = std::stoi(next());
        else if (k == "--threads")    a.threads = std::stoi(next());
        else if (k == "--batch")      a.batch = std::stoi(next());
        else if (k == "--ctx")        a.ctx = std::stoi(next());
        else if (k == "--fa")         a.fa = next();
        else if (k == "--kv-f32")     a.kv_f32 = true;
        else if (k == "--repack")     a.repack = true;
        else if (k == "-v")           a.verbose = true;
        else if (k == "-h" || k == "--help") { usage(); exit(0); }
        else { usage(); die("unknown argument %s", k.c_str()); }
    }
    if (a.model.empty() || a.out.empty() || (a.text_file.empty() == a.ids_file.empty())) {
        usage();
        die("need -m, -o and exactly one of --text-file / --ids-file");
    }
    if (a.mode != 0 && a.mode != 1) die("--mode must be 0 or 1");
    if (a.mode == 1 && a.topk <= 0) die("--topk must be > 0");
    if (a.batch < 0) die("--batch must be >= 0");
    return a;
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot open %s", path.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// ---------------------------------------------------------------------------------------------
// node dumping through the scheduler eval callback
// ---------------------------------------------------------------------------------------------

struct node_dump_ctx {
    std::string dir;
    bool        all   = false;  // also dump ggml's auto-named nodes (node_N, "x (view)", cache views, ...)
    FILE *      index = nullptr;
    int         seq   = 0;
    int         call  = 0;      // index of the llama_process call (= first position of the chunk / batch)
    int         n_skipped = 0;
    std::string prefix;         // if set, only nodes whose name starts with it are dumped
    int         from_call = 0;  // only decode calls with index >= from_call are dumped
    std::vector<uint8_t> raw;
    std::vector<float>   f32;
};

static float elem_to_f32(const uint8_t * p, ggml_type type, bool * ok) {
    *ok = true;
    switch (type) {
        case GGML_TYPE_F32:  return *(const float *) p;
        case GGML_TYPE_F16:  return ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(*(const ggml_bf16_t *) p);
        case GGML_TYPE_I32:  return (float) *(const int32_t *) p;
        case GGML_TYPE_I16:  return (float) *(const int16_t *) p;
        case GGML_TYPE_I8:   return (float) *(const int8_t  *) p;
        case GGML_TYPE_I64:  return (float) *(const int64_t *) p;
        default: *ok = false; return 0.0f;
    }
}

// "attn_norm-12" -> layer 12; names without a numeric "-N" suffix -> -1
static int layer_of(const char * name, std::string & base) {
    base = name;
    const char * dash = strrchr(name, '-');
    if (!dash || dash[1] == '\0') return -1;
    for (const char * c = dash + 1; *c; ++c) {
        if (*c < '0' || *c > '9') return -1;
    }
    base.assign(name, dash - name);
    return atoi(dash + 1);
}

static bool node_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * d = (node_dump_ctx *) user_data;
    const char * name = ggml_get_name(t);
    // "named" = a name given by the model graph builder through its cb(cur, name, il) hook.
    // ggml's automatic names (node_N, leaf_N, "<src> (view)", "<src> (reshaped)", ...) and the
    // memory-cache views (cache_*) are skipped unless --dump-all-nodes is given.
    const bool named = name && name[0] != '\0' && name[0] != ' ' && d->call >= d->from_call &&
        (d->prefix.empty() || strncmp(name, d->prefix.c_str(), d->prefix.size()) == 0) &&
        (d->all || (strncmp(name, "node_", 5) != 0 && strncmp(name, "leaf_", 5) != 0 &&
                    strncmp(name, "cache_", 6) != 0 && strstr(name, " (") == nullptr));
    if (ask) {
        return named;
    }
    if (!named) return true;

    std::string base;
    const int il = layer_of(name, base);

    const size_t nbytes = ggml_nbytes(t);
    d->raw.resize(nbytes);
    if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
        ggml_backend_tensor_get(t, d->raw.data(), 0, nbytes);
    } else if (t->data) {
        memcpy(d->raw.data(), t->data, nbytes);
    } else {
        d->n_skipped++;
        return true;
    }

    const int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2], ne3 = t->ne[3];
    const int64_t n = ne0 * ne1 * ne2 * ne3;
    if (ggml_is_quantized(t->type)) {
        fprintf(d->index, "%d\t%d\t%s\t%d\t%s\t%s\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t-\n",
                d->seq++, d->call, name, il, ggml_op_desc(t), ggml_type_name(t->type), ne0, ne1, ne2, ne3);
        d->n_skipped++;
        return true;
    }
    d->f32.resize(n);
    bool ok = true;
    int64_t k = 0;
    for (int64_t i3 = 0; i3 < ne3; ++i3)
    for (int64_t i2 = 0; i2 < ne2; ++i2)
    for (int64_t i1 = 0; i1 < ne1; ++i1)
    for (int64_t i0 = 0; i0 < ne0; ++i0) {
        const size_t off = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0];
        d->f32[k++] = elem_to_f32(d->raw.data() + off, t->type, &ok);
        if (!ok) break;
    }
    if (!ok) {
        fprintf(d->index, "%d\t%d\t%s\t%d\t%s\t%s\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t-\n",
                d->seq++, d->call, name, il, ggml_op_desc(t), ggml_type_name(t->type), ne0, ne1, ne2, ne3);
        d->n_skipped++;
        return true;
    }

    std::string fname = name;
    for (char & c : fname) {
        if (!(isalnum((unsigned char) c) || c == '-' || c == '_' || c == '.')) c = '_';
    }
    char prefix[32];
    snprintf(prefix, sizeof(prefix), "%05d_p%d_", d->seq, d->call);
    fname = prefix + fname + ".f32";
    const std::string path = d->dir + "/" + fname;
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) die("cannot write %s", path.c_str());
    fwrite(d->f32.data(), sizeof(float), n, f);
    fclose(f);

    fprintf(d->index, "%d\t%d\t%s\t%d\t%s\t%s\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%s\n",
            d->seq++, d->call, name, il, ggml_op_desc(t), ggml_type_name(t->type), ne0, ne1, ne2, ne3, fname.c_str());
    return true;
}

// ---------------------------------------------------------------------------------------------

static bool g_verbose = false;
static void log_cb(enum ggml_log_level level, const char * text, void *) {
    if (g_verbose || level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static void put_u32(FILE * f, uint32_t v) { fwrite(&v, 4, 1, f); }  // host is little-endian (arm64)

int main(int argc, char ** argv) {
    args_t a = parse_args(argc, argv);
    g_verbose = a.verbose;

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    if (a.threads <= 0) {
        int perf = 0;
        size_t sz = sizeof(perf);
        FILE * p = popen("sysctl -n hw.perflevel0.physicalcpu 2>/dev/null", "r");
        if (p) { if (fscanf(p, "%d", &perf) != 1) perf = 0; pclose(p); }
        (void) sz;
        a.threads = perf > 0 ? perf : 4;
    }

    // ---- model
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers    = a.ngl;
    mp.use_extra_bufts = a.repack;
    // --ngl 0 means CPU only: give llama.cpp an empty device list so the Metal backend is not used at all
    // (otherwise it still offloads large-batch matmuls to the GPU, see op_offload below)
    static ggml_backend_dev_t no_devices[1] = { nullptr };
    if (a.ngl == 0) mp.devices = no_devices;
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) die("failed to load model %s", a.model.c_str());
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    // ---- tokens
    std::vector<llama_token> tokens;
    if (!a.text_file.empty()) {
        const std::string text = read_file(a.text_file);
        // add_special = true: llama.cpp adds BOS/EOS only if the GGUF metadata asks for it
        // parse_special = true: special-token text (e.g. <|im_start|>) maps to the special id
        int n = -llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, true, true);
        if (n <= 0) die("tokenization failed");
        tokens.resize(n);
        int n2 = llama_tokenize(vocab, text.data(), (int32_t) text.size(), tokens.data(), n, true, true);
        if (n2 != n) die("tokenization size mismatch %d vs %d", n2, n);
    } else {
        std::istringstream ss(read_file(a.ids_file));
        long long v;
        while (ss >> v) {
            if (v < 0 || v >= n_vocab) die("token id %lld out of range [0, %d)", v, n_vocab);
            tokens.push_back((llama_token) v);
        }
        if (!ss.eof()) die("garbage in %s", a.ids_file.c_str());
    }
    const int n_tok = (int) tokens.size();
    if (n_tok == 0) die("empty prompt");
    fprintf(stderr, "dump_logits: n_tokens=%d n_vocab=%d add_bos=%d add_eos=%d threads=%d ngl=%d\n",
            n_tok, n_vocab, (int) llama_vocab_get_add_bos(vocab), (int) llama_vocab_get_add_eos(vocab), a.threads, a.ngl);

    if (!a.ids_out.empty()) {
        FILE * f = fopen(a.ids_out.c_str(), "w");
        if (!f) die("cannot write %s", a.ids_out.c_str());
        for (int i = 0; i < n_tok; ++i) fprintf(f, "%d%c", tokens[i], (i + 1 == n_tok) ? '\n' : ' ');
        fclose(f);
    }

    // ---- context
    node_dump_ctx nd;
    if (!a.dump_nodes.empty()) {
        if (n_tok > 8 && a.node_prefix.empty()) fprintf(stderr, "dump_logits: warning: --dump-nodes with %d tokens (intended for <= 8)\n", n_tok);
        mkdir(a.dump_nodes.c_str(), 0755);
        nd.dir = a.dump_nodes;
        nd.all = a.dump_all_nodes;
        nd.prefix = a.node_prefix;
        nd.from_call = a.nodes_from;
        nd.index = fopen((a.dump_nodes + "/index.tsv").c_str(), "w");
        if (!nd.index) die("cannot write %s/index.tsv", a.dump_nodes.c_str());
        fprintf(nd.index, "# seq\tpos0\tname\tlayer\top\ttype\tne0\tne1\tne2\tne3\tfile   (pos0 = first position of the decode call; f32, ne0 fastest; '-' = not dumped)\n");
    }
    const int batch = (a.batch == 0 || a.batch > n_tok) ? n_tok : a.batch;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) std::max(a.ctx, n_tok);
    cp.n_batch         = (uint32_t) batch;
    cp.n_ubatch        = (uint32_t) batch;
    cp.n_seq_max       = 1;
    cp.n_threads       = a.threads;
    cp.n_threads_batch = a.threads;
    cp.embeddings      = false;
    cp.no_perf         = false;
    cp.op_offload      = a.ngl != 0;
    if      (a.fa == "on")  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    else if (a.fa == "off") cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    else                    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (a.kv_f32) { cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; }
    if (!a.dump_nodes.empty()) {
        cp.cb_eval           = node_cb;
        cp.cb_eval_user_data = &nd;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("failed to create context");
    if ((int) llama_n_ctx(ctx) < n_tok) die("context %u < n_tokens %d", llama_n_ctx(ctx), n_tok);
    if ((int) llama_n_batch(ctx) < batch || (int) llama_n_ubatch(ctx) < batch) {
        die("llama.cpp reduced the batch (n_batch=%u n_ubatch=%u, wanted %d)", llama_n_batch(ctx), llama_n_ubatch(ctx), batch);
    }
    fprintf(stderr, "dump_logits: n_ctx=%u n_batch=%u n_ubatch=%u (n_ctx_train=%d)\n",
            llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx), llama_model_n_ctx_train(model));

    // ---- output header
    FILE * out = fopen(a.out.c_str(), "wb");
    if (!out) die("cannot write %s", a.out.c_str());
    const char magic[8] = {'Q', '4', 'R', 'E', 'F', '1', 0, 0};
    fwrite(magic, 1, 8, out);
    put_u32(out, (uint32_t) n_tok);
    put_u32(out, (uint32_t) n_vocab);
    put_u32(out, (uint32_t) a.mode);
    put_u32(out, (uint32_t) (a.mode == 1 ? a.topk : 0));
    fwrite(tokens.data(), sizeof(int32_t), n_tok, out);

    // ---- evaluate
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    std::vector<int32_t> order(n_vocab);
    std::vector<float>   last(n_vocab);
    const int k = std::min(a.topk, n_vocab);
    int n_bad = 0;
    const int64_t t0 = ggml_time_us();

    for (int start = 0; start < n_tok; start += batch) {
        const int n = std::min(batch, n_tok - start);
        llama_batch_ext_clear(b);
        nd.call = start;
        for (int j = 0; j < n; ++j) {
            const int32_t idx = llama_batch_ext_add_token(b, 0, tokens[start + j]);
            if (idx != j) die("llama_batch_ext_add_token returned %d", idx);
            const llama_pos pos = start + j;
            if (!llama_batch_ext_set_pos(b, idx, &pos)) die("set_pos failed");
            if (!llama_batch_ext_set_output_logits(b, idx, true)) die("set_output failed");
        }
        const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
        if (rc != 0) die("llama_process failed with %d at position %d", rc, start);

        for (int j = 0; j < n; ++j) {
            const float * row = llama_get_logits_ith(ctx, j);
            if (!row) die("no logits for batch index %d", j);
            for (int v = 0; v < n_vocab; ++v) if (!std::isfinite(row[v])) { n_bad++; break; }
            if (a.mode == 0) {
                fwrite(row, sizeof(float), n_vocab, out);
            } else {
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t x, int32_t y) {
                    return row[x] > row[y] || (row[x] == row[y] && x < y);
                });
                fwrite(order.data(), sizeof(int32_t), k, out);
                for (int i = 0; i < k; ++i) fwrite(&row[order[i]], sizeof(float), 1, out);
            }
            if (start + j == n_tok - 1) memcpy(last.data(), row, n_vocab * sizeof(float));
        }
    }
    const int64_t t1 = ggml_time_us();
    if (a.mode == 1) fwrite(last.data(), sizeof(float), n_vocab, out);
    if (fclose(out) != 0) die("write error on %s", a.out.c_str());

    // the last position in memory must be n_tok-1 (no shift / truncation). seq_pos_min is not checked:
    // this model uses hybrid memory and the recurrent part only keeps the latest position, so
    // llama_memory_seq_pos_min reports n_tok-1 as well.
    llama_memory_t mem = llama_get_memory(ctx);
    const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
    if (pmax != n_tok - 1) die("memory ends at position %d, expected %d", pmax, n_tok - 1);

    int amax = (int) (std::max_element(last.begin(), last.end()) - last.begin());
    char piece[256] = {0};
    llama_token_to_piece(vocab, amax, piece, sizeof(piece) - 1, 0, true);
    fprintf(stderr, "dump_logits: wrote %s (%d positions, mode %d) in %.2f s; non-finite rows: %d; next-token argmax %d '%s'\n",
            a.out.c_str(), n_tok, a.mode, (t1 - t0) / 1e6, n_bad, amax, piece);

    if (nd.index) {
        fclose(nd.index);
        fprintf(stderr, "dump_logits: dumped %d nodes to %s (%d not dumped)\n", nd.seq, nd.dir.c_str(), nd.n_skipped);
    }

    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return n_bad ? 2 : 0;
}
