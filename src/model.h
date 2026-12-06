// Qwen4 (qwen4exp) model: weights bound from GGUF files and the per-sequence inference state.
//
// Architecture (text trunk), per layer:
//   hyper-connection mix -> [Gated DeltaNet | Qwen Sparse Attention] -> hyper-connection inject
//   hyper-connection mix -> mixture of experts (8 routed + 1 shared)  -> hyper-connection inject
// The residual is `hc` parallel streams of width n_embd; every sub-block reads a learned,
// input-dependent mix of the normalised streams and writes back with per-stream gains.
// One layer additionally injects hashed bigram/trigram embeddings (PLE) from a 160M-row table.
#pragma once

#include "common.h"
#include "gguf.h"
#include "kernels.h"
#include "threadpool.h"

namespace q4 {

struct ModelConfig {
    uint32_t n_layer = 0;   // trunk layers (the MTP block, if present, is not counted)
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
    uint64_t n_ctx_train = 0;
    float norm_eps = 1e-6f;

    // hyper-connections
    uint32_t hc = 0;       // number of residual streams
    uint32_t hc_rank = 0;  // bottleneck rank of the mixing network

    // sparse attention layers
    uint32_t n_head = 0, n_head_kv = 0, head_dim = 0, rope_dim = 0;
    float rope_theta = 0;
    uint32_t idx_heads = 0, idx_dim = 0;  // indexer query heads / head width
    uint32_t idx_budget = 0;              // attended tokens selected by the indexer
    uint32_t idx_ratio = 0;               // tokens per compressed key block

    // Gated DeltaNet layers
    uint32_t gdn_k_heads = 0, gdn_v_heads = 0, gdn_head_dim = 0, gdn_conv_kernel = 0;

    // mixture of experts
    uint32_t n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;

    // per-layer n-gram embeddings (PLE)
    int32_t ple_layer = -1;  // trunk layer index that receives the n-gram injection, -1 if none
    uint32_t ngram_size = 0, heads_per_ngram = 0, ple_conv_kernel = 0, ple_row_dim = 0;
    int32_t ple_eos = -1;
    std::vector<int64_t> ple_mult, ple_head_off, ple_head_vocab;

    std::vector<uint8_t> recurrent;  // per trunk layer: 1 = Gated DeltaNet, 0 = sparse attention
    bool has_mtp = false;
};

// Wall-clock seconds accumulated per component (profiling).
struct Profile {
    double embed = 0, ple = 0, hc = 0, gdn_proj = 0, gdn_state = 0, gdn_out = 0;
    double attn_proj = 0, attn_core = 0, attn_out = 0, moe_route = 0, moe_exp = 0, moe_down = 0;
    double head = 0;
    uint64_t tokens = 0;
    void reset() { *this = Profile(); }
    double total() const {
        return embed + ple + hc + gdn_proj + gdn_state + gdn_out + attn_proj + attn_core + attn_out +
               moe_route + moe_exp + moe_down + head;
    }
};

class Model {
public:
    // Loads one or more GGUF files (main model, n-gram table, in any order). Split siblings of
    // the form "...-00001-of-0000N.gguf" are discovered automatically from the first path.
    static std::unique_ptr<Model> load(const std::vector<std::string>& paths, std::string* err);
    ~Model();

    const ModelConfig& cfg() const;
    // The file that carries the tokenizer metadata.
    const GGUFFile& meta_file() const;
    uint64_t weight_bytes() const;
    // Touch every weight page once (sequentially, multi-threaded) so generation starts warm.
    void prefault(ThreadPool& tp) const;
    // Same, single-threaded and interruptible: meant to run on a helper thread while the
    // model is already in use. stop_background() makes it return early.
    void prefault_background() const;
    void stop_background() const;
    // Pins the weights (not the n-gram table) in RAM. Returns false if the OS refuses.
    bool lock_memory() const;

    struct Impl;
    const Impl& impl() const { return *impl_; }

private:
    Model();
    std::unique_ptr<Impl> impl_;
};

// Inference state of one sequence. Tokens are fed strictly in order; each call advances the
// position by one.
class Context {
public:
    Context(const Model& model, ThreadPool& tp);
    ~Context();

    void reset();
    uint32_t n_past() const;

    // Feed one token. If `logits` is non-null it receives n_vocab logits for the next token.
    void eval(int32_t token, float* logits);
    // Feed several tokens; only the last one produces logits (if `logits` is non-null).
    // The tokens are processed in equal passes of at most batch_size() over the layers, which
    // is several times faster than feeding them one by one (results agree up to float
    // rounding); wide passes run their products on the matrix unit (SME) where available.
    void eval(const int32_t* tokens, size_t n, float* logits);
    // Same, but writes the logits of every position: logits[i * n_vocab ...] for token i.
    void eval_all(const int32_t* tokens, size_t n, float* logits);
    void set_batch_size(uint32_t n);
    uint32_t batch_size() const;

    // Exact rollback support. A snapshot captures the recurrent state at the current position;
    // restoring it rewinds the sequence to that position (later tokens are forgotten). It stays
    // valid until reset() is called or an older snapshot is restored.
    struct Snapshot;
    std::shared_ptr<const Snapshot> save() const;
    bool restore(const Snapshot& snap);

    Profile& profile();

    // Debug hook: called with (name, layer, data, n) for intermediate activations.
    using DebugFn = void (*)(void* ud, const char* name, int layer, const float* data, size_t n);
    void set_debug(DebugFn fn, void* ud);

    // Fast mode: single-token products use 24-bit fixed-point activations with integer NEON
    // kernels. Their rounding error is the same size as float32's own (see kernels.h), so the
    // logits agree with the float32 path to round-off. Off = float32 arithmetic throughout.
    void set_fast(bool on);
    bool fast() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4
