// Token sampling: penalties -> temperature -> top-k -> top-p -> min-p -> draw.
// (Temperature is applied before the truncation filters, as the reference serving stacks do.)
#pragma once

#include <random>

#include "common.h"

namespace q4 {

struct SamplerParams {
    float temperature = 1.0f;   // <= 0 means greedy (argmax)
    int top_k = 20;             // <= 0 disables
    float top_p = 0.95f;        // >= 1 disables
    float min_p = 0.0f;         // <= 0 disables
    float presence_penalty = 0.0f;   // subtracted from logits of tokens already generated
    float repetition_penalty = 1.0f; // divides positive / multiplies negative logits of seen tokens
    uint64_t seed = 0;          // 0 picks a random seed
};

class Sampler {
public:
    Sampler(const SamplerParams& p, uint32_t n_vocab);

    // Picks the next token from `logits` (not modified).
    int32_t sample(const float* logits);
    // Records a generated token for the penalties.
    void accept(int32_t token);
    void reset();

    // Probability the last sample() assigned to the token it returned.
    float last_prob() const { return last_prob_; }

private:
    SamplerParams p_;
    uint32_t n_vocab_;
    std::mt19937_64 rng_;
    std::vector<uint32_t> counts_;   // occurrences of each token in the generated text
    std::vector<int32_t> seen_;      // distinct generated tokens
    std::vector<std::pair<float, int32_t>> cand_;
    std::vector<float> probs_;
    float last_prob_ = 1.0f;
};

}  // namespace q4
