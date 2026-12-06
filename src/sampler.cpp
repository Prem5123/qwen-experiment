#include "sampler.h"

#include <algorithm>
#include <cmath>

namespace q4 {

Sampler::Sampler(const SamplerParams& p, uint32_t n_vocab) : p_(p), n_vocab_(n_vocab), counts_(n_vocab, 0) {
    uint64_t seed = p.seed;
    if (seed == 0) {
        std::random_device rd;
        seed = (uint64_t(rd()) << 32) ^ rd();
    }
    rng_.seed(seed);
}

void Sampler::accept(int32_t token) {
    if (token < 0 || static_cast<uint32_t>(token) >= n_vocab_) return;
    if (counts_[token]++ == 0) seen_.push_back(token);
}

void Sampler::reset() {
    for (int32_t t : seen_) counts_[t] = 0;
    seen_.clear();
}

int32_t Sampler::sample(const float* logits) {
    const bool penalise = !seen_.empty() && (p_.presence_penalty != 0.0f || p_.repetition_penalty != 1.0f);
    auto adjusted = [&](int32_t id) {
        float v = logits[id];
        if (penalise && counts_[id]) {
            if (p_.repetition_penalty != 1.0f) v = v > 0 ? v / p_.repetition_penalty : v * p_.repetition_penalty;
            v -= p_.presence_penalty;
        }
        return v;
    };

    if (p_.temperature <= 0.0f) {
        int32_t best = 0;
        float bv = adjusted(0);
        for (uint32_t i = 1; i < n_vocab_; i++) {
            float v = adjusted(static_cast<int32_t>(i));
            if (v > bv) { bv = v; best = static_cast<int32_t>(i); }
        }
        last_prob_ = 1.0f;
        return best;
    }

    // Candidate set: the top-k adjusted logits (all tokens when top-k is disabled), sorted
    // descending. A bounded heap keeps the scan over the vocabulary cheap.
    const size_t k = p_.top_k > 0 ? std::min<size_t>(p_.top_k, n_vocab_) : n_vocab_;
    cand_.clear();
    auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    if (k == n_vocab_) {
        cand_.reserve(n_vocab_);
        for (uint32_t i = 0; i < n_vocab_; i++) cand_.emplace_back(adjusted(static_cast<int32_t>(i)), static_cast<int32_t>(i));
        std::sort(cand_.begin(), cand_.end(), better);
    } else {
        // With the comparator `better`, the heap front is the worst kept candidate.
        // When penalties can only lower logits, the raw logit is an upper bound for the adjusted
        // one, so anything not above the current k-th best can be skipped untouched.
        const bool raw_is_upper_bound = !penalise || (p_.presence_penalty >= 0.0f && p_.repetition_penalty >= 1.0f);
        float floor = -INFINITY;
        for (uint32_t i = 0; i < n_vocab_; i++) {
            float v = logits[i];
            if (raw_is_upper_bound && cand_.size() == k && v <= floor) continue;
            v = adjusted(static_cast<int32_t>(i));
            if (cand_.size() < k) {
                cand_.emplace_back(v, static_cast<int32_t>(i));
                std::push_heap(cand_.begin(), cand_.end(), better);
                if (cand_.size() == k) floor = cand_.front().first;
            } else if (v > floor) {
                std::pop_heap(cand_.begin(), cand_.end(), better);
                cand_.back() = {v, static_cast<int32_t>(i)};
                std::push_heap(cand_.begin(), cand_.end(), better);
                floor = cand_.front().first;
            }
        }
        std::sort(cand_.begin(), cand_.end(), better);
    }

    // temperature + softmax over the candidates
    probs_.resize(cand_.size());
    const float inv_t = 1.0f / p_.temperature;
    const float mx = cand_[0].first;
    double sum = 0;
    for (size_t i = 0; i < cand_.size(); i++) {
        probs_[i] = std::exp((cand_[i].first - mx) * inv_t);
        sum += probs_[i];
    }
    for (float& q : probs_) q = static_cast<float>(q / sum);

    // top-p: keep the smallest prefix whose mass reaches top_p
    size_t keep = probs_.size();
    if (p_.top_p < 1.0f) {
        double cum = 0;
        for (size_t i = 0; i < probs_.size(); i++) {
            cum += probs_[i];
            if (cum >= p_.top_p) { keep = i + 1; break; }
        }
    }
    // min-p: drop candidates below min_p times the best probability
    if (p_.min_p > 0.0f) {
        const float thr = p_.min_p * probs_[0];
        size_t m = 1;
        while (m < keep && probs_[m] >= thr) m++;
        keep = m;
    }
    double mass = 0;
    for (size_t i = 0; i < keep; i++) mass += probs_[i];

    const double u = (rng_() >> 11) * (1.0 / 9007199254740992.0) * mass;
    double acc = 0;
    size_t pick = keep - 1;
    for (size_t i = 0; i < keep; i++) {
        acc += probs_[i];
        if (u < acc) { pick = i; break; }
    }
    last_prob_ = static_cast<float>(probs_[pick] / mass);
    return cand_[pick].second;
}

}  // namespace q4
