// Token sampler and UTF-8-safe streaming detokenizer.
//
// Contract: specs/SLICE-3-FORWARD-PARITY.md §4.
//  * temperature <= 0 is greedy argmax (ties -> lowest token id); no RNG draw.
//  * Otherwise the HF-style chain on the logits: temperature scaling ->
//    softmax (FP64, max-shifted) -> top_k (0 = off) -> top_p (nucleus; the
//    smallest prefix of the probability-sorted list whose mass >= top_p;
//    1.0 = off) -> min_p (drop tokens with p < min_p * p_max; 0 = off) ->
//    renormalize -> one draw from a deterministic splitmix64 stream seeded by
//    `seed`. Ordering ties are broken by the lower token id, so a given
//    (logits, params, seed) always yields the same token on every host.
//  * Non-finite logits fail closed (sample() returns -1 and sets *err).
//  * Recommended OBLITERATED defaults: T = 0.7, top_p = 0.95, min_p = 0.08,
//    top_k = 0 (SamplerParams{} defaults).
//
// Plain C++ (no Metal / Objective-C).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace q4m {

struct SamplerParams {
    float temperature = 0.7f;
    float top_p = 0.95f;
    float min_p = 0.08f;
    int32_t top_k = 0;
    uint64_t seed = 0x5EED5EED5EED5EEDull;

    // Fails on NaN / negative temperature, top_p outside (0, 1], min_p
    // outside [0, 1] or a negative top_k.
    bool valid(std::string* err) const;
};

// splitmix64 stream (deterministic across hosts / compilers).
class SamplerRng {
public:
    explicit SamplerRng(uint64_t seed = 0) : s_(seed) {}
    void seed(uint64_t s) { s_ = s; }
    uint64_t next_u64();
    double next_unit();  // uniform in [0, 1) with 53 random bits

private:
    uint64_t s_;
};

class Sampler {
public:
    explicit Sampler(const SamplerParams& p = SamplerParams()) : p_(p), rng_(p.seed) {}
    void reset(const SamplerParams& p) {
        p_ = p;
        rng_.seed(p.seed);
    }
    const SamplerParams& params() const { return p_; }

    // Returns the sampled token id (or -1 on invalid params / logits).
    int32_t sample(std::span<const float> logits, std::string* err = nullptr);

    // The renormalized candidate distribution the next draw would use
    // (token ids ascending by rank, probabilities summing to 1). Exposed for
    // tests; greedy yields one candidate with probability 1.
    bool candidates(std::span<const float> logits, std::vector<std::pair<int32_t, double>>* out,
                    std::string* err = nullptr) const;

private:
    SamplerParams p_;
    SamplerRng rng_;
};

// argmax with ties -> lowest index; -1 for empty or non-finite input.
int32_t greedy_argmax(std::span<const float> logits);

// The filtered candidate list (token id, probability) Sampler::candidates
// returns, for explicit parameters: the single shared implementation of the
// temperature / top_k / top_p / min_p chain (Sampler::sample draws from it).
bool sampler_candidates(std::span<const float> logits, const SamplerParams& sp,
                        std::vector<std::pair<int32_t, double>>* out, std::string* err = nullptr);

// Slice 10 (specs/SLICE-10-SPECULATIVE.md §3.3): the same filtered,
// renormalized distribution as a dense vector over the vocabulary
// (probs->size() == logits.size(); 0 for every filtered-out token). Greedy
// (temperature <= 0) yields a one-hot vector at the lowest-id argmax.
// Shared by Sampler::sample (through sampler_candidates) and
// spec_verify_step, so speculative filtering is exactly the sampler's.
// Fails closed (probs cleared) on invalid params or non-finite logits.
bool sampler_filtered_probs(std::span<const float> logits, const SamplerParams& sp, std::vector<float>* probs,
                            std::string* err = nullptr);

// Streams detokenized bytes to the caller without ever splitting a UTF-8
// sequence: push() returns the longest complete prefix of everything
// buffered so far; finish() returns whatever remains (a truncated sequence
// at end of generation is emitted as-is).
class Utf8Stream {
public:
    std::string push(std::string_view bytes);
    std::string finish();
    size_t pending() const { return buf_.size(); }

private:
    std::string buf_;
};

}  // namespace q4m
