// Lossless speculative decoding (see speculative.hpp for the contract).
#include "speculative.hpp"

#include <cmath>

namespace q4m {

namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

constexpr uint64_t kRngFallback = 0x9E3779B97F4A7C15ull;

}  // namespace

// ---------------------------------------------------------------------------
// NgramDrafter
// ---------------------------------------------------------------------------
NgramDrafter::NgramDrafter()
    : ring_(kWindow, 0), slots_(static_cast<size_t>(kBuckets) * kSlots, 0), next_(kBuckets, 0) {}

void NgramDrafter::reset() {
    std::fill(slots_.begin(), slots_.end(), 0);
    std::fill(next_.begin(), next_.end(), 0);
    total_ = 0;
}

uint64_t NgramDrafter::host_bytes() const {
    return ring_.capacity() * sizeof(int32_t) + slots_.capacity() * sizeof(uint64_t) + next_.capacity();
}

uint32_t NgramDrafter::bucket(int32_t a, int32_t b, int32_t c) {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ull;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4Full;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667B19E3779F9ull;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return static_cast<uint32_t>(h >> (64 - kBucketBits));
}

void NgramDrafter::push(int32_t tok) {
    ring_[total_ % kWindow] = tok;
    ++total_;
    if (total_ < 3) return;
    const uint64_t p = total_ - 1;
    const uint32_t b = bucket(at(p - 2), at(p - 1), at(p));
    uint8_t& nx = next_[b];
    slots_[static_cast<size_t>(b) * kSlots + nx] = p + 1;
    nx = static_cast<uint8_t>((nx + 1) % kSlots);
}

void NgramDrafter::observe(std::span<const int32_t> tokens) {
    for (int32_t t : tokens) push(t);
}

std::vector<int32_t> NgramDrafter::draft(uint32_t max_draft, uint32_t min_match, uint32_t max_match,
                                         uint32_t* match_len) const {
    if (match_len) *match_len = 0;
    std::vector<int32_t> out;
    min_match = std::max(min_match, kMinMatch);
    max_match = std::min(max_match, kMaxMatchCap);
    if (max_draft == 0 || max_match < min_match || total_ < 4) return out;
    const uint64_t last = total_ - 1;
    const uint64_t lo = total_ > kWindow ? total_ - kWindow : 0;  // oldest position still in the ring
    const uint32_t b = bucket(at(last - 2), at(last - 1), at(last));
    uint32_t best_len = 0;
    uint64_t best_end = 0;
    // Most recent slot first (round-robin order), so a strictly longer match
    // is needed to displace a more recent one.
    for (uint32_t k = 0; k < kSlots; ++k) {
        const uint32_t idx = (next_[b] + kSlots - 1 - k) % kSlots;
        const uint64_t v = slots_[static_cast<size_t>(b) * kSlots + idx];
        if (v == 0) continue;
        const uint64_t p = v - 1;
        if (p >= last || p < lo + 2) continue;  // the suffix itself, or evicted from the window
        uint32_t m = 0;
        while (m < max_match && p >= lo + m && at(p - m) == at(last - m)) ++m;
        if (m >= min_match && m > best_len) {
            best_len = m;
            best_end = p;
            if (m == max_match) break;
        }
    }
    if (best_len == 0) return out;
    out.reserve(max_draft);
    for (uint64_t j = 0; j < max_draft && best_end + 1 + j < total_; ++j) out.push_back(at(best_end + 1 + j));
    if (match_len) *match_len = best_len;
    return out;
}

// ---------------------------------------------------------------------------
// Exact speculative verification
// ---------------------------------------------------------------------------
double spec_rng_unit(uint64_t* state) {
    uint64_t x = *state ? *state : kRngFallback;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    const uint64_t r = x * 0x2545F4914F6CDD1Dull;
    return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
}

int32_t spec_sample_dense(std::span<const float> probs, uint64_t* state) {
    double z = 0.0;
    int32_t last_pos = -1;
    for (size_t v = 0; v < probs.size(); ++v) {
        if (probs[v] > 0.0f) {
            z += static_cast<double>(probs[v]);
            last_pos = static_cast<int32_t>(v);
        }
    }
    if (last_pos < 0 || !(z > 0.0) || !std::isfinite(z)) return -1;
    const double u = spec_rng_unit(state) * z;
    double cum = 0.0;
    for (size_t v = 0; v < probs.size(); ++v) {
        if (probs[v] > 0.0f) {
            cum += static_cast<double>(probs[v]);
            if (u < cum) return static_cast<int32_t>(v);
        }
    }
    return last_pos;  // rounding: u landed in the last ulp of mass
}

bool spec_verify_step(const SpecDraft& draft, std::span<const float> target_all_logits, uint32_t n_vocab,
                      const SamplerParams& sp, uint64_t* rng_state, SpecVerifyResult* out, std::string* err) {
    if (!out) {
        set_err(err, "spec_verify_step: needs an output result");
        return false;
    }
    out->accepted = 0;
    out->emitted.clear();
    if (!sp.valid(err)) return false;
    const size_t K = draft.tokens.size();
    if (n_vocab == 0 || target_all_logits.size() != (K + 1) * static_cast<size_t>(n_vocab)) {
        set_err(err, "spec_verify_step: target logits must hold (K + 1) * n_vocab floats");
        return false;
    }
    if (!draft.draft_probs.empty() && draft.draft_probs.size() != K) {
        set_err(err, "spec_verify_step: draft_probs must be empty or hold one entry per draft token");
        return false;
    }
    for (size_t i = 0; i < K; ++i) {
        const int32_t d = draft.tokens[i];
        if (d < 0 || static_cast<uint32_t>(d) >= n_vocab) {
            set_err(err, "spec_verify_step: draft token " + std::to_string(d) + " at index " + std::to_string(i) +
                             " is outside the vocabulary");
            return false;
        }
        if (!draft.draft_probs.empty() && !draft.draft_probs[i].empty()) {
            const auto& q = draft.draft_probs[i];
            if (q.size() != n_vocab) {
                set_err(err, "spec_verify_step: draft probabilities must hold n_vocab entries");
                return false;
            }
            for (float x : q) {
                if (!std::isfinite(x) || x < 0.0f) {
                    set_err(err, "spec_verify_step: draft probabilities must be finite and >= 0");
                    return false;
                }
            }
        }
    }
    for (float l : target_all_logits) {
        if (!std::isfinite(l)) {
            set_err(err, "spec_verify_step: non-finite target logit");
            return false;
        }
    }
    auto row = [&](size_t i) { return target_all_logits.subspan(i * n_vocab, n_vocab); };
    std::vector<int32_t>& em = out->emitted;
    em.reserve(K + 1);

    if (sp.temperature <= 0.0f) {
        for (size_t i = 0; i < K; ++i) {
            const int32_t t = greedy_argmax(row(i));
            if (t < 0) {
                set_err(err, "spec_verify_step: non-finite target logit");
                return false;
            }
            if (t != draft.tokens[i]) {
                out->accepted = static_cast<uint32_t>(i);
                em.push_back(t);
                return true;
            }
            em.push_back(t);
        }
        const int32_t bonus = greedy_argmax(row(K));
        if (bonus < 0) {
            set_err(err, "spec_verify_step: non-finite target logit");
            return false;
        }
        out->accepted = static_cast<uint32_t>(K);
        em.push_back(bonus);
        return true;
    }

    if (!rng_state) {
        set_err(err, "spec_verify_step: stochastic verification needs an RNG state");
        return false;
    }
    std::vector<float> p, r(n_vocab);
    for (size_t i = 0; i < K; ++i) {
        if (!sampler_filtered_probs(row(i), sp, &p, err)) return false;
        const int32_t d = draft.tokens[i];
        const bool delta = draft.draft_probs.empty() || draft.draft_probs[i].empty();
        const double pd = static_cast<double>(p[static_cast<size_t>(d)]);
        const double u = spec_rng_unit(rng_state);
        int32_t emit = -1;
        if (delta) {
            if (u < pd || 1.0 - pd <= 1e-12) {
                em.push_back(d);
                continue;
            }
            for (uint32_t v = 0; v < n_vocab; ++v) r[v] = static_cast<int32_t>(v) == d ? 0.0f : p[v];
            emit = spec_sample_dense(r, rng_state);
        } else {
            const auto& q = draft.draft_probs[i];
            const double qd = static_cast<double>(q[static_cast<size_t>(d)]);
            const double alpha = qd > 0.0 ? std::min(1.0, pd / qd) : 1.0;
            if (u < alpha) {
                em.push_back(d);
                continue;
            }
            for (uint32_t v = 0; v < n_vocab; ++v) r[v] = std::max(0.0f, p[v] - q[v]);
            emit = spec_sample_dense(r, rng_state);
            // p == q up to float rounding: the residual has no mass; p itself
            // is then the (identical) target distribution.
            if (emit < 0) emit = spec_sample_dense(p, rng_state);
        }
        if (emit < 0) {
            set_err(err, "spec_verify_step: empty residual distribution");
            return false;
        }
        out->accepted = static_cast<uint32_t>(i);
        em.push_back(emit);
        return true;
    }
    if (!sampler_filtered_probs(row(K), sp, &p, err)) return false;
    const int32_t bonus = spec_sample_dense(p, rng_state);
    if (bonus < 0) {
        set_err(err, "spec_verify_step: empty target distribution");
        return false;
    }
    out->accepted = static_cast<uint32_t>(K);
    em.push_back(bonus);
    return true;
}

}  // namespace q4m
