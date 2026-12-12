// Lossless speculative decoding: zero-RAM N-gram burst drafter, exact
// (Leviathan et al. 2023) speculative verification and the shared
// draft -> verify -> commit decode loop.
//
// Contract: specs/SLICE-10-SPECULATIVE.md §3.3 / §3.4.
//  * NgramDrafter keeps the last kWindow tokens in a fixed ring plus a
//    fixed hash index (3-gram -> the kSlots most recent end positions per
//    bucket); push() never allocates, draft() is O(kSlots * max_match)
//    regardless of the sequence length. draft() returns the continuation of
//    the most recent earlier occurrence of the longest matching suffix
//    (m = max_match .. min_match, m >= 3; ties -> most recent).
//  * spec_verify_step(): greedy (temperature <= 0) is exact argmax
//    verification (lowest id on ties, exactly Sampler::sample); stochastic
//    is exact rejection sampling against the sampler's filtered
//    distribution p_i (sampler_filtered_probs): a deterministic (delta)
//    draft d is accepted with probability p_i(d), else a token is drawn from
//    p_i with d removed; a probabilistic draft d ~ q_i is accepted with
//    probability min(1, p_i(d) / q_i(d)), else drawn from max(0, p_i - q_i).
//    Either way every emitted token is distributed exactly as p.
//    Fails closed on any non-finite logit, invalid token id or shape.
//  * spec_decode(): the one decode loop the CLI and the server share (see
//    its comment). Operational counters only, never token content.
//
// Pure C++20 header (no Objective-C, no Metal).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "sampler.hpp"

namespace q4m {

class NgramDrafter {
public:
    static constexpr uint32_t kWindow = 65536;    // tokens of history kept
    static constexpr uint32_t kBucketBits = 15;
    static constexpr uint32_t kBuckets = 1u << kBucketBits;
    static constexpr uint32_t kSlots = 8;         // most recent positions per bucket
    static constexpr uint32_t kMinMatch = 3;      // the index is a 3-gram index
    static constexpr uint32_t kMaxMatchCap = 64;  // upper bound accepted for max_match

    NgramDrafter();
    void reset();
    void observe(std::span<const int32_t> tokens);
    void push(int32_t tok);

    // Up to max_draft continuation tokens (see the file comment). Empty when
    // nothing of length >= max(min_match, 3) matches an earlier occurrence.
    // *match_len (optional) receives the matched suffix length (0 = none).
    std::vector<int32_t> draft(uint32_t max_draft, uint32_t min_match = 3, uint32_t max_match = 8,
                               uint32_t* match_len = nullptr) const;

    uint64_t total() const { return total_; }  // tokens pushed since reset
    uint32_t size() const { return total_ < kWindow ? static_cast<uint32_t>(total_) : kWindow; }
    // Host bytes held by the fixed tables (constant after construction).
    uint64_t host_bytes() const;

private:
    int32_t at(uint64_t abs) const { return ring_[abs % kWindow]; }
    static uint32_t bucket(int32_t a, int32_t b, int32_t c);

    std::vector<int32_t> ring_;    // kWindow
    std::vector<uint64_t> slots_;  // kBuckets * kSlots: absolute end position + 1 (0 = empty)
    std::vector<uint8_t> next_;    // kBuckets: next slot to overwrite (round robin = recency order)
    uint64_t total_ = 0;
};

struct SpecDraft {
    std::vector<int32_t> tokens;
    // Empty, or one entry per token: an empty entry is a deterministic
    // (delta) draft, otherwise the n_vocab filtered probabilities q_i the
    // token was drawn from.
    std::vector<std::vector<float>> draft_probs;
};

struct SpecVerifyResult {
    uint32_t accepted = 0;
    // accepted + 1 tokens: tokens[0 .. accepted - 1] then the corrected
    // (on rejection) or bonus (all accepted) token.
    std::vector<int32_t> emitted;
};

// xorshift64* in [0, 1) (53 bits); a zero state is first replaced by a fixed
// non-zero constant.
double spec_rng_unit(uint64_t* state);
// One draw from a dense probability vector (need not be normalized; at least
// one positive entry). -1 when the vector has no positive mass.
int32_t spec_sample_dense(std::span<const float> probs, uint64_t* state);

// target_all_logits: (K + 1) * n_vocab floats (token-major); row i is the
// target distribution of draft token i, row K the bonus distribution.
bool spec_verify_step(const SpecDraft& draft, std::span<const float> target_all_logits, uint32_t n_vocab,
                      const SamplerParams& sp, uint64_t* rng_state, SpecVerifyResult* out, std::string* err);

// ---------------------------------------------------------------------------
// Shared speculative decode loop (CLI Generator and Server::generate).
// ---------------------------------------------------------------------------
struct SpecConfig {
    uint32_t ngram = 0;           // --spec-ngram K (0..16)
    uint32_t mtp = 0;             // --spec-mtp K (0..8)
    bool adaptive_ngram = true;   // AIMD + cooldown guard against low-overlap N-gram slowdowns
    bool cost_adaptive = true;
    constexpr SpecConfig() noexcept = default;
    explicit constexpr SpecConfig(uint32_t ng, uint32_t m = 0, bool adapt = true, bool cost = true) noexcept
        : ngram(ng), mtp(m), adaptive_ngram(adapt), cost_adaptive(cost) {}
    bool enabled() const { return ngram > 0 || mtp > 0; }
};

struct SpecStats {
    uint64_t drafted = 0, accepted = 0, verify_steps = 0, ngram_steps = 0, mtp_steps = 0;
    uint64_t verified_accepted = 0, committed_accepted = 0, bonus_tokens = 0, rejected = 0;
    double draft_ms = 0, verify_ms = 0, single_ms = 0;
    double accept_rate() const {
        return drafted ? 100.0 * static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0;
    }
};

// Compare work per committed token. Gather a real single-token baseline
// even on a perfectly repeating input. Cooldown expires after eight singles,
// allowing one new speculative probe, with a dead band for noisy timings.
struct SpecCostGuard {
    uint32_t singles = 0, bursts = 0, cooldown = 0, since_single = 0;
    double single = 0, burst = 0;
    bool slow = false;
    double baseline_ms = 0;

    bool need_single() const {
        return cooldown || (bursts >= 6 && (singles < 6 || since_single >= 32));
    }
    void record_single(double ms) {
        baseline_ms += ms;
        single = singles++ ? single + 0.25 * (ms - single) : ms;
        since_single = 0;
        if (cooldown) --cooldown;
    }
    bool record_burst(double ms, uint32_t keep) {
        const double cost = ms / (1 + keep);
        burst = bursts++ ? burst + 0.25 * (cost - burst) : cost;
        ++since_single;
        // Require at least 10 us of measured baseline before timing can
        // override acceptance feedback (sub-microsecond samples are noisy).
        if (singles < 6 || bursts < 6 || baseline_ms < 0.01 || single <= 0) return false;
        if (burst > 1.05 * single) slow = true;
        else if (burst <= single) slow = false;
        if (slow) cooldown = 8;
        return slow;
    }
};

// What the caller does with one generated token.
//  * Continue: the token is emitted and will be fed to the engine.
//  * Stop: generation ends; the token is NOT fed (a stop token, the
//    max_tokens-th token, a full context, a cancellation, a gone client).
//  * Error: generation fails (*err set by the callback).
enum class SpecAction { Continue, Stop, Error };
// on_token(id, step, n_past_before): `step` is the 0-based index of the
// generated token, n_past_before the number of tokens the engine holds before
// this token would be fed (what eng.n_past() reads at that point in the
// non-speculative loop).
using SpecTokenFn = std::function<SpecAction(int32_t id, uint32_t step, uint32_t n_past_before)>;

// Generates up to max_tokens tokens after a prefill whose next-token logits
// are in *logits. Every step samples (or takes the pending corrected token
// as) the anchor x0 and hands it to on_token; when it continues, an N-gram
// draft (up to cfg.ngram tokens, the drafter already holding x0) or, if that
// is empty, an MTP draft (up to cfg.mtp tokens, when the engine has MTP) is
// verified with eng.forward_verify([x0, drafts]) + spec_verify_step +
// eng.commit_verify(kept); without a draft x0 is fed with eng.forward. The
// engine always ends holding exactly the tokens on_token continued, in
// order, so the token stream and engine state match the non-speculative
// loop (bit for bit for greedy). ng must already hold the sequence fed so
// far; continued tokens are pushed into it.
template <class Engine>
bool spec_decode(Engine& eng, Sampler& sampler, NgramDrafter& ng, const SpecConfig& cfg, uint64_t* rng,
                 std::vector<float>* logits, uint32_t max_tokens, const SpecTokenFn& on_token, SpecStats* stats,
                 std::string* err) {
    const SamplerParams& sp = sampler.params();
    const bool greedy = sp.temperature <= 0.0f;
    const uint32_t V = eng.n_vocab();
    std::vector<float> all, dl;
    std::vector<int32_t> batch;
    int32_t anchor = -1;
    uint32_t i = 0;
    const uint32_t ng_floor = std::min(cfg.ngram, 2u);
    uint32_t ng_k = cfg.ngram;
    uint32_t ng_miss_streak = 0;
    uint32_t ng_cooldown = 0;
    SpecCostGuard guard;
    const bool measure = cfg.adaptive_ngram && cfg.cost_adaptive;
    using Clock = std::chrono::steady_clock;
    auto elapsed = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    while (i < max_tokens) {
        int32_t x0 = anchor;
        anchor = -1;
        if (x0 < 0) {
            x0 = sampler.sample(*logits, err);
            if (x0 < 0) return false;
        }
        const uint32_t np = eng.n_past();
        const SpecAction act = on_token(x0, i, np);
        ++i;
        if (act == SpecAction::Error) return false;
        if (act == SpecAction::Stop) return true;
        ng.push(x0);
        const uint32_t remaining = max_tokens - i;  // tokens still emittable after x0
        const uint32_t room = eng.max_ctx() > np + 1 ? eng.max_ctx() - np - 1 : 0;
        const uint32_t kmax = std::min(remaining > 0 ? remaining - 1 : 0u, room);
        const bool single_probe = measure && guard.need_single();
        const auto draft_start = Clock::now();
        SpecDraft dr;
        bool from_mtp = false;
        const bool in_cooldown = cfg.adaptive_ngram && cfg.ngram > 0 && ng_cooldown > 0;
        if (!single_probe && kmax > 0 && cfg.ngram > 0 && !in_cooldown) {
            const uint32_t lim = cfg.adaptive_ngram ? std::min(ng_k, kmax) : std::min(cfg.ngram, kmax);
            const uint32_t min_m = (cfg.adaptive_ngram && ng_miss_streak >= 2) ? 4u : NgramDrafter::kMinMatch;
            dr.tokens = ng.draft(lim, min_m);
        }
        if (!single_probe && dr.tokens.empty() && kmax > 0 && cfg.mtp > 0 && np > 0 && eng.has_mtp() && eng.mtp_draft_ready()) {
            const uint32_t k = std::min(cfg.mtp, kmax);
            int32_t in = x0;
            for (uint32_t j = 0; j < k; ++j) {
                if (!eng.mtp_draft_step(in, np - 1 + j, j == 0, &dl, err)) return false;
                int32_t d = -1;
                if (greedy) {
                    d = greedy_argmax(dl);
                } else {
                    std::vector<float> q;
                    if (!sampler_filtered_probs(dl, sp, &q, err)) return false;
                    d = spec_sample_dense(q, rng);
                    dr.draft_probs.push_back(std::move(q));
                }
                if (d < 0) {
                    if (err) *err = "spec: MTP draft produced no valid token";
                    return false;
                }
                dr.tokens.push_back(d);
                in = d;
            }
            from_mtp = true;
        }
        if (dr.tokens.empty()) {
            if (in_cooldown) --ng_cooldown;
            const int32_t one[1] = {x0};
            const auto start = Clock::now();
            if (!eng.forward(one, logits, err)) return false;
            const double single_ms = elapsed(start);
            stats->single_ms += single_ms;
            if (measure) guard.record_single(single_ms);
            continue;
        }
        batch.assign(1, x0);
        batch.insert(batch.end(), dr.tokens.begin(), dr.tokens.end());
        const double draft_ms = elapsed(draft_start);
        stats->draft_ms += draft_ms;
        const auto verify_start = Clock::now();
        if (!eng.forward_verify(batch, &all, err)) return false;
        SpecVerifyResult vr;
        if (!spec_verify_step(dr, all, V, sp, rng, &vr, err)) {
            eng.commit_verify(0, nullptr);  // leave the engine consistent (x0 fed)
            return false;
        }
        // Exclude user callbacks (e.g. blocking network I/O) from model cost.
        double verify_ms = elapsed(verify_start);
        stats->verified_accepted += vr.accepted;
        stats->rejected += dr.tokens.size() - vr.accepted;
        stats->drafted += dr.tokens.size();
        stats->accepted += vr.accepted;
        ++stats->verify_steps;
        ++(from_mtp ? stats->mtp_steps : stats->ngram_steps);
        if (cfg.adaptive_ngram) {
            if (from_mtp) {
                if (in_cooldown) {
                    const uint32_t emitted_toks = 1u + vr.accepted;
                    ng_cooldown = ng_cooldown > emitted_toks ? ng_cooldown - emitted_toks : 0u;
                }
            } else if (vr.accepted >= 2 || vr.accepted == dr.tokens.size()) {
                ng_miss_streak = 0;
                ng_k = std::min(cfg.ngram, ng_k + 2u);
            } else if (vr.accepted == 1) {
                ng_miss_streak = 0;
                ng_k = std::min(ng_k, std::max(ng_floor, cfg.ngram / 2u));
            } else {
                ++ng_miss_streak;
                ng_k = std::max(ng_floor, ng_k / 2u);
                if (ng_miss_streak >= 3) {
                    const uint32_t shift = std::min<uint32_t>(ng_miss_streak - 3u, 2u);
                    ng_cooldown = 4u << shift;
                }
            }
        }
        uint32_t keep = vr.accepted;
        SpecAction end = SpecAction::Continue;
        for (uint32_t j = 0; j < vr.accepted; ++j) {
            const int32_t y = vr.emitted[j];
            const SpecAction a = on_token(y, i, np + 1 + j);
            ++i;
            if (a == SpecAction::Continue) {
                ng.push(y);
                continue;
            }
            keep = j;  // y (and everything after it) is not fed
            end = a;
            break;
        }
        const auto commit_start = Clock::now();
        if (!eng.commit_verify(keep, err)) return false;
        verify_ms += elapsed(commit_start);
        stats->verify_ms += verify_ms;
        stats->committed_accepted += keep;
        if (measure && guard.record_burst(draft_ms + verify_ms, keep))
            ng_k = std::max(ng_floor, ng_k / 2u);
        if (end == SpecAction::Error) return false;
        if (end == SpecAction::Stop) return true;
        if (vr.accepted == dr.tokens.size()) ++stats->bonus_tokens;
        anchor = vr.emitted[vr.accepted];
    }
    return true;
}

}  // namespace q4m
