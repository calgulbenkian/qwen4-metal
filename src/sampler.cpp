// Sampler + UTF-8 streaming (see sampler.hpp for the contract).
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "tokenizer.hpp"

namespace q4m {

namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

}  // namespace

bool SamplerParams::valid(std::string* err) const {
    if (!std::isfinite(temperature) || temperature < 0.0f) {
        set_err(err, "sampler: temperature must be finite and >= 0");
        return false;
    }
    if (!(top_p > 0.0f) || top_p > 1.0f) {
        set_err(err, "sampler: top_p must be in (0, 1]");
        return false;
    }
    if (!(min_p >= 0.0f) || min_p > 1.0f) {
        set_err(err, "sampler: min_p must be in [0, 1]");
        return false;
    }
    if (top_k < 0) {
        set_err(err, "sampler: top_k must be >= 0");
        return false;
    }
    return true;
}

uint64_t SamplerRng::next_u64() {
    uint64_t z = (s_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

double SamplerRng::next_unit() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }

int32_t greedy_argmax(std::span<const float> logits) {
    if (logits.empty()) return -1;
    size_t best = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) return -1;
        if (logits[i] > logits[best]) best = i;
    }
    return static_cast<int32_t>(best);
}

bool sampler_candidates(std::span<const float> logits, const SamplerParams& p_,
                        std::vector<std::pair<int32_t, double>>* out, std::string* err) {
    out->clear();
    if (!p_.valid(err)) return false;
    if (logits.empty() || logits.size() > static_cast<size_t>(INT32_MAX)) {
        set_err(err, "sampler: empty or oversized logits");
        return false;
    }
    if (p_.temperature <= 0.0f) {
        const int32_t id = greedy_argmax(logits);
        if (id < 0) {
            set_err(err, "sampler: non-finite logits");
            return false;
        }
        out->emplace_back(id, 1.0);
        return true;
    }
    const double inv_t = 1.0 / static_cast<double>(p_.temperature);
    const bool bounded = p_.top_k > 0 && static_cast<size_t>(p_.top_k) < logits.size();
    size_t keep = bounded ? static_cast<size_t>(p_.top_k) : logits.size();
    std::vector<int32_t> ids;
    ids.reserve(keep);
    auto better = [&](int32_t a, int32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    };
    // The heap root is the worst retained candidate. Validate even the
    // logits that can never win a slot.
    for (int32_t i = 0; i < static_cast<int32_t>(logits.size()); ++i) {
        if (!std::isfinite(logits[i])) {
            set_err(err, "sampler: non-finite logits");
            return false;
        }
        if (ids.size() < keep) {
            ids.push_back(i);
            if (bounded && ids.size() == keep) std::make_heap(ids.begin(), ids.end(), better);
        } else if (better(i, ids.front())) {
            std::pop_heap(ids.begin(), ids.end(), better);
            ids.back() = i;
            std::push_heap(ids.begin(), ids.end(), better);
        }
    }
    std::sort(ids.begin(), ids.end(), better);
    const double mx = static_cast<double>(logits[ids.front()]) * inv_t;
    // The full partition function cancels in top-k renormalization.
    double z = 1.0;
    if (!bounded) {
        z = 0.0;
        for (float l : logits) z += std::exp(static_cast<double>(l) * inv_t - mx);
    }
    std::vector<double> p(keep);
    for (size_t i = 0; i < keep; ++i) p[i] = std::exp(static_cast<double>(logits[ids[i]]) * inv_t - mx) / z;
    // top_k renormalization precedes top_p (HF warper order).
    double mass = 0.0;
    for (size_t i = 0; i < keep; ++i) mass += p[i];
    for (double& v : p) v /= mass;
    if (p_.top_p < 1.0f) {
        double cum = 0.0;
        size_t n = 0;
        while (n < keep) {
            cum += p[n++];
            if (cum >= static_cast<double>(p_.top_p)) break;
        }
        keep = std::max<size_t>(n, 1);
    }
    if (p_.min_p > 0.0f) {
        const double floor = static_cast<double>(p_.min_p) * p[0];
        size_t n = 1;
        while (n < keep && p[n] >= floor) ++n;
        keep = n;
    }
    mass = 0.0;
    for (size_t i = 0; i < keep; ++i) mass += p[i];
    out->reserve(keep);
    for (size_t i = 0; i < keep; ++i) out->emplace_back(ids[i], p[i] / mass);
    return true;
}

bool Sampler::candidates(std::span<const float> logits, std::vector<std::pair<int32_t, double>>* out,
                         std::string* err) const {
    return sampler_candidates(logits, p_, out, err);
}

bool sampler_filtered_probs(std::span<const float> logits, const SamplerParams& sp, std::vector<float>* probs,
                            std::string* err) {
    if (!probs) {
        set_err(err, "sampler: sampler_filtered_probs needs an output vector");
        return false;
    }
    probs->clear();
    std::vector<std::pair<int32_t, double>> c;
    if (!sampler_candidates(logits, sp, &c, err)) return false;
    probs->assign(logits.size(), 0.0f);
    for (const auto& [id, pr] : c) (*probs)[static_cast<size_t>(id)] = static_cast<float>(pr);
    return true;
}

int32_t Sampler::sample(std::span<const float> logits, std::string* err) {
    std::vector<std::pair<int32_t, double>> c;
    if (!candidates(logits, &c, err)) return -1;
    if (c.size() == 1 || p_.temperature <= 0.0f) return c.front().first;
    const double u = rng_.next_unit();
    double cum = 0.0;
    for (const auto& [id, pr] : c) {
        cum += pr;
        if (u < cum) return id;
    }
    return c.back().first;  // rounding: u landed in the last ulp of mass
}

std::string Utf8Stream::push(std::string_view bytes) {
    buf_.append(bytes.data(), bytes.size());
    const size_t n = utf8_complete_prefix_len(buf_);
    std::string out = buf_.substr(0, n);
    buf_.erase(0, n);
    return out;
}

std::string Utf8Stream::finish() {
    std::string out;
    out.swap(buf_);
    return out;
}

}  // namespace q4m
