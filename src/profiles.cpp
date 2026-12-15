#include "profiles.hpp"

#include <array>

namespace q4m {

namespace {

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

constexpr std::array<HostProfile, 3> kProfiles = {{
    {"macbook", "48 GB M4 Pro MacBook", 38 * kGiB, 2 * kGiB, 32768, 512, 0},
    // 19.5 GiB exactly = 20937965568 bytes.
    {"m1-32gb", "2021 16\" M1 Max 32 GB + 4 TB NVMe", 39 * kGiB / 2, 2 * kGiB, 4096, 128, 300},
    // min_free_ram_bytes is a POST-load floor: upload_tensor checks
    // available >= floor + request on every tensor, so loading the 20.4 GiB
    // Q4_K_M needs ~floor + 20.4 GiB available up front. 16 GiB on the Studio
    // (~37 GiB available before load) still refuses while Ollama holds a large
    // model and loads cleanly with ~23 GiB headroom when Ollama is idle.
    {"studio", "Mac Studio M3 Ultra 96 GB (coexists with Ollama)", 38 * kGiB, 16 * kGiB, 32768, 512, 120},
}};

static_assert(39 * kGiB / 2 == 20937965568ull, "m1-32gb GPU cap must be 19.5 GiB");

}  // namespace

std::span<const HostProfile> host_profiles() { return std::span<const HostProfile>(kProfiles.data(), kProfiles.size()); }

const HostProfile* find_host_profile(std::string_view name) {
    for (const HostProfile& p : kProfiles) {
        if (name == p.name) return &p;
    }
    return nullptr;
}

std::string host_profile_names() {
    std::string s;
    for (const HostProfile& p : kProfiles) {
        if (!s.empty()) s += ", ";
        s += p.name;
    }
    return s;
}

bool resolve_guardrails(std::string_view profile_name, const GuardrailOverrides& ov, Guardrails* out,
                        std::string* err) {
    Guardrails g;
    if (!profile_name.empty()) {
        const HostProfile* p = find_host_profile(profile_name);
        if (!p) {
            if (err) *err = "unknown profile '" + std::string(profile_name) + "' (expected one of: " + host_profile_names() + ")";
            return false;
        }
        if (profile_name == "studio" && ov.min_free_ram_bytes && *ov.min_free_ram_bytes < p->min_free_ram_bytes) {
            if (err) *err = "studio requires min_free_ram_bytes >= 16 GiB to protect resident Ollama";
            return false;
        }
        if (profile_name == "m1-32gb" && ov.max_gpu_bytes &&
            (*ov.max_gpu_bytes == 0 || *ov.max_gpu_bytes > p->max_gpu_bytes)) {
            if (err) *err = "m1-32gb requires a GPU cap at or below 19.5 GiB";
            return false;
        }
        g.max_gpu_bytes = p->max_gpu_bytes;
        g.min_free_ram_bytes = p->min_free_ram_bytes;
        g.max_ctx = p->max_ctx;
        g.max_ubatch = p->max_ubatch;
        g.idle_unload_sec = p->idle_unload_sec;
    }
    if (ov.max_gpu_bytes) g.max_gpu_bytes = *ov.max_gpu_bytes;
    if (ov.min_free_ram_bytes) g.min_free_ram_bytes = *ov.min_free_ram_bytes;
    if (ov.max_ctx) g.max_ctx = *ov.max_ctx;
    if (ov.max_ubatch) g.max_ubatch = *ov.max_ubatch;
    if (ov.idle_unload_sec) g.idle_unload_sec = *ov.idle_unload_sec;
    *out = g;
    return true;
}

}  // namespace q4m
