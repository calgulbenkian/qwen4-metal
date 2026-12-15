// Host guardrail profiles and CLI override resolution.
//
// Contract: specs/SLICE-4-PRIVATE-SURFACE.md §1.
//  * Three built-in Apple Silicon host profiles (macbook, m1-32gb, studio)
//    carry max_gpu_bytes, min_free_ram_bytes, max_ctx, max_ubatch and
//    idle_unload_sec.
//  * Resolution is order-independent by construction: built-in defaults ->
//    the named profile -> explicit CLI values. Studio refuses any override
//    below its 16 GiB free-RAM floor. The M1 GPU cap cannot exceed 19.5 GiB.
//  * Unknown profile names fail closed (no fallback, no prefix matching).
//
// Pure C++20 (no Metal / Objective-C).
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace q4m {

struct HostProfile {
    const char* name;
    const char* description;
    uint64_t max_gpu_bytes;
    uint64_t min_free_ram_bytes;
    uint32_t max_ctx;
    uint32_t max_ubatch;
    uint32_t idle_unload_sec;
};

// The resolved guardrail set. Defaults equal EngineOptions{} and the CLI's
// historical defaults (uncapped GPU, no RAM floor, 4096 ctx, 256 ubatch,
// never idle-unload).
struct Guardrails {
    uint64_t max_gpu_bytes = 0;
    uint64_t min_free_ram_bytes = 0;
    uint32_t max_ctx = 4096;
    uint32_t max_ubatch = 256;
    uint32_t idle_unload_sec = 0;
};

// Values the user passed explicitly on the command line.
struct GuardrailOverrides {
    std::optional<uint64_t> max_gpu_bytes;
    std::optional<uint64_t> min_free_ram_bytes;
    std::optional<uint32_t> max_ctx;
    std::optional<uint32_t> max_ubatch;
    std::optional<uint32_t> idle_unload_sec;
};

std::span<const HostProfile> host_profiles();

// Exact, case-sensitive match; nullptr for an unknown name.
const HostProfile* find_host_profile(std::string_view name);

// "macbook, m1-32gb, studio"
std::string host_profile_names();

// defaults -> profile (when profile_name is non-empty) -> overrides.
// Fails closed (returns false, sets *err) on an unknown profile or a lowered Studio RAM floor.
bool resolve_guardrails(std::string_view profile_name, const GuardrailOverrides& overrides, Guardrails* out,
                        std::string* err);

}  // namespace q4m
