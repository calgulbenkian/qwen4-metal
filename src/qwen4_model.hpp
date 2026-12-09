// Full qwen4exp (Qwen4-35B-A3B) forward pass on Metal.
//
// Contract: specs/SLICE-3-FORWARD-PARITY.md §3 and ARCHITECTURE.md §§2.2-2.6.
//  * load() parses the GGUF (single or split), validates qwen4exp hparams,
//    uploads every canonical tensor through MetalContext::upload_tensor
//    (pread, never mmap), accepting both the merged and the separate tensor
//    layouts (hc_*_down_inject | hc_*_down + hc_*_inject, attn_qkv_gate |
//    attn_qkv + attn_gate, ssm_beta_alpha | ssm_beta + ssm_alpha,
//    attn_qkv | attn_q + attn_k + attn_v for QSA, ffn_gate_up_exps |
//    ffn_gate_exps + ffn_up_exps), blk.N.ssm_a with or without ".weight",
//    PLE at every layer listed in hp.ple_layers, the output_hc_{norm,down,up}
//    final head mixer, and output.weight (tied to token_embd when absent).
//    Every tensor shape is checked against the hparams (fails closed).
//  * per_layer_token_embd.weight is never uploaded: PLE rows are gathered
//    per token from NVMe through EngramTable (F_NOCACHE + pread).
//  * forward() appends tokens to the sequence (prefill when T > 1, decode
//    when T == 1), splitting into micro-batches of max_ubatch tokens; every
//    micro-batch is one Metal command buffer. Chunked prefill produces the
//    same logits as token-by-token decode.
//  * --ple-gguf (specs/SLICE-9-PLE-ROOFLINE.md §3.1): with
//    EngineOptions::ple_gguf_path set, the Engram table comes from that
//    standalone GGUF (fail closed when it is missing / malformed, lacks
//    per_layer_token_embd.weight, its row width differs from the main
//    model's embedded table, or its rows do not cover every PLE head range);
//    the snapshot fingerprint covers its shards and the table type.
//  * MTP GGUFs (§3.2): only the hp.base_layers() base layers are loaded and
//    run; trailing qwen4exp.nextn_predict_layers blocks are ignored.
//  * T == 1 decode with no PLE at layer 0 (§3.4.5): layer 0 is committed to
//    the GPU in its own command buffer while a worker thread preads the
//    Engram rows; bit-identical to the synchronous path. An Engram failure
//    after that commit leaves the state invalid (reset_state() required).
//  * reset_state() clears every recurrent / conv / KV / PLE state.
//  * save_snapshot() / restore_snapshot() copy the complete sequence state
//    to / from host RAM (specs/SLICE-7-USABILITY-TOOLS-PREFILL.md §3.2):
//    every GDN ssm + conv state, every PLE rolling conv state, the QSA
//    k / v rows [0, n_past), the live indexer tail slots [0, n_past % ratio)
//    and idx_pool blocks [0, n_past / ratio) (never the unused tail up to
//    max_ctx), n_past and the n-gram history. FP32 segments live in `data`;
//    the compact F16 / NVFP4 k / v / idx_pool bytes
//    (specs/SLICE-8-KV-NVFP4-RING.md §3.4) live in `kv_bytes`.
//    No GPU memory is used; forward(A) -> save -> reset -> restore ->
//    forward(B) is bit-identical to forward(A) -> forward(B).
//  * unload() releases every GPU buffer (context().allocated_bytes() == 0)
//    and closes the Engram file (freeing the opt-in Engram row cache);
//    load() may be called again afterwards.
//
// Pure C++ header (no Objective-C).
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "metal_ctx.hpp"
#include "metal_ops.hpp"

namespace q4m {

using mtl::KvCacheType;
using mtl::kv_cache_type_name;
using mtl::parse_kv_cache_type;

struct EngineOptions {
    uint32_t max_ctx = 4096;     // KV / indexer cache capacity (tokens)
    uint32_t max_ubatch = 256;   // tokens per Metal command buffer
    uint64_t max_gpu_bytes = 0;  // MetalContext cap (0 = uncapped); fixed at the first load
    uint64_t min_free_ram_bytes = 0;  // host RAM floor (0 = off); fixed at the first load
    // Opt-in host-RAM cache of raw Engram rows (--engram-cache-mb). 0 (the
    // default) keeps the strict zero-RAM Engram: every row is an F_NOCACHE
    // pread and no cache memory exists.
    uint64_t engram_cache_bytes = 0;
    // QSA KV cache storage (--kv-cache f32 | f16 | nvfp4). F32 keeps the
    // Slice 3 numerics bit for bit.
    KvCacheType kv_cache = KvCacheType::F32;
    // Split-precision Engram (--ple-gguf, specs/SLICE-9-PLE-ROOFLINE.md
    // §3.1): a standalone GGUF (single or split) whose
    // per_layer_token_embd.weight (and optional per_layer_token_embd.scale)
    // replaces the main model's table. Streamed with F_NOCACHE + pread like
    // the embedded table. Empty = use the main model's embedded table.
    std::string ple_gguf_path;
    // Overlap the single-token (T == 1) decode's Engram NVMe gather with the
    // GPU's layer-0 work (§3.4.5). Bit-identical either way; false runs the
    // synchronous gather (ablation / tests).
    bool overlap_engram_prefetch = true;
};

// Host-RAM copy of an engine's complete sequence state (see the contract
// above). Plain data: copyable, movable, and owned entirely by the caller.
struct EngineSnapshot {
    uint64_t fingerprint = 0;      // model / layout identity (0 = empty snapshot)
    uint32_t n_past = 0;
    std::vector<int32_t> history;  // last (ngram_size - 1) tokens
    std::vector<float> data;       // every FP32 state segment, in layer order
    std::vector<uint8_t> kv_bytes; // compact (F16 / NVFP4) QSA k / v / idx_pool segments, in layer order

    bool empty() const { return fingerprint == 0; }
    // Host bytes held (data + kv_bytes + history).
    uint64_t host_bytes() const {
        return data.capacity() * sizeof(float) + kv_bytes.capacity() + history.capacity() * sizeof(int32_t);
    }
    // Frees all host memory (host_bytes() == 0 afterwards).
    void clear() {
        fingerprint = 0;
        n_past = 0;
        std::vector<int32_t>().swap(history);
        std::vector<float>().swap(data);
        std::vector<uint8_t>().swap(kv_bytes);
    }
};

// Which tensor layouts load() found (for diagnostics and tests).
struct EngineLayout {
    // n_layer = executed base layers (hp.base_layers()); n_nextn = trailing
    // MTP layers present in the GGUF but not run by the base forward pass.
    uint32_t n_layer = 0, n_recurrent = 0, n_attention = 0, n_indexer = 0, n_moe = 0, n_dense_ffn = 0;
    uint32_t n_nextn = 0;
    uint32_t merged_hc = 0, merged_qkv_gate = 0, merged_beta_alpha = 0, merged_attn_qkv = 0, merged_gate_up = 0;
    uint32_t ssm_a_plain = 0;  // layers whose ssm_a tensor has no ".weight" suffix
    std::vector<uint32_t> ple_layers;
    bool tied_output = false;
    uint64_t weight_bytes = 0;  // uploaded weight bytes
};

class Qwen4Engine {
public:
    Qwen4Engine();
    ~Qwen4Engine();
    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    bool load(const std::string& gguf_path, const EngineOptions& opt, std::string* err);
    void unload();
    bool loaded() const;

    // Zeroes all sequence state (n_past = 0).
    bool reset_state(std::string* err);

    // Exact host bytes save_snapshot() would allocate at the current n_past
    // (0 when unloaded, inside a batch, or after an error). Allocates nothing.
    uint64_t snapshot_bytes() const;

    // Copies the current sequence state into *out (replacing its contents).
    // Fails closed when the engine is unloaded, a batch is open, or the state
    // is invalid after a partial / GPU failure.
    bool save_snapshot(EngineSnapshot* out, std::string* err) const;
    // Restores a snapshot taken from an engine with the same model and
    // layout. Fails closed (engine state untouched) when the engine is
    // unloaded, the fingerprint differs, snap.n_past > max_ctx(), or the
    // snapshot is malformed.
    bool restore_snapshot(const EngineSnapshot& snap, std::string* err);
    // Model / layout fingerprint a snapshot of this engine carries (0 when
    // unloaded).
    uint64_t state_fingerprint() const;

    // Runs `tokens` (T >= 1) at positions n_past .. n_past + T - 1.
    // logits receives n_vocab floats for the last token, or T * n_vocab
    // (token-major) with all_logits. On failure the engine refuses further
    // forward() calls until reset_state() when GPU state may be partial.
    bool forward(std::span<const int32_t> tokens, std::vector<float>* logits, std::string* err,
                 bool all_logits = false);

    uint32_t n_past() const;
    uint32_t n_vocab() const;
    uint32_t max_ctx() const;
    const Qwen4HParams& hparams() const;
    const GGUFModel& model() const;
    const EngineLayout& layout() const;

    MetalContext& context();
    uint64_t allocated_bytes() const;

    // Engram NVMe accounting (rows / bytes pread since load).
    uint64_t engram_rows_read() const;
    uint64_t engram_bytes_read() const;
    // Opt-in Engram row cache counters (0 when off or unloaded).
    uint64_t engram_cache_hits() const;
    uint64_t engram_cache_misses() const;
    uint64_t engram_cache_bytes() const;
    // Engram table format (GGMLType::F32 when unloaded) and whether it came
    // from EngineOptions::ple_gguf_path (false when unloaded).
    GGMLType engram_type() const;
    bool external_ple() const;
    // T == 1 decode steps that overlapped the Engram gather with layer 0
    // since load (diagnostics / tests).
    uint64_t engram_prefetch_overlaps() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4m
