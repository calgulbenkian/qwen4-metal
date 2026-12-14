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
//  * T <= 17 with no PLE at layer 0 (§3.4.5): layer 0 is committed to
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
//  * Speculative decoding (specs/SLICE-10-SPECULATIVE.md §3.2), off by
//    default (spec_max_draft == 0 and enable_mtp == false allocate nothing
//    and run the exact Slice 9 path):
//    - forward_verify(tokens) runs T = 2 .. spec_max_draft + 1 tokens in one
//      command buffer (all T logits), capturing every GDN ssm / conv, PLE
//      conv state after each step t < T - 1 (kernel_*_snap) and every QSA
//      indexer idx_chunk into the VerifyStepCache, then holds the engine in
//      a verify-pending state: forward(), forward_verify(), save_snapshot(),
//      restore_snapshot() and the MTP calls fail closed until
//      commit_verify() or reset_state().
//    - commit_verify(a) keeps tokens[0 .. a] (a in [0, T - 1]): a == T - 1
//      keeps the live state; otherwise every recurrent state is restored
//      from snapshot step a by memcpy, every QSA layer's K / V rows and
//      pooled blocks past the new n_past are zeroed and its indexer tail
//      ring rebuilt from idx_chunk -- O(1), no replay forward pass, the same
//      for F32 / F16 / NVFP4 KV caches.
//    - enable_mtp loads the trailing MTP block blk.<base_layers()> (QSA +
//      MoE with nextn.{enorm, hnorm, eh_proj, hc_head_*}; merged or separate
//      attn_qkv / hc_*_down_inject / ffn_gate_up_exps layouts) plus its own
//      QSA cache; it fails closed on a GGUF without one. The MTP cache row j
//      holds the pair (base hidden h_j, token t_{j+1}); forward() /
//      commit_verify() capture the post-last-base-layer 4-stream hidden
//      states and sync those rows eagerly (an MTP failure disables MTP
//      until reset_state() without touching the base state).
//      mtp_draft_step() runs [enorm(e) | hnorm(h)] -> eh_proj -> blk.<base>
//      -> nextn.hc_head -> output.weight at mtp_pos; its rows are tentative
//      and rolled back (K / V, pooled blocks, tail ring from the MTP
//      idx_chunk) by the next sync. Snapshots retain the committed MTP cache
//      and pending base hidden states, excluding tentative draft rows.
//
// Pure C++ header (no Objective-C).
#pragma once

#include <cstdint>
#include <functional>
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
    // Overlap next-chunk Engram I/O with prefill, or small gathers with the
    // GPU's layer-0 work (§3.4.5). Bit-identical either way; false runs the
    // synchronous gather (ablation / tests).
    bool overlap_engram_prefetch = true;
    // Speculative decoding (specs/SLICE-10-SPECULATIVE.md §3.2). Maximum
    // draft tokens per forward_verify (0..16; 0 = off: no VerifyStepCache
    // bytes). Sizes spec_max_draft per-step snapshot slots per recurrent
    // layer plus a (spec_max_draft + 1) * n_vocab verify logits buffer.
    uint32_t spec_max_draft = 0;
    // Load the trailing MTP block (blk.<base_layers()>) for mtp_draft_step
    // (false = off: no MTP weight / KV bytes). Fails closed when the GGUF has
    // no nextn layer or any MTP tensor is missing.
    bool enable_mtp = false;
    // Diagnostic ablation for comparing cache-only sync with the full block.
    bool mtp_sync_full_block = false;
};

// Host-RAM copy of an engine's complete sequence state (see the contract
// above). Plain data: copyable, movable, and owned entirely by the caller.
struct EngineSnapshot {
    uint64_t fingerprint = 0;      // model / layout identity (0 = empty snapshot)
    uint32_t n_past = 0;
    std::vector<int32_t> history;  // last (ngram_size - 1) tokens
    std::vector<float> data;       // every FP32 state segment, in layer order
    std::vector<uint8_t> kv_bytes; // compact (F16 / NVFP4) QSA k / v / idx_pool segments, in layer order

    bool has_mtp = false;
    uint32_t mtp_n = 0;
    std::vector<int32_t> mtp_pend_tok;
    std::vector<float> mtp_pend_h;
    std::vector<float> mtp_data;
    std::vector<uint8_t> mtp_kv_bytes;

    bool empty() const { return fingerprint == 0; }
    // Host bytes held, including pending MTP inputs.
    uint64_t host_bytes() const {
        return (data.capacity() + mtp_data.capacity() + mtp_pend_h.capacity()) * sizeof(float) +
               kv_bytes.capacity() + mtp_kv_bytes.capacity() +
               (history.capacity() + mtp_pend_tok.capacity()) * sizeof(int32_t);
    }
    // Frees all host memory (host_bytes() == 0 afterwards).
    void clear() { *this = EngineSnapshot{}; }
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
    uint64_t weight_bytes = 0;  // uploaded weight bytes (base model; MTP weights excluded)
    // Slice 10: the MTP block was loaded (EngineOptions::enable_mtp) and its
    // uploaded weight bytes (0 when not loaded).
    bool mtp = false;
    uint64_t mtp_weight_bytes = 0;
};

struct WorkingSetEstimate {
    uint64_t weights_bytes = 0, kv_state_bytes = 0, mtp_bytes = 0;
    uint64_t spec_cache_bytes = 0, scratch_arena_bytes = 0, peak_prefill_extra = 0;
    uint64_t resident_gpu_bytes = 0, peak_gpu_bytes = 0;
};

bool estimate_working_set(const GGUFModel& model, const EngineOptions& opt, WorkingSetEstimate* out, std::string* err);

using ScoreBatchFn = std::function<bool(const float* logits, uint32_t count, std::string* err)>;

enum class ForwardMode { AdvanceState, LastLogits, AllLogits };

class Qwen4Engine {
public:
    using ScoreBatchFn = q4m::ScoreBatchFn;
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
    // Conservative host bytes at a hypothetical token count, even before prefill. Zero when unloaded.
    uint64_t estimate_snapshot_bytes(uint32_t n_tokens) const;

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
                 bool all_logits = false, const std::function<bool()>& cancel_check = {});
    // Rows are valid only during the callback. A refused batch invalidates the sequence.
    bool forward_scored(std::span<const int32_t> tokens, const ScoreBatchFn& on_batch, std::string* err,
                        const std::function<bool()>& cancel_check = {});
    const WorkingSetEstimate& working_set() const;
    // Advance all sequence and MTP state without projecting logits. Cancellation
    // returns false with "prefill cancelled". Reset before reusing a partial sequence.
    bool forward_state(std::span<const int32_t> tokens, std::string* err,
                       const std::function<bool()>& cancel_check = {});
    uint64_t head_projections() const;  // completed base output projections (diagnostic)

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
    // Gathers overlapped with layer 0 or the preceding batch since load.
    uint64_t engram_prefetch_overlaps() const;

    // ---- Slice 10 speculative decoding (see the contract above) -----------
    // Runs tokens (2 <= T <= spec_max_draft + 1, n_past + T <= max_ctx) in
    // one batched pass; *all_logits receives T * n_vocab floats.
    bool forward_verify(std::span<const int32_t> tokens, std::vector<float>* all_logits, std::string* err);
    // Keeps tokens[0 .. accept_draft] of the pending verify (accept_draft in
    // [0, T - 1]); out of range fails closed and leaves the verify pending.
    bool commit_verify(uint32_t accept_draft, std::string* err);
    bool verify_pending() const;
    // VerifyStepCache, verify logits and optional MTP hidden capture buffer.
    uint64_t spec_cache_bytes() const;

    // True iff the MTP block and its KV cache are loaded.
    bool has_mtp() const;
    // MTP weights, KV and indexer buffers. Hidden capture is in spec_cache_bytes().
    uint64_t mtp_bytes() const;
    // True when mtp_draft_step(.., use_base_hidden = true) can run now (MTP
    // healthy, no verify pending, a base hidden state for n_past - 1).
    bool mtp_draft_ready() const;
    // Committed MTP cache rows (pairs synced from base hidden states).
    uint32_t mtp_n_past() const;
    // One MTP draft step: use_base_hidden == true reads the saved base hidden
    // state of the last committed token (mtp_pos must be n_past - 1);
    // false chains from the previous step's post-block state (mtp_pos must
    // be the previous mtp_pos + 1). next_tok is the token following that
    // hidden state; *draft_logits receives n_vocab floats.
    bool mtp_draft_step(int32_t next_tok, uint32_t mtp_pos, bool use_base_hidden, std::vector<float>* draft_logits,
                        std::string* err);
    // Rolls back tentative draft rows and syncs the MTP cache with the
    // committed base sequence (committed_n_past must equal n_past()).
    bool mtp_sync_prefix(uint32_t committed_n_past, std::string* err);
    // Diagnostics / tests: the saved base hidden state [hc * n_embd] of the
    // last committed token (false when none is held).
    bool mtp_base_hidden(std::vector<float>* out) const;

private:
    friend bool estimate_working_set(const GGUFModel&, const EngineOptions&, WorkingSetEstimate*, std::string*);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4m
