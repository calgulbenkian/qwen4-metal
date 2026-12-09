// GGUF v3 parser (single file + split shards) and qwen4exp hyperparameter loader.
//
// Contract: specs/SLICE-1-GGUF-ENGRAM.md §1 and ARCHITECTURE.md §2.1.
// The parser reads only the header/metadata/tensor-directory region of each
// shard through bounded pread() calls into a 256 KiB buffer; it never maps a
// file and never reads tensor data beyond that buffer's final prefetch (at
// most 256 KiB past the tensor directory). per_layer_token_embd.weight is
// served only by the F_NOCACHE row gatherer in engram.hpp. Every length,
// count and offset taken from the file
// is bounds-checked with overflow-safe uint64_t arithmetic; any violation
// fails closed with a descriptive error.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4m {

// ---------------------------------------------------------------------------
// GGML tensor types
// ---------------------------------------------------------------------------
enum class GGMLType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21,
    IQ2_S = 22, IQ4_XS = 23, I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28,
    IQ1_M = 29, BF16 = 30,
};

struct GGMLTypeTraits {
    const char* name;
    uint32_t block_size;  // elements per block
    uint32_t type_size;   // bytes per block
};

// Returns nullptr for any type id that is not in the supported set (fail closed).
const GGMLTypeTraits* ggml_type_traits(uint32_t type_id);
const char* ggml_type_name(GGMLType t);

// Bytes for n_elems of `type`. False if unsupported type, n_elems not a whole
// number of blocks, or overflow.
bool ggml_row_bytes(GGMLType type, uint64_t n_elems, uint64_t* out_bytes);

// Overflow-safe helpers (return false on overflow).
bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out);
bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out);

// ---------------------------------------------------------------------------
// GGUF metadata values
// ---------------------------------------------------------------------------
enum class GGUFValueType : uint32_t {
    UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5,
    FLOAT32 = 6, BOOL = 7, STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11,
    FLOAT64 = 12,
};

const char* gguf_value_type_name(GGUFValueType t);

struct GGUFValue {
    GGUFValueType type = GGUFValueType::UINT8;
    GGUFValueType arr_type = GGUFValueType::UINT8;  // valid when type == ARRAY

    // Scalars: unsigned types (and BOOL) in u64, signed types in i64,
    // floating types in f64, strings in str.
    uint64_t u64 = 0;
    int64_t i64 = 0;
    double f64 = 0.0;
    std::string str;

    // Arrays: exactly one of these is populated, selected by arr_type class.
    std::vector<uint64_t> arr_u;       // UINT8/16/32/64, BOOL
    std::vector<int64_t> arr_i;        // INT8/16/32/64
    std::vector<double> arr_f;         // FLOAT32/64
    std::vector<std::string> arr_str;  // STRING

    bool is_array() const { return type == GGUFValueType::ARRAY; }
    uint64_t array_size() const;
};

// Integer-class helpers.
bool gguf_type_is_unsigned(GGUFValueType t);  // UINT*, BOOL
bool gguf_type_is_signed(GGUFValueType t);    // INT*
bool gguf_type_is_float(GGUFValueType t);     // FLOAT32/64

// ---------------------------------------------------------------------------
// Parsed shards / model
// ---------------------------------------------------------------------------
struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    GGMLType type = GGMLType::F32;
    uint64_t rel_offset = 0;   // offset relative to the shard data section
    uint64_t abs_offset = 0;   // exact file offset = data_offset + rel_offset
    uint64_t n_elems = 0;
    uint64_t nbytes = 0;
    uint32_t shard_index = 0;  // 0-based index into GGUFModel::shards
};

struct GGUFKV {
    std::string key;
    GGUFValue value;
};

struct GGUFShard {
    std::string path;
    uint64_t file_size = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    uint32_t alignment = 32;
    uint64_t header_end = 0;   // first byte after the tensor directory
    uint64_t data_offset = 0;  // align_up(header_end, alignment)
    std::vector<GGUFKV> kv;    // in file order
    std::vector<GGUFTensorInfo> tensors;  // shard-local tensor directory

    const GGUFValue* find(const std::string& key) const;
};

// Hard sanity caps, far above any real Qwen4 GGUF, to bound allocations from
// hostile headers even before the file-size bound applies.
struct GGUFLimits {
    uint64_t max_string_len = 64ull << 20;   // 64 MiB per string
    uint64_t max_array_len = 1ull << 28;     // 268M elements
    uint64_t max_kv = 1ull << 20;
    uint64_t max_tensors = 1ull << 20;
};

class GGUFModel {
public:
    // Opens `path`. If the filename ends in "-00001-of-NNNNN.gguf" with
    // NNNNN >= 2, all shards 00001..NNNNN in the same directory are parsed and
    // merged. Returns false with `*err` set on any violation.
    bool open(const std::string& path, std::string* err, const GGUFLimits& limits = GGUFLimits());

    const std::vector<GGUFShard>& shards() const { return shards_; }
    // Model metadata = the first shard's KV pairs (llama.cpp convention).
    const std::vector<GGUFKV>& kv() const { return shards_.front().kv; }
    const std::vector<GGUFTensorInfo>& tensors() const { return tensors_; }

    const GGUFValue* find_kv(const std::string& key) const;
    const GGUFTensorInfo* find_tensor(const std::string& name) const;
    const std::string& shard_path(uint32_t shard_index) const { return shards_.at(shard_index).path; }

    // Typed metadata accessors. All return false (and set *err) on a missing
    // key (when `required`), on a type that cannot represent the request, or
    // on a value out of the requested range. When !required and the key is
    // missing they return true and set *present = false.
    bool get_u64(const std::string& key, uint64_t* out, bool required, bool* present, std::string* err) const;
    bool get_u32(const std::string& key, uint32_t* out, bool required, bool* present, std::string* err) const;
    bool get_i64(const std::string& key, int64_t* out, bool required, bool* present, std::string* err) const;
    bool get_f64(const std::string& key, double* out, bool required, bool* present, std::string* err) const;
    bool get_str(const std::string& key, std::string* out, bool required, bool* present, std::string* err) const;
    // Integer array (any integer element type, range-checked to uint32 / uint64).
    bool get_u32_array(const std::string& key, std::vector<uint32_t>* out, bool required, bool* present, std::string* err) const;
    // Signed INT64 elements are reinterpreted as their two's-complement uint64
    // bit pattern (hash multipliers may be serialized as int64).
    bool get_u64_array_bits(const std::string& key, std::vector<uint64_t>* out, bool required, bool* present, std::string* err) const;
    bool get_i64_array(const std::string& key, std::vector<int64_t>* out, bool required, bool* present, std::string* err) const;
    bool get_f64_array(const std::string& key, std::vector<double>* out, bool required, bool* present, std::string* err) const;
    bool get_str_array(const std::string& key, const std::vector<std::string>** out, bool required, bool* present, std::string* err) const;
    // Scalar broadcast to n_layer entries, or an array of exactly n_layer.
    bool get_u32_or_arr(const std::string& key, uint32_t n_layer, std::vector<uint32_t>* out, bool required, bool* present, std::string* err) const;

private:
    std::vector<GGUFShard> shards_;
    std::vector<GGUFTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
    std::unordered_map<std::string, size_t> kv_index_;
};

// Parses one GGUF file's header + KV + tensor directory. Exposed for tests.
bool gguf_parse_shard(const std::string& path, GGUFShard* out, std::string* err, const GGUFLimits& limits = GGUFLimits());

// Split-shard filename recognition: "<prefix>-%05u-of-%05u.gguf".
// Returns true and fills index/count (1-based) when the suffix matches.
bool gguf_split_name_parse(const std::string& path, std::string* prefix, uint32_t* index, uint32_t* count);
std::string gguf_split_name(const std::string& prefix, uint32_t index, uint32_t count);

// ---------------------------------------------------------------------------
// qwen4exp hyperparameters (ARCHITECTURE.md §2.1)
// ---------------------------------------------------------------------------
struct Qwen4HParams {
    std::string arch;          // "qwen4exp"
    uint32_t n_layer = 0;      // block_count
    uint32_t n_embd = 0;       // embedding_length
    uint32_t n_vocab = 0;      // tokenizer.ggml.tokens length or token_embd ne[1] (0 if unknown)
    std::vector<uint32_t> n_head;     // per layer (attention.head_count)
    std::vector<uint32_t> n_head_kv;  // per layer (attention.head_count_kv)
    uint32_t head_dim_k = 0;   // attention.key_length
    uint32_t head_dim_v = 0;   // attention.value_length
    float rms_eps = 0.0f;      // attention.layer_norm_rms_epsilon
    float rope_freq_base = 0.0f;
    uint32_t rope_dim = 0;     // rope.dimension_count
    std::vector<uint32_t> rope_sections;  // rope.dimension_sections (optional)

    uint32_t n_expert = 0, n_expert_used = 0;
    std::vector<uint32_t> n_ff_exp;  // per layer (expert_feed_forward_length)
    uint32_t n_ff_shexp = 0;         // expert_shared_feed_forward_length (optional, 0 if absent)

    uint32_t ssm_d_conv = 0, ssm_d_inner = 0, ssm_d_state = 0, ssm_dt_rank = 0, ssm_n_group = 0;

    uint32_t hc_count = 0, hc_lowrank = 0;

    // QSA indexer (optional keys; 0 when absent)
    uint32_t indexer_n_head = 0, indexer_head_dim = 0, indexer_top_k = 0;
    std::vector<uint32_t> compress_ratios;  // attention.compress_ratios (optional, raw)

    uint32_t full_attention_interval = 0;   // 0 when absent (then recurrent_layers is authoritative)
    std::vector<uint8_t> recurrent;         // per layer: 1 = Gated DeltaNet, 0 = QSA
    // MTP GGUFs (specs/SLICE-9-PLE-ROOFLINE.md §3.2): the last
    // nextn_predict_layers blocks (blk.<base_layers()>.. ) are trailing
    // full-attention multi-token-prediction layers, not part of the base
    // forward pass. 0 when qwen4exp.nextn_predict_layers is absent.
    uint32_t nextn_predict_layers = 0;
    uint32_t base_layers() const { return n_layer - nextn_predict_layers; }

    // PLE / Engram
    std::vector<uint32_t> ple_layers;       // ple.layers
    uint32_t ple_ngram_size = 0;
    uint32_t ple_heads_per_ngram = 0;
    uint32_t ple_n_heads = 0;               // (ngram_size - 1) * heads_per_ngram
    uint32_t ple_conv_kernel = 0;
    uint32_t ple_dilation = 0;              // = ngram_size
    uint32_t ple_hist = 0;                  // (conv_kernel - 1) * dilation
    int32_t ple_eos_token_id = -1;
    int32_t ple_image_token_id = -1;        // optional; -1 when absent (parsed, not used by S1 math)
    uint32_t n_embd_per_layer = 0;          // embedding_length_per_layer (optional, 0 if absent)
    // Either one entry set shared by all PLE layers, or one set per PLE layer
    // (stride ngram_size / ple_n_heads respectively).
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;

    bool is_recurrent(uint32_t il) const { return il < recurrent.size() && recurrent[il] != 0; }
    // Per-PLE-layer views (ple_layer_slot indexes ple_layers). nullptr if out of range.
    const uint64_t* ple_mult_for(size_t ple_layer_slot) const;
    const uint64_t* ple_offsets_for(size_t ple_layer_slot) const;
    const uint64_t* ple_vocab_for(size_t ple_layer_slot) const;
};

// Loads and validates qwen4exp hparams. Fails closed on a wrong architecture,
// a missing required key, a zero dimension, hc_count <= 1, inconsistent PLE
// array lengths, out-of-range layer ids, nextn_predict_layers >= block_count,
// or a PLE layer among the trailing MTP layers. full_attention_interval
// schedules only the base layers; trailing MTP layers are full attention.
bool load_qwen4_hparams(const GGUFModel& model, Qwen4HParams* hp, std::string* err);

}  // namespace q4m
