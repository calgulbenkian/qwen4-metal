// Direct-NVMe Engram (per_layer_token_embd) gatherer and Layer-2 PLE
// reference forward pass.
//
// Contract: specs/SLICE-1-GGUF-ENGRAM.md §3 and ARCHITECTURE.md §2.3.
//  * The Engram tensor is read only through open(O_RDONLY) +
//    fcntl(fd, F_NOCACHE, 1) + pread() of exactly the requested rows. It is
//    never mmap-ed and never read in full. If F_NOCACHE cannot be set the
//    table refuses to open (no silent fallback to cached I/O).
//  * The n-gram hash and PLE math follow ARCHITECTURE.md §2.3 exactly.
//
// Layout conventions (GGML ne order, ne[0] fastest):
//  * hidden / gated / normed: [n_embd, n_streams] -> index s * n_embd + d.
//  * Matrices: GGML ne = [in, out] -> row-major W[out * in + i].
//  * Depthwise conv weight w_conv[k, ch]: GGML ne = [kernel, channels]
//    -> index ch * kernel + k; tap k reads lag (kernel - 1 - k) * dilation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <sys/types.h>

#include "gguf.hpp"

namespace q4m {

inline constexpr const char* kEngramTensorName = "per_layer_token_embd.weight";
inline constexpr const char* kEngramScaleName = "per_layer_token_embd.scale";

// ---------------------------------------------------------------------------
// N-gram row hash (ARCHITECTURE.md §2.3 step 1)
// ---------------------------------------------------------------------------

// Builds the n-gram context for position `pos` of `seq`:
// ctx[0] = seq[pos]; for s = 1..ngram-1 walks back; a missing predecessor
// (index < 0 or token id < 0) or a predecessor equal to `eos` cuts the window
// and fills ctx[s..ngram-1] with `eos`. The token's own EOS does not cut.
void ple_build_context(std::span<const int32_t> seq, size_t pos, uint32_t ngram, int32_t eos, int32_t* ctx);

// Computes the ple_n_heads Engram row ids for every token of `tokens`.
// `prev_tokens` is the history immediately preceding `tokens` (may be empty at
// sequence start; only the last ngram_size-1 entries matter). Output layout:
// rows[t * ple_n_heads + h]. Fails closed if a current token is negative, if
// the hparams arrays are inconsistent, or if any row >= n_rows.
bool compute_ple_rows(std::span<const int32_t> tokens, std::span<const int32_t> prev_tokens, const Qwen4HParams& hp,
                      uint64_t n_rows, std::vector<uint32_t>* rows, std::string* err, size_t ple_layer_slot = 0);

// ---------------------------------------------------------------------------
// F_NOCACHE + pread Engram table
// ---------------------------------------------------------------------------

// Injectable syscall surface (tests substitute failures / short reads).
struct EngramIo {
    int (*open_ro)(const char* path);                              // open(path, O_RDONLY | O_CLOEXEC)
    int (*set_nocache)(int fd);                                    // fcntl(fd, F_NOCACHE, 1)
    ssize_t (*pread_fn)(int fd, void* buf, size_t n, off_t off);   // pread
    int (*close_fn)(int fd);                                       // close
};
EngramIo default_engram_io();

class EngramTable {
public:
    EngramTable() = default;
    ~EngramTable();
    EngramTable(const EngramTable&) = delete;
    EngramTable& operator=(const EngramTable&) = delete;

    // Locates per_layer_token_embd.weight (any shard), validates its type and
    // shape against `hp` (every PLE head range must fit in n_rows), opens its
    // shard O_RDONLY and sets F_NOCACHE (fails closed on error). Loads the
    // optional per_layer_token_embd.scale (1 element, or one per column).
    bool open(const GGUFModel& model, const Qwen4HParams& hp, std::string* err,
              const EngramIo& io = default_engram_io());
    void close();
    bool is_open() const { return fd_ >= 0; }

    // Reads rows[i] with one pread() (looped over partial reads, EINTR
    // retried, EOF is an error), dequantizes into dst[i * row_elems()...],
    // and applies the optional scale.
    bool gather_rows(std::span<const uint32_t> rows, float* dst, std::string* err);

    GGMLType type() const { return type_; }
    uint64_t n_rows() const { return n_rows_; }
    uint64_t row_elems() const { return row_elems_; }
    uint64_t row_bytes() const { return row_bytes_; }
    uint64_t abs_offset() const { return abs_offset_; }
    const std::string& path() const { return path_; }
    size_t scale_size() const { return scale_.size(); }  // 0 = no scale tensor

    // I/O accounting (proves only the requested rows were read).
    uint64_t rows_read() const { return rows_read_; }
    uint64_t bytes_read() const { return bytes_read_; }

private:
    EngramIo io_{};
    int fd_ = -1;
    std::string path_;
    GGMLType type_ = GGMLType::F32;
    uint64_t n_rows_ = 0, row_elems_ = 0, row_bytes_ = 0, abs_offset_ = 0, tensor_end_ = 0;
    std::vector<float> scale_;
    std::vector<uint8_t> row_buf_;
    uint64_t rows_read_ = 0, bytes_read_ = 0;
};

// Reads exactly n bytes at `off` via io.pread_fn, looping over partial reads.
bool pread_exact(const EngramIo& io, int fd, void* buf, size_t n, uint64_t off, std::string* err);

// ---------------------------------------------------------------------------
// Layer-2 PLE forward reference (ARCHITECTURE.md §2.3 step 3)
// ---------------------------------------------------------------------------
struct PleDims {
    uint32_t n_embd = 0;       // per-stream width (2048)
    uint32_t n_streams = 0;    // hc_count (4)
    uint32_t emb_dim = 0;      // ple_head_dim * ple_n_heads
    uint32_t conv_kernel = 0;  // ple_conv_kernel (4)
    uint32_t dilation = 0;     // ple_ngram_size (3)
    float eps = 1e-6f;

    uint32_t channels() const { return n_embd * n_streams; }
    uint32_t hist_len() const { return conv_kernel == 0 ? 0 : (conv_kernel - 1) * dilation; }
    static PleDims from_hparams(const Qwen4HParams& hp, uint64_t ple_head_dim);
};

struct PleWeights {
    const float* key = nullptr;         // [channels][emb_dim]
    const float* value = nullptr;       // [n_embd][emb_dim]
    const float* norm_key = nullptr;    // [norm_key_len]: channels, or n_embd shared by all streams
    const float* norm_query = nullptr;  // [norm_query_len]
    const float* norm_conv = nullptr;   // [norm_conv_len]
    size_t norm_key_len = 0, norm_query_len = 0, norm_conv_len = 0;
    const float* conv = nullptr;        // [channels][conv_kernel]
};

// Rolling per-channel history of the conv input (the last hist_len frames).
class PleConvState {
public:
    void init(const PleDims& dims);
    void reset();
    // Frame `lag` steps in the past (1..hist_len); zero before the sequence start.
    float at(uint32_t lag, uint32_t ch) const;
    void push(const float* frame);
    uint32_t hist_len() const { return hist_len_; }
    uint32_t channels() const { return channels_; }

private:
    std::vector<float> buf_;
    uint32_t hist_len_ = 0, channels_ = 0, head_ = 0;
};

// Processes n_tokens consecutive tokens (a chunk or a single decode step).
// hidden / hidden_out: [n_tokens][channels]; emb: [n_tokens][emb_dim].
// Chunked and token-by-token calls produce bit-identical outputs and state.
// Fails closed on invalid dims/weights, uninitialized/mismatched state, or a
// non-finite gate score.
bool ple_layer_forward(const PleDims& dims, const PleWeights& w, const float* hidden, const float* emb,
                       size_t n_tokens, PleConvState* state, float* hidden_out, std::string* err);

// Signed square-root gate: sigmoid(sgn(s) * sqrt(max(|s|, 1e-6))). sgn(0) = 0.
double ple_signed_sqrt_gate(double s);

}  // namespace q4m
