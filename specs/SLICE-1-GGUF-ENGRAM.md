# SLICE-1-GGUF-ENGRAM — GGUF v3 loader, dequant reference, NVMe Engram streamer & BPE tokenizer

- **Repository**: `calgulbenkian/qwen4-metal`
- **Branch**: `feature/s1-gguf-engram`
- **Base**: `4eac86c2db1669df67440e80bae5e3bb9ca6335e`
- **Orchestrator**: `gemini-4-neon` (`google`, Fable role)
- **Builder**: `claude-opus-5-5` (`claude`, `claude-longtail`, effort `high`; `gpt-6.1-sol` skipped due to ChatGPT Pro quota cap until 2026-12-10)
- **Reviewer**: `grok-4.7` (`grok`, effort `xhigh`), adversarial cross-family review

## Objective

Implement the complete, zero-dependency C++20 data & host-side foundation for `Qwen4-35B-A3B` (`qwen4exp`) per `ARCHITECTURE.md`:
1. Single-file and split-shard GGUF v3 parser + `qwen4exp` hyperparameter & tensor directory loader (`src/gguf.hpp`, `src/gguf.cpp`).
2. Exact GGML CPU row dequantizers (`src/dequant.hpp`, `src/dequant.cpp`) serving both runtime Engram row dequantization and future Metal kernel golden parity tests.
3. Direct NVMe `fcntl(fd, F_NOCACHE, 1)` + `pread()` Engram/PLE gatherer and Layer-2 PLE forward reference (`src/engram.hpp`, `src/engram.cpp`).
4. Byte-level BPE tokenizer and Qwen4 chat template formatter loaded from GGUF metadata (`src/tokenizer.hpp`, `src/tokenizer.cpp`).
5. CLI `--inspect <gguf_path>` mode in `src/main.mm` that parses a real or synthetic GGUF, reports `qwen4exp` metadata & tensor inventory, and verifies `F_NOCACHE` Engram access without loading `per_layer_token_embd.weight` into RAM.
6. Self-contained synthetic unit test suite (`tests/test_slice1.cpp`) wired into `Makefile` (`make test`).

## Owned files

- `src/gguf.hpp`, `src/gguf.cpp`
- `src/dequant.hpp`, `src/dequant.cpp`
- `src/engram.hpp`, `src/engram.cpp`
- `src/tokenizer.hpp`, `src/tokenizer.cpp`
- `src/main.mm` (extend with `--inspect <path>`)
- `Makefile` (compile and run `tests/test_slice1.cpp` in `make test` alongside `tests/test_smoke.mm`)
- `tests/test_slice1.cpp`

## NEVER

- Never modify `ARCHITECTURE.md`, `AGENTS.md`, `README.md`, `LICENSE`, `.github/workflows/ci.yml`, or `tests/test_smoke.mm`.
- Never add third-party libraries, `llama.cpp`, GGML headers, MLX, or Python runtime dependencies.
- Never `mmap` `per_layer_token_embd.weight` or read the full Engram tensor into RAM.
- Never silently ignore truncated/corrupt GGUF headers, integer overflows, out-of-range offsets, or `F_NOCACHE` errors.

## Exact contracts & formulas

### 1. GGUF v3 (`src/gguf.hpp`, `src/gguf.cpp`)
- Validate magic `0x46554747` (`"GGUF"`), `version == 3`. Fail closed on any other version or truncated read.
- Bounds-check every string length, array length, `n_dims` (`1..4`), tensor byte size, and `data_offset + tensor.offset + tensor.nbytes <= file_size` using overflow-safe `uint64_t` math.
- Default `general.alignment` is `32` (must be power of two and non-zero if provided); `data_offset = align_up(header_end, alignment)`.
- **Split-shard discovery:** if path ends with `-00001-of-NNNNN.gguf` (5-digit shard index/count, `count >= 2`), open all shards `00001..NNNNN` in the same directory, parse each shard's header, merge tensor maps (refusing duplicate tensor names across shards), and record `shard_index` + exact `abs_offset = data_offset + rel_offset` for each tensor.
- Support all GGMLType enums needed by `Qwen4-35B-A3B` quants (`F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q8_1=9, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, Q8_K=15, IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ1_S=19, IQ4_NL=20, IQ3_S=21, IQ2_S=22, IQ4_XS=23, I8=24, I16=25, I32=26, I64=27, F64=28, IQ1_M=29, BF16=30`) with exact `(block_size, type_size)` per GGML specification:
  - `F32`: (1, 4), `F16`: (1, 2), `BF16`: (1, 2)
  - `Q4_0`: (32, 18), `Q4_1`: (32, 20), `Q5_0`: (32, 22), `Q5_1`: (32, 24), `Q8_0`: (32, 34), `Q8_1`: (32, 36)
  - `Q2_K`: (256, 84), `Q3_K`: (256, 110), `Q4_K`: (256, 144), `Q5_K`: (256, 176), `Q6_K`: (256, 210), `Q8_K`: (256, 292)
  - `IQ4_NL`: (32, 18), `IQ4_XS`: (256, 136), `IQ3_XXS`: (256, 98), `IQ3_S`: (256, 110), `IQ2_XXS`: (256, 66), `IQ2_XS`: (256, 74), `IQ2_S`: (256, 82), `IQ1_S`: (256, 50), `IQ1_M`: (256, 56)
- Parse `Qwen4HParams` from `general.architecture` (`"qwen4exp"`), supporting scalar or per-layer arrays where `qwen4exp.cpp` does (`qwen4exp.*` keys: `block_count`, `embedding_length`, `attention.head_count`, `attention.head_count_kv`, `attention.key_length`, `attention.value_length`, `attention.layer_norm_rms_epsilon`, `rope.freq_base`, `rope.dimension_count`, `rope.dimension_sections`, `expert_count`, `expert_used_count`, `expert_feed_forward_length`, `expert_shared_feed_forward_length`, `ssm.conv_kernel`, `ssm.inner_size`, `ssm.state_size`, `ssm.time_step_rank`, `ssm.group_count`, `hyper_connection.count`, `hyper_connection.low_rank`, `attention.indexer.head_count`, `attention.indexer.key_length`, `attention.indexer.top_k`, `attention.compress_ratios`, `full_attention_interval`, `attention.recurrent_layers`, `ple.layers`, `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel`, `ple.eos_token_id`, `ple.image_token_id`, `embedding_length_per_layer`, `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`). Validate non-zero invariants and `hc_count > 1`.

### 2. Exact CPU Dequantizers (`src/dequant.hpp`, `src/dequant.cpp`)
- Implement exact IEEE-754 `f16_to_f32` and `bf16_to_f32` (handling subnormals/zero/inf/nan cleanly without UB).
- Implement exact `dequant_row(GGMLType type, const uint8_t* src, float* dst, int64_t n_elems)` for:
  - `F32`, `F16`, `BF16`
  - `Q4_0`, `Q5_0`, `Q8_0`
  - `Q4_K`, `Q5_K`, `Q6_K`
  - `IQ4_NL`, `IQ4_XS`
- Verify `n_elems % block_size == 0` (fail closed otherwise). Use the exact GGML `kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}` table and exact GGML `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` super-block scale & nibble layouts.

### 3. Direct NVMe Engram / PLE (`src/engram.hpp`, `src/engram.cpp`)
- `EngramTable` opens the target GGUF shard with `open(path, O_RDONLY)` and calls `fcntl(fd, F_NOCACHE, 1)` (fails closed if `fcntl` returns `-1`).
- `compute_ple_rows(tokens, prev_tokens, hparams)`:
  - Exact `ARCHITECTURE.md §2.3` algorithm: EOS resets the predecessor window (`< 0` or `== ple_eos_token_id`); a token's own EOS does NOT reset its own context.
  - For `n = 2..ple_ngram_size`, XOR-mix `(uint64_t)ctx[j] * ple_layer_multipliers[j]` for `j = 0..n-1`; for each head `g in 0..ple_heads_per_ngram-1`, `row = (uint32_t)(mixed % ple_head_vocab_sizes[h] + ple_head_offsets[h])`.
  - Bounds-check `row < n_rows`.
- `gather_rows(rows, dst_f32)` reads each row via `pread(fd, buf, row_bytes, tensor_abs_offset + uint64_t(row) * row_bytes)` (handling partial `pread` loops and EOF errors), dequantizes via `dequant_row`, and multiplies by `scale` if `per_layer_token_embd.scale` is present.
- `ple_layer_forward(...)`: exact `ARCHITECTURE.md §2.3` Layer-2 forward pass including grouped RMSNorm over 4 streams, signed square-root gate `sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))`, `ple_norm_conv`, dilated depthwise causal conv1d (`kernel = ple_conv_kernel`, `dilation = ple_ngram_size`, rolling state of `(kernel - 1) * dilation` steps), `silu`, and `hidden + gated + conv_out`.

### 4. Qwen4 Byte-Level BPE Tokenizer (`src/tokenizer.hpp`, `src/tokenizer.cpp`)
- Load `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`, `tokenizer.ggml.bos_token_id`, `tokenizer.ggml.eos_token_id` from GGUF metadata.
- Split input on control/special tokens (`token_type == 3` or `4`, longest-match first) so `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` never get broken into byte tokens.
- Apply GPT-2/Qwen byte-to-unicode mapping + rank-ordered BPE merge priority queue/loop.
- Implement `decode(tokens)` and `decode_piece(token_id)` converting byte-level unicode back to raw UTF-8 bytes.
- Implement `format_chat(messages, enable_thinking)` producing standard Qwen4 ChatML framing.

## Named red-team failure classes (reviewer hunts these)
1. Integer overflow or unchecked offset in GGUF string/array/tensor parsing causing OOB read on malicious/truncated input.
2. Silent fallback to cached I/O if `F_NOCACHE` fails, or `mmap`/full-tensor read of `per_layer_token_embd.weight`.
3. Wrong `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` bit unpacking or scale sign/offset error (silent garbage on real weights).
4. Wrong PLE n-gram EOS-cut behavior (cutting on token's own EOS, or failing to cut earlier tokens after an EOS in the window).
5. Wrong PLE conv dilation (`dilation = 1` instead of `dilation = ngram_size = 3`) or state shift bug breaking chunked vs single-token equivalence.
6. Signed-sqrt gate missing `sgn(s)` or taking `sqrt` of negative/zero `s` producing `NaN`.
7. BPE tokenizer failing on multi-byte UTF-8, splitting special tokens like `<|im_start|>`, or quadratic blowup on long inputs.
8. Non-Command-Line-Tools compiler flags or Xcode-only dependencies breaking build on `oldfshndog`.

## Verification bar
```sh
make clean && make && make test
```
All tests in `tests/test_smoke.mm` and `tests/test_slice1.cpp` must pass with `-Wall -Wextra -Werror` and zero warnings.
