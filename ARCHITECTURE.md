# qwen4-metal — Architecture & Mathematical Specification

Binding contract for all implementation slices of `qwen4-metal`. Every formula below is grounded in the official `Qwen/Qwen4-35B-A3B` `config.json` and the `qwen4exp` GGUF schema.

---

## 1. Non-negotiable system constraints

1. **Zero external ML runtimes.** Pure C++20 + Objective-C++ (`.mm`) + Metal Shading Language (`.metal`), linked only against Apple system frameworks (`-framework Metal -framework Foundation`) and the C/C++ standard library.
2. **Command Line Tools build only.** Must build via `make` using stock `/usr/bin/clang++` (no `cmake`, no `xcodebuild`, no `xcrun metal` CLI required). Metal shaders are embedded/loaded as source and compiled at runtime via `-[MTLDevice newLibraryWithSource:options:error:]` (public Metal API; survives macOS Tahoe 26.3+ upgrades with zero OS pinning).
3. **Zero-RAM NVMe Engram streaming.** `per_layer_token_embd.weight` (~11.5–21.8 GB) MUST be read via `open()` + `fcntl(fd, F_NOCACHE, 1)` + `pread()` on exact byte offsets, never `mmap`-ed into the OS page cache and never uploaded as a persistent GPU buffer.
4. **Loopback-only private surface.** Any HTTP server binds strictly to `127.0.0.1`. Zero outbound network calls, zero telemetry, zero prompt logging to disk by default.
5. **Production host safety (Studio profile).** On shared production hosts (Mac Studio), `--idle-unload-sec` (default `120` in studio profile) releases GPU weight buffers after idle timeout, and `--min-free-gb` refuses to load weights when available memory falls below threshold (yielding cleanly to existing Ollama jobs without pushing macOS into swap).
6. **Numerical parity before optimization.** Every math block (GGUF dequant, Hyper-Connections, Engram PLE, Gated DeltaNet, QSA, MoE) has a deterministic CPU FP64/FP32 reference test; Metal kernels must match CPU reference within `1e-3` max abs error on synthetic tensors and match greedy top-1 tokens on real weights.

---

## 2. Exact `Qwen4-35B-A3B` (`qwen4exp`) Architecture

### 2.1 Dimensions (`config.json` / GGUF `qwen4exp.*`)
- `vocab_size = 248320`, `hidden_size (n_embd) = 2048`, `num_hidden_layers (n_layer) = 40`
- `rms_norm_eps = 1e-6`, `tie_word_embeddings = false`
- Layer schedule (`full_attention_interval = 4`):
  - Layers where `(il + 1) % 4 != 0` (**30 layers**): Gated DeltaNet linear attention
  - Layers where `(il + 1) % 4 == 0` (**10 layers**: `il = 3, 7, 11, 15, 19, 23, 27, 31, 35, 39`): Qwen Sparse Attention (QSA)
- **Hyper-Connections:** `hc_count = 4`, `hc_dim = 4 * 2048 = 8192`, `hc_lowrank = 256`
- **PLE / Engram:** attaches at **`blk.1` (`il == 1`, 0-indexed)** — Hugging Face's 1-indexed `ple_layer_ids = [2]` is GGUF `qwen4exp.ple.layers = [1]`, loaded as `hp.ple_layers` and consulted by `src/qwen4_model.mm` (never hard-coded); `ngram_size = 3`, `heads_per_ngram = 8`, `ple_n_heads = (3 - 1) * 8 = 16`, `ple_conv_kernel = 4`, `ple_dilation = ngram_size = 3`, `ple_hist = (4 - 1) * 3 = 9`
- **Gated DeltaNet:** `n_k_heads = 16`, `n_v_heads = 32`, `head_k_dim = head_v_dim = 128`, `key_dim = 2048`, `value_dim = 4096`, `conv_dim = 2 * key_dim + value_dim = 8192`, `conv_kernel = 4`, `ssm_state = [128, 128, 32]` in FP32
- **QSA:** `n_head = 16`, `n_head_kv = 2`, `head_dim = 256`, `partial_rotary_factor = 0.25` (64 rotary dims), `rope_theta = 10000000`, `mrope_interleaved = true`, `mrope_section = [11, 11, 10]`; indexer: `indexer_n_head = 4`, `indexer_head_dim = 128`, `indexer_kpool = 4`, `indexer_budget = 2048` (512 blocks of 4 + up to 3 tail cells)
- **MoE:** `n_expert = 256`, `n_expert_used = 8`, `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`
- **MTP (Phase 2 / Slice 5):** 1 extra QSA+MoE block (`il = 40`) reading `hc`-wide trunk residual before final head mixer

### 2.2 Residual Stream & Hyper-Connections
1. Input embedding `inpL = token_embd[tok]` (`[2048]`) is broadcast to 4 identical streams: `res_hc[s] = inpL` for `s in 0..3` (`[2048, 4]`).
2. **`hc_mix(x, w_norm, w_down, w_up, w_inject)`** (note: GGUF converter already folded gamma to `1 + w`; supports both separate `w_down`/`w_inject` and merged `w_down_inject` `[hc_dim, hc_lr + hc]`):
   - Per-stream RMSNorm: `xn[:, s] = rms_norm(x[:, s], eps) * w_norm[:, s]` for `s in 0..3`, flattened to `xn_flat` (`[8192]`).
   - Low-rank projection: `lo = silu((w_down @ xn_flat) / 4.0)` (`[256]`).
   - Gate: `gate = w_up @ lo` (`[8192]`, reshaped `[2048, 4]`).
   - Mixed stream: `mixed[d] = (1/4) * sum_{s=0..3} xn[d, s] * sigmoid(gate[d, s])` (`[2048]`).
   - Scatter weights (when `w_inject` present): `inject = (w_inject @ xn_flat) / 4.0` (`[4]`).
3. **`hc_combine(residual, block_out, inject)`**:
   - `w[s] = 2.0 * sigmoid(inject[s])` for `s in 0..3`.
   - `out[:, s] = residual[:, s] + w[s] * block_out[:]`.
4. **Final head (no separate `output_norm`):**
   - `cur = hc_mix(res_hc, hc_head_norm, hc_head_down, hc_head_up, nullptr)` (`[2048]`).
   - `logits = output.weight @ cur` (`[248320]`).

### 2.3 Engram / PLE at `blk.1` (NVMe-streamed)
Before `hc_attn_mix` on every layer in `hp.ple_layers` — for Qwen4-35B-A3B that is `blk.1` (`il == 1`, 0-indexed; HF's 1-indexed "layer 2", `ple_layer_ids = [2]`). Earlier slices call this block "Layer-2 PLE" in that 1-indexed sense:
1. **Host-side n-gram hash (exact `qwen4exp` rule):**
   - Window `ctx[0] = tok[t]`; for `s = 1..ngram_size-1`, walk back in sequence history. If predecessor is missing (`< 0`) or equals `ple_eos_token_id`, cut the window and set `ctx[s..ngram_size-1] = ple_eos_token_id`. (A token's own EOS does not cut its own context.)
   - For `n = 2..ngram_size`:
     `mixed = (uint64_t)ctx[0] * mult[0] ^ ... ^ (uint64_t)ctx[n-1] * mult[n-1]`
     For `g = 0..heads_per_ngram-1` (`h = (n - 2)*heads_per_ngram + g`):
     `row[h] = (uint32_t)(mixed % head_vocab_sizes[h] + head_offsets[h])`
2. **Direct NVMe gather (`F_NOCACHE` + `pread`):**
   - Read the 16 quantized rows `row[0..15]` of `per_layer_token_embd.weight` (`ple_head_dim` elements per row), dequantize to FP32, apply optional `per_layer_token_embd.scale` if present, concatenate to `emb` (`[ple_head_dim * 16]`).
3. **Gated injection & dilated causal conv:**
   - `key = ple_key @ emb` (`[8192]`), `value = ple_value @ emb` (`[2048]`).
   - Grouped RMSNorm per stream: `k_n = grouped_rms_norm(key, ple_norm_key)`, `q_n = grouped_rms_norm(hidden, ple_norm_query)`.
   - Per-stream dot product: `s[c] = dot(k_n[:, c], q_n[:, c]) / sqrt(2048.0)`.
   - Signed square-root gate: `gate[c] = sigmoid(sgn(s[c]) * sqrt(max(|s[c]|, 1e-6)))`.
   - `gated[:, c] = value[:] * gate[c]`.
   - `normed = grouped_rms_norm(gated, ple_norm_conv)` (`[8192]`).
   - Depthwise causal conv1d with `kernel = 4`, **`dilation = ngram_size = 3`** (maintaining 9-step per-channel history):
     `conv_out[ch, t] = silu(sum_{k=0..3} w_conv[k, ch] * x_hist[ch, t - (3 - k) * 3])`.
   - Residual update: `hidden_out = hidden + gated + conv_out`.

### 2.4 Gated DeltaNet (`is_recr(il) == true`, 30 layers)
1. Projections (merged `wqkv_z` / `ssm_beta_alpha_cat` or separate weights):
   - `qkv_mixed` (`[8192]`), `z` (`[4096]`), `beta = sigmoid(W_beta @ cur)` (`[32]`), `gate = softplus(W_alpha @ cur + ssm_dt) * ssm_a` (`[32]`, where `ssm_a` is pre-stored `-exp(A_log)`).
2. Depthwise causal conv1d (`k = 4`, 8192 channels, 3-step history) followed by `silu`.
3. Split into `q` (`[128, 16]`), `k` (`[128, 16]`), `v` (`[128, 32]`).
4. Per-head **L2 norm** on `q` and `k` (`x / sqrt(sum(x^2) + eps)`).
5. Recurrent step for each V-head `h in 0..31` with **modulo** QK head mapping `hq = h % 16`, `hk = h % 16`, state matrix `M[j][i] = S[i][j]` (`[128, 128]` FP32):
   - `M *= exp(gate[h])`
   - `delta[j] = (v[h, j] - dot(M[j, :], k[hk, :])) * beta[h]`
   - `M[j, :] += delta[j] * k[hk, :]`
   - `o[h, j] = dot(M[j, :], q[hq, :]) * (1.0 / sqrt(128.0))`
6. **Sigmoid-gated** RMSNorm output (NOT SiLU):
   - `y[h, :] = rms_norm(o[h, :], ssm_norm, eps) * sigmoid(z[h, :])`
   - `out = ssm_out @ flatten(y)` (`[2048]`).

### 2.5 Qwen Sparse Attention (`is_recr(il) == false`, 10 layers)
1. `Q_full = wq @ cur` packs interleaved `[q | gate]` per head (`16 × 2 × 256`); `K = wk @ cur` (`2 × 256`), `V = wv @ cur` (`2 × 256`).
2. Per-head RMSNorm on `Q` (`attn_q_norm`) and `K` (`attn_k_norm`).
3. Interleaved M-RoPE on `Q` and `K` (`rotary_dim = 64`, `theta = 10000000`, text positions identical across T/H/W sections).
4. **Block-4 QSA Indexer:**
   - Raw indexer key `k_raw = index_k_proj @ cur` (`[128]`), stored in indexer cache.
   - Each full block of 4 tokens averages its 4 raw keys -> RMSNorm (`index_k_norm`) -> RoPE at the block's first member position -> `k_pool`.
   - Indexer query `q_idx = RoPE(RMSNorm(index_q_proj @ cur, index_q_norm))` (`[128, 4]`).
   - **Indexer RoPE is partial: `rotary_dim = 64`** of the 128 indexer dims (NeoX half split over the first 64, the other 64 unrotated), for both `k_pool` and `q_idx` — exactly `d.idx_rope_dim = std::min(hp.rope_dim, hp.indexer_head_dim)` = `min(64, 128)` in `src/qwen4_model.mm`.
   - Block score: `score[b] = (1/sqrt(128)) * sum_{h=0..3} relu(dot(q_idx[h], k_pool[b]))`.
   - Select top `min(n_pool, 2048 / 4)` causal blocks + incomplete tail (up to 3 cells). (When `seq_len <= 2048`, all causal tokens are selected.)
5. GQA attention (`16 Q / 2 KV`, `scale = 1/sqrt(256)`) over selected cells, multiplied by `sigmoid(gate)`, projected by `wo`.

### 2.6 Mixture of Experts (40 layers)
1. Router: `probs = softmax(ffn_gate_inp @ cur)` (`[256]`), select top-8 `(idx, weight)`, renormalize `weight /= sum(top8)`.
2. Routed output: `sum_{k=0..7} weight[k] * (W_down[idx[k]] @ (silu(W_gate[idx[k]] @ cur) * (W_up[idx[k]] @ cur)))`.
3. Shared expert: `s_gate = sigmoid(dot(ffn_gate_inp_shexp, cur))`, `s_out = s_gate * (W_down_sh @ (silu(W_gate_sh @ cur) * (W_up_sh @ cur)))`.
4. `ffn_out = moe_out + s_out`.

---

## 3. Slice Delivery Plan

- **Slice 1 (`Q4M-S1-GGUF-ENGRAM`):** GGUF v3 single + split-shard parser, `qwen4exp` hparam & tensor loader, BPE tokenizer + Qwen4 chat template, direct `F_NOCACHE`/`pread()` NVMe Engram gather + layer-2 PLE math + unit tests.
- **Slice 2 (`Q4M-S2-METAL-CORE`):** Objective-C++ Metal runtime (`newLibraryWithSource:`), quantized GPU dequant/GEMV kernels (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, `Q5_0`, `Q4_0`, `F16`/`BF16`/`F32`), fused Hyper-Connections, fused MoE + shared expert, numerical parity tests against CPU FP64 reference.
- **Slice 3 (`Q4M-S3-FORWARD-PARITY`):** Metal Gated DeltaNet + QSA + full 40-layer forward pass + greedy/sampling loop + real-weight parity verification against `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`.
- **Slice 4 (`Q4M-S4-PRIVATE-SURFACE`):** Interactive CLI + zero-dependency `127.0.0.1` HTTP/Web private UI, host profiles (`macbook`, `m1-32gb`, `studio` with `2m` idle unload + free-RAM admission check).
- **Slice 5 (`Q4M-S5-MTP`, optional perf):** Fused `blk.40` Multi-Token Prediction speculative decoding.
