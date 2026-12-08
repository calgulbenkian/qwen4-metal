# SLICE-3-FORWARD-PARITY — Metal Gated DeltaNet, Qwen Sparse Attention (QSA), full 40-layer Qwen4Engine, Sampler & CLI

- **Repository**: `calgulbenkian/qwen4-metal`
- **Branch**: `feature/s3-forward-parity` (stacked on `feature/s2-metal-core` `d6231db6e39c2f07fd89edc804c6ebf6ff63e5bd`)
- **Orchestrator**: `gemini-4-neon` (`google`, Fable role)
- **Builder**: `claude-opus-5-5` (`claude`, `claude-longtail`, effort `high`)
- **Reviewer**: `grok-4.7` (`grok`, effort `xhigh`), adversarial cross-family review

## Objective

Complete the full end-to-end single-model `Qwen4-35B-A3B` (`qwen4exp`) Metal inference engine per `ARCHITECTURE.md` §§2.1–2.6, plus interactive CLI generation and Slice 1 review hardening:
1. **Metal Gated DeltaNet kernels** (`ARCHITECTURE.md §2.4`) — causal depthwise `conv1d` (`k=4`) + `silu`, per-head L2 norm on `q`/`k`, FP32 recurrent delta-rule kernel over `S[128, 128, 32]` with **modulo** QK head mapping (`hq = h % n_k_heads`, `hk = h % n_k_heads`), `softplus(alpha + dt) * ssm_a` decay gate, and **sigmoid**-gated RMSNorm (`rms_norm(o, ssm_norm) * sigmoid(z)`).
2. **Metal Qwen Sparse Attention (QSA) kernels** (`ARCHITECTURE.md §2.5`) — interleaved `[q | gate]` split, per-head Q/K RMSNorm, **NeoX half-split M-RoPE (`LLAMA_ROPE_TYPE_IMROPE`)**: for text tokens all T/H/W positions equal scalar `pos`, rotating pairs `(i, i + rope_dim/2)` for `i in 0..rope_dim/2 - 1` with `angle = pos * pow(rope_theta, -2.0 * i / rope_dim)` and leaving dims `[rope_dim, head_dim)` unchanged; **Block-4 QSA Indexer** (raw key cache, mean-pool blocks of `compress_ratio=4` -> `index_k_norm` -> NeoX RoPE at block's first position -> 4-head ReLU-rectified scoring scaled by `1/sqrt(idx_dim)` -> top-`min(n_pool, top_k/kpool)` blocks + incomplete tail), causal GQA attention (`16 Q / 2 KV`, `head_dim = 256`) over selected cells, `sigmoid(gate)` output gating, and KV-cache management.
3. **Full 40-layer `Qwen4Engine`** (`src/qwen4_model.hpp`, `src/qwen4_model.mm`) — loads all canonical `qwen4exp` tensors (supporting both merged `hc_*_down_inject` / `attn_qkv_gate` / `ssm_beta_alpha` / `ffn_gate_up_exps` AND separate weight layouts per `llama-arch.cpp`!), enforces Zero-RAM NVMe Engram (`EngramTable` at `ple_layers` — note real Qwen4 sets `ple.layers = [1]` 0-indexed!), runs full prefill (`T >= 1`) and autoregressive decode (`T = 1`) through all `n_layer` blocks and final `output_hc_{norm,down,up}` -> `output.weight` logits, and supports clean `reset_state()` + `unload()` (releasing GPU buffers for Studio idle-unload).
4. **Sampler & Generation CLI** (`src/sampler.hpp`, `src/sampler.cpp`, `src/main.mm`) — greedy (`T=0`), temperature + `top_p` + `min_p` + `top_k` (supporting OBLITERATED recommended defaults `T=0.7, top_p=0.95, min_p=0.08, top_k=0`), streaming stdout token decode (UTF-8 boundary safe), `--prompt`, `--chat` (interactive private REPL), `--think / --no-think`, `--max-tokens`, `--max-ctx`, `--max-gpu-gb`, `--min-free-gb`, and tok/s telemetry (`prefill tok/s`, `decode tok/s`, resident GPU MB, Engram NVMe reads).
5. **Slice 1 `grok-4.7` review WARN hardening** (`src/gguf.cpp`, `src/engram.cpp`):
   - W1: cap `block_count <= 4096` in `load_qwen4_hparams` so hostile metadata cannot trigger multi-GB allocations.
   - W2: validate ALL `ple.head_offsets` and `ple.head_vocab_sizes` slots across `max(offsets.size(), vocab_sizes.size())` in `load_qwen4_hparams` AND use `checked_add_u64` in `compute_ple_rows`.
6. **Exhaustive End-to-End Parity & Unit Tests** (`tests/test_slice3.mm`) wired into `Makefile` (`make test`):
   - Metal Gated DeltaNet vs independent CPU FP64 reference (`max_abs_err <= 1e-4`), verifying modulo QK head mapping (`16 -> 32`), sigmoid (not SiLU!) output gate, and chunked prefill == token-by-token decode!
   - Metal QSA + Block-4 Indexer + M-RoPE vs independent CPU FP64 reference (`max_abs_err <= 1e-4`), verifying both `seq_len <= top_k` (exact dense equivalence) AND `seq_len > top_k` (sparse block-4 selection + tail retention)!
   - Full miniature synthetic `qwen4exp` GGUF model (both merged and unmerged tensor layouts, 4 layers = 3 DeltaNet + 1 QSA, PLE at `il = 1`, 4 HC streams, MoE with 16 experts / top-4 + shared expert, quantized `Q4_K`/`IQ4_XS` weights, NVMe `F_NOCACHE` Engram!) loaded end-to-end by `Qwen4Engine`: verify Metal forward logits match independent CPU FP64 full-model reference within `1e-3`, prefill+decode == step-by-step logits within `1e-4`, `unload()` returns `allocated_bytes() == 0`, and Sampler (`T=0` greedy + `min_p`/`top_p` deterministic seed) + CLI `--prompt` work end-to-end!

## Exact canonical GGUF tensor names (verified from `llama-arch.cpp` & `qwen4exp.cpp`)

Global tensors:
- `token_embd.weight` (`[n_embd, n_vocab]`)
- `output_hc_norm.weight` (`[n_embd, hc]` or `[hc*n_embd]`)
- `output_hc_down.weight` (`[hc*n_embd, hc_lr]`)
- `output_hc_up.weight` (`[hc_lr, hc*n_embd]`)
- `output.weight` (`[n_embd, n_vocab]`; falls back to `token_embd.weight` if absent)
- `per_layer_token_embd.weight` (NVMe `F_NOCACHE` ONLY — NEVER uploaded to GPU!) + optional `per_layer_token_embd.scale`

Per layer `blk.{il}.*` (`il = 0..n_layer-1`):
- Hyper-Connections (attn & ffn):
  - `hc_attn_norm.weight`, `hc_attn_up.weight`, and EITHER `hc_attn_down_inject.weight` (`[hc_dim, hc_lr + hc]`) OR separate `hc_attn_down.weight` (`[hc_dim, hc_lr]`) + `hc_attn_inject.weight` (`[hc_dim, hc]`).
  - `hc_ffn_norm.weight`, `hc_ffn_up.weight`, and EITHER `hc_ffn_down_inject.weight` OR separate `hc_ffn_down.weight` + `hc_ffn_inject.weight`.
- PLE (when `il` is in `hp.ple_layers`, e.g. `il = 1` on real Qwen4):
  - `ple_key.weight` (`[emb_dim, hc_dim]`), `ple_value.weight` (`[emb_dim, n_embd]`), `ple_norm_key.weight`, `ple_norm_query.weight`, `ple_norm_conv.weight`, `ple_conv1d.weight` (`[ple_conv_kernel, 1, hc_dim]` or `[ple_conv_kernel, hc_dim]`).
- Gated DeltaNet (`is_recurrent(il) == true`):
  - EITHER `attn_qkv_gate.weight` (`[n_embd, conv_dim + value_dim]`) OR `attn_qkv.weight` (`[n_embd, conv_dim]`) + `attn_gate.weight` (`[n_embd, value_dim]`).
  - `ssm_conv1d.weight` (`[ssm_d_conv, conv_dim]`), `ssm_dt.bias` (`[n_v_heads]`), `ssm_a` (`[n_v_heads]` — note NO `.weight` suffix! Fall back to `ssm_a.weight` if present).
  - EITHER `ssm_beta_alpha.weight` (`[n_embd, 2 * n_v_heads]`, beta first then alpha) OR separate `ssm_beta.weight` + `ssm_alpha.weight`.
  - `ssm_norm.weight` (`[head_v_dim]`), `ssm_out.weight` (`[value_dim, n_embd]`).
- QSA (`is_recurrent(il) == false`):
  - `attn_q.weight` (`[n_embd, head_dim * n_head * 2]` interleaved `[q|gate]` per head — or merged `attn_qkv.weight` if present), `attn_k.weight` (`[n_embd, head_dim * n_head_kv]`), `attn_v.weight` (`[n_embd, head_dim * n_head_kv]`), `attn_output.weight` (`[head_dim * n_head, n_embd]`), `attn_q_norm.weight` (`[head_dim]`), `attn_k_norm.weight` (`[head_dim]`).
  - Optional QSA indexer (when `indexer_kpool > 0` and `compress_ratios[il] > 0`): `indexer.q_proj.weight` (`[n_embd, idx_n_head * idx_dim]`), `indexer.k_proj.weight` (`[n_embd, idx_dim]`), `indexer.q_norm.weight` (`[idx_dim]`), `indexer.k_norm.weight` (`[idx_dim]`).
- MoE FFN:
  - `ffn_gate_inp.weight` (`[n_embd, n_expert]`), `ffn_down_exps.weight` (`[n_ff_exp, n_embd, n_expert]`), and EITHER `ffn_gate_up_exps.weight` (`[n_embd, 2 * n_ff_exp, n_expert]` stacked per expert: rows `0..n_ff_exp-1` = gate, rows `n_ff_exp..2*n_ff_exp-1` = up, verified from `llama-graph.cpp:2624-2628`) OR separate `ffn_gate_exps.weight` + `ffn_up_exps.weight`.
  - Shared expert (when `ffn_up_shexp.weight` present): `ffn_gate_inp_shexp.weight` (`[n_embd]`), `ffn_gate_shexp.weight`, `ffn_up_shexp.weight`, `ffn_down_shexp.weight`.
  - Also handle optional dense FFN (`n_expert == 0` / no `ffn_gate_inp.weight`) gracefully.

## Owned files

- `src/metal_shaders.hpp`, `src/metal_shaders.cpp` (add DeltaNet, QSA, M-RoPE, Indexer, Embedding/Token-gather Metal kernels)
- `src/metal_ops.hpp`, `src/metal_ops.mm` (add DeltaNet, QSA, M-RoPE, Indexer, Embedding dispatch wrappers)
- `src/qwen4_model.hpp`, `src/qwen4_model.mm` (new: full 40-layer Qwen4Engine, state caches, prefill + decode + unload)
- `src/sampler.hpp`, `src/sampler.cpp` (new: greedy, temp/top_k/top_p/min_p sampler + UTF-8 streaming decoder)
- `src/gguf.cpp`, `src/engram.cpp` (S1 W1 & W2 hardening ONLY)
- `src/main.mm` (add `--prompt`, `--chat`, sampling & memory guardrail CLI flags)
- `tests/test_slice3.mm` (new: exhaustive DeltaNet, QSA/Indexer, full-model parity, W1/W2, sampler & CLI tests)
- `Makefile` (build new sources & run `tests/test_slice3.mm` in `make test`; keep `check-no-mmap`, `check-headers`, `test_smoke`, `test_slice1`, `test_slice2` green)

## NEVER

- Never modify `ARCHITECTURE.md`, `AGENTS.md`, `README.md`, `LICENSE`, `.github/workflows/ci.yml`, `tests/test_smoke.mm`, `tests/test_slice1.cpp`, or `tests/test_slice2.mm`.
- Never load `per_layer_token_embd.weight` into RAM or Metal.
- Never add third-party deps, Xcode CLI tools, or `cmake`.
- Never silently drop the QSA indexer, the `1/sqrt(head_dim)` scaling, the `1/hc` HC scaling, the `2*sigmoid(inject)` combine, or the sigmoid GDN gate.

## Named red-team failure classes
1. Wrong Gated DeltaNet QK head mapping (`h / 2` instead of `h % 16`), wrong `S` transpose orientation, missing `1/sqrt(128)` query scaling, or SiLU instead of **sigmoid** output gate.
2. DeltaNet conv1d (`k=4`) state corruption across prefill chunks (`T > 1`) vs single-token decode (`T = 1`).
3. QSA interleaved `[q | gate]` unpack bug (striding wrong across `head_dim * 2 * n_head`), wrong M-RoPE `partial_rotary_factor` (rotating all 256 dims instead of first `rope_dim = 64`), or missing `sigmoid(gate)` before `wo`.
4. QSA Block-4 Indexer bugs: normalizing/rotating raw keys BEFORE pooling instead of AFTER mean-pooling, wrong block position (not block's first token), missing ReLU before head sum, missing incomplete tail cells, or attending to future causal blocks!
5. Missing `output_hc_{norm,down,up}` final head mixer (or double-applying `1/hc`).
6. `ssm_a` tensor name lookup failing on real GGUF because `blk.{il}.ssm_a` has no `.weight` suffix.
7. `EngramTable` called on wrong layer (hardcoding `il == 2` instead of consulting `hp.ple_layers` — real Qwen4 uses `il == 1`!).
8. `unload()` leaking Metal buffers or leaving `allocated_bytes() > 0`.
9. Hostile `block_count` / mixed-length PLE offset regressions (W1/W2).

## Verification bar
```sh
make clean && make && make test
```
All targets (`check-no-mmap`, `check-headers`, `test_smoke`, `test_slice1`, `test_slice2`, `test_slice3`) must exit 0 with zero warnings under `-Wall -Wextra -Werror`.
