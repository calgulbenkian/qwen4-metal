# qwen4-metal

Single-model, zero-dependency **C++20 / Objective-C++ + Metal** inference engine built from scratch for **`Qwen4-35B-A3B`** (`qwen4exp` architecture) — specifically targeting [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) (and compatible with any `qwen4exp` GGUF, including `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` and stock `Qwen/Qwen4-35B-A3B`).

No `llama.cpp`. No MLX. No Python. No Xcode CLI required — builds with stock macOS Command Line Tools (`clang++`) and compiles `.metal` shaders at runtime via Apple's public Metal API (runs cleanly on macOS Tahoe 26.3+ with no OS pinning required).

## Why a single-model engine?

`Qwen4-35B-A3B` packs ~56.8B parameters across five specialized blocks:
- **4-stream Hyper-Connections** (`hc_count = 4`, `hc_lowrank = 256`) wrapping all 40 layers
- **20.5B Engram / Per-Layer N-Gram Embedding table** attached at **`blk.1` (`il == 1`, 0-indexed)** — Hugging Face's 1-indexed `ple_layer_ids = [2]` ("layer 2"), i.e. `hp.ple_layers = [1]` in `src/qwen4_model.mm` — streamed straight from internal NVMe via `pread()` + `F_NOCACHE` (**0 MB RAM** by default, zero macOS page-cache bloat; an opt-in `--engram-cache-mb N` raw-row cache exists, default off)
- **30× Gated DeltaNet** linear-attention layers (`[128×128]` FP32 recurrent state × 32 V-heads: **O(1) flat memory** in context length)
- **10× Qwen Sparse Attention (QSA)** layers (16 Q / 2 KV heads, `head_dim = 256`, M-RoPE `partial_rotary = 0.25`, block-4 pooled indexer `budget = 2048` with partial `rotary_dim = 64`); their KV + indexer caches **grow linearly** with context length (sized to `max_ctx` at load)
- **40× 256-expert MoE blocks** (top-8 routed + 1 shared expert, `intermediate = 512`)

Hard-coding this exact graph in C++20 + fused Metal shaders gives us:
1. **Strict flat RAM ceilings** with `F_NOCACHE` direct-NVMe Engram streaming (critical for 32 GB Apple Silicon hosts sharing RAM with other workloads).
2. **Fused Metal kernels** for Hyper-Connections, Gated DeltaNet, and top-8 MoE dequant+SwiGLU.
3. **Standalone private surface** bound to `127.0.0.1` only — zero outbound network, zero telemetry, zero vendor accounts.

### What runs today

`qwen4-metal` runs **text-only** inference with optional lossless hybrid speculative decoding (`--spec-ngram` / `--spec-mtp`). The Vision tower is not wired into the engine. MTP GGUFs (`qwen4exp.nextn_predict_layers >= 1`, e.g. a 41-block file with one trailing full-attention `blk.40.*` layer) load and run their base layers by default, and activate `blk.40` for lossless speculative drafting when `--spec-mtp K` is passed. The O(1) flat-memory property applies to the 30 Gated DeltaNet layers only; the 10 QSA layers keep a KV + indexer cache that scales linearly with context length (`--kv-cache f16|nvfp4` compresses it up to `6.73×`).

## Host targets & recommended quants

| Host | Spec | Recommended GGUF | Resident RAM (Engram on NVMe) | Notes |
|---|---|---|---|---|
| **MacBook Pro (M4 Pro)** | 48 GB RAM, ~273 GB/s | `OBLITERATED.i1-Q4_K_M` (36.0 GB) or `i1-IQ4_XS` (31.0 GB) | ~19.5–22 GB | Independent offline private surface |
| **MacBook Pro (2021 M1 Max)** | 32 GB RAM, 400 GB/s, 4 TB NVMe | `OBLITERATED.i1-IQ4_XS` (31.0 GB) | ~19.5 GB | Coexists with Switchboard, Meet Chrome, CI |
| **Mac Studio (M3 Ultra)** | 96 GB RAM, 800 GB/s | `OBLITERATED.i1-Q4_K_M` (36.0 GB) | ~22 GB (auto-unload 2m) | Studio production guardrails: never touches Ollama; yields to resident Ollama private jobs |

Built-in `--profile` guardrails: `macbook` and `studio` default to `max_ctx = 32768` (measured on the 48 GB M4 Pro: +1.08 GB GPU RAM, 22.45 GB resident, no decode slowdown); `m1-32gb` stays at `4096`. An explicit `--max-ctx N` always wins.

`--kv-cache f32|f16|nvfp4` (default `f32`, numerically identical to earlier slices) selects the QSA KV cache storage: `f16` stores IEEE half K/V rows, `nvfp4` stores FP4 E2M1 nibbles with one FP16 scale per 16 elements (both keep FP16 pooled indexer keys and run fused Metal pack / attention kernels). The Block-4 indexer keeps only a 4-slot raw-key tail (2 KiB per layer) instead of a full-context raw-key cache. Measured for the 10 QSA layers (`tests/test_slice8.mm`): 1320 MiB (`f32`), 660 MiB (`f16`), 220 MiB (`nvfp4`) at 32K, and 880 MiB (`nvfp4`) at 128K. `GET /health` reports the active `kv_cache`.

`--ple-gguf PATH` streams the Engram table (`per_layer_token_embd.weight`, plus an optional `per_layer_token_embd.scale`) from a standalone single or split GGUF instead of the model's own, still through `F_NOCACHE` + `pread()` at 0 MB RAM: a compact `IQ4_XS` / `Q4_K_M` core can run with a higher-precision `Q8_0` table. Loading fails closed when the file is missing or malformed, lacks the tensor, has a different row width than the model's embedded table, or does not cover every PLE head's rows; snapshots never cross tables. The load banner and `GET /health` (`engram_type`, `ple_external`) report the table in use.

`--ppl FILE` prints one deterministic perplexity line (`ppl: tokens=… scored=… nll=… ppl=… prefill_tok_s=… kv=… engram=… elapsed_s=…`, never the text): exact FP64 log-sum-exp cross-entropy over the tokenized file in windows of `--ppl-ctx` tokens (default `min(max_ctx, 2048)`), non-overlapping or sliding by `--ppl-stride` (only new targets scored), optionally capped by `--ppl-max-tokens`. Use it for `--ple-gguf` / `--kv-cache` / quantization ablations.

`--spec-ngram K` (0..16) and `--spec-mtp K` (0..8) turn on lossless speculative decoding for `--prompt`, `--chat` and `--serve` (both default `0`: no extra GPU bytes and the unchanged decode loop). The N-gram drafter proposes up to `K` tokens from the longest recent repeated suffix (3..8 tokens; works on any GGUF, ~2.3 MB of fixed host tables); `--spec-mtp` drafts with the GGUF's trailing MTP block (`blk.<base>.nextn.*`, e.g. `Qwen4-35B-A3B-OBLITERATED-MTP-Q4_K_M.gguf`) when the N-gram drafter finds no match, and fails closed on a GGUF without one. Each draft is verified in one batched forward pass; rejected tokens are rolled back without any replay pass (per-step Gated DeltaNet / PLE state snapshots plus QSA cache truncation, for every `--kv-cache` type). Greedy parity is tested against the plain decoder on the covered synthetic fixtures and configurations. Different batch shapes, kernels, or devices can change rounding at near-tied logits. Sampled output keeps the exact target distribution (Leviathan et al. rejection sampling). The stats line gains `| spec drafted=D accepted=A rate=R%` (counters only).

Matmul kernels are chosen from `(type, in_dim, T == 1)` (`metal_mat_kernel()`) — never `out_dim` — so merged / separate tensors and prefill chunks agree bit for bit: a full-SIMD GEMV for `in_dim == 256` float weights (`hc_*_up`), an 8-SIMD-group split-K GEMV for `in_dim >= 8192` (`hc_*_down_inject`), and a hierarchical-FP32 `simdgroup_float8x8` tiled GEMM for prefill at `in_dim >= 512` (8 formats), with an opt-in small-batch hint (`prefer_small_mm`) routing `2 <= T <= 17` bursts inside `Qwen4Engine` to the Split-K 8-token GEMM to avoid 32×32 MMA under-occupancy during speculative verification. Single-token decode overlaps the layer-1 Engram NVMe reads with layer 0 on the GPU (bit-identical to the synchronous path).

Indexed MoE projections group routed pairs by expert at 64 or more tokens. The gate/up and down projections share one GPU grouping pass. Single-token Q4_K and Q6_K merged experts at 2048 × 512 with top-8 routing fuse SwiGLU. Run `make build/test_slice13a`, then `Q4M_BENCH_MOE=1 build/test_slice13a` or `Q4M_BENCH_IQ4XS=1 build/test_slice13a` for median GPU timings in microseconds.

## Private server (`--serve`, 127.0.0.1 only)

- `GET /` Private Chat UI (zero external URLs): persistent "Context limit reached" banner after an automatic history reset, amber context meter + hint at 80% full, one-click **Continue** (after a `length` cutoff, thinking off) and **Handoff** (a ≤20-line Handoff Spec with an **Apply to System & Reset** button that loads it as the system prompt on a clean context).
- `GET /v1/models`, `POST /v1/chat/completions` (OpenAI-compatible): `tools` / `tool_choice`, `role: "tool"` messages and assistant `tool_calls` (Qwen's official tool template; replies parsed into `message.tool_calls` / streamed `delta.tool_calls` with `finish_reason: "tool_calls"`), plus exact-prefix reuse — an append-only follow-up continues the live KV / GDN state, and a leading system (+ tools) block of 64–4096 tokens is snapshotted to host RAM and restored for later requests (`usage.prompt_tokens_details.cached_tokens`).
- `--turn-snap-max-tokens N` sets the turn snapshot limit from 64 to 32768 tokens (default 16384). The separate `--turn-snap-mb` host cap defaults to 512 MiB. Both `/health` and `/api/tokenize` report the limits. Snapshots preserve committed MTP rows and pending hidden states so drafting can resume immediately after restore.
- `GET /health` also reports `engram_cache_hits` / `engram_cache_misses` / `engram_cache_bytes`, `engram_type` and `ple_external` (`"none"` / `false` while unloaded), and the speculative-decoding counters `spec_ngram`, `spec_mtp`, `spec_drafted`, `spec_accepted`, `spec_accept_rate` (all `0` when disabled).

## Local server control

With `--serve --port 0 --ready-fd N`, the server writes one JSON line to inherited descriptor N after listen and closes it. The line reports the PID, assigned loopback port, profile, memory limits, context size, lazy loading and authentication status. It signals a bound listener. An eager model load can still fail.

For private clients, pass `--auth-token-fd N` to both programs with separate pipes carrying the same printable ASCII bearer token (no spaces, up to 4096 bytes including optional trailing CR/LF, close the writer). Authentication covers every route, including the UI. Without this flag, local requests remain unauthenticated. Never put credentials in command arguments.

`POST /api/tokenize` takes either `{"text":"..."}` or the completion request's messages, tools and thinking mode. It counts tokens without advancing chat or running inference. On a lazy server the tokenizer reads GGUF metadata only. The snapshot estimate is zero until the engine loads, so preliminary eligibility cannot guarantee a snapshot. RAM headroom and the exact pre-assistant boundary are checked at generation time.

## Local autonomous harness (`tools/q4m_agent.py`)

The Python 3.9+ harness uses the standard library and connects only to 127.0.0.1. For example, in a trusted project with a unittest suite, run

```sh
python3 tools/q4m_agent.py --workspace /path/to/repo \
  --goal "Add tests for foo.py" \
  --verify-cmd 'suite=["python3","-m","unittest","discover","-v"]' \
  --final-verify "python3 -m unittest discover -v"
```

Plans contain 1–8 tasks with unique IDs, optional `depends_on`, target `files` (or explicit `"scope":"workspace"`) and a registered `verify_id`. Available profiles include `unittest`, `python_compile`, `make_test` and `pytest` (requires an existing pytest installation). An omitted ID defaults to the first operator-supplied `--verify-cmd`, then to `final` if supplied. The controller parses `--final-verify` as fixed arguments with Python's shlex. Shell operators have no special meaning. Old plans with `verify_cmd` must be migrated.

The Workspace Broker walks file paths relative to open directories, rejects links and protected paths, bounds text reads, and replaces files atomically. Model writes are limited to declared targets. A task needs its files, a passing check on the current revision and an explicit `finish_task`. Downstream tasks are skipped on failure. A failing final check can trigger one repair phase bounded by `--repair-steps`, `--repair-max-cmds` and `--repair-timeout-s`.

**Use a trusted workspace.** Registered commands use fixed argument lists, a minimal environment, closed stdin, bounded output and a separate process group. Tests, imports and Makefiles can still execute model-written or project code with your user permissions, including access outside the workspace and to the network. On macOS, `--sandbox` runs verification and shell commands under `sandbox-exec`. It blocks network access, denies reads of selected credential directories and limits writes to the workspace, a temporary directory and three device files. Other files remain readable. Isolation defaults to off. `--allow-unsafe-shell` additionally exposes arbitrary shell commands to the model. Revisions cover broker changes and observed files. Avoid concurrent external writers.

Before each builder call the agent counts the exact messages and tools, reserves completion space and compacts history into controller-owned task state at 75% of context or under snapshot pressure. Health discovery defaults to 4096 tokens on failure. Legacy servers returning 404 for token counting use an approximate character estimate.

Use `--goal-stdin --no-disk-artifacts` to keep the goal out of argv and suppress automatic PLAN.md and report writes. Explicit work products and files created by verification commands can still persist. `--events-jsonl` emits version 1 progress events with run-local task aliases and one terminal `run.finished`. Send newline-delimited `{"cmd":"cancel"}` through `--control-fd N` to stop between turns or terminate a running command group. With `--require-approval`, answer each `approval.required` for model writes or commands with `{"cmd":"approve","id":"..."}` or `{"cmd":"decline","id":"..."}`. Events omit arguments and file contents, so approval is by operation type only.

## Build & test

```sh
make
make test
```

## Governance

Built and governed through Calouste 2 BuilderOS (`calgulbenkian/qwen4-metal`, private sibling product repository). No runtime dependency on Calouste 2 in either direction. See [ARCHITECTURE.md](ARCHITECTURE.md) and [AGENTS.md](AGENTS.md).
