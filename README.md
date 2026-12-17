# qwen4-metal

Single-model, zero-dependency **C++20 / Objective-C++ + Metal** inference engine built from scratch for **`Qwen4-35B-A3B`** (`qwen4exp` architecture), targeting [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) and compatible `qwen4exp` GGUF exports (including `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` and stock `Qwen/Qwen4-35B-A3B`).

No `llama.cpp`. No MLX. No Xcode.app required. The core engine (`src/`) builds with stock macOS Command Line Tools (`clang++`) and compiles `.metal` shaders at runtime via Apple's public Metal API (macOS 15+ and macOS Tahoe 26.3+). Optional layers stay zero-external-dependency as well: the autonomous workspace harness (`tools/`) uses Python 3.9+ stdlib only, and the native macOS workbench (`app/`) compiles with stock CLT `swiftc -swift-version 5`.

## Why a single-model engine?

`Qwen4-35B-A3B` packs ~56.8B parameters across five specialized blocks:
- **4-stream Hyper-Connections** (`hc_count = 4`, `hc_lowrank = 256`) wrapping all 40 layers
- **20.48B Engram / Per-Layer N-Gram Embedding table** attached at **`blk.1` (`il == 1`, 0-indexed)** (Hugging Face's 1-indexed `ple_layer_ids = [2]`), streamed straight from internal NVMe via `pread()` + `F_NOCACHE` (**0 MiB persistent RAM** by default, zero macOS page-cache growth; an opt-in `--engram-cache-mb N` raw-row LRU exists, default off)
- **30x Gated DeltaNet** linear-attention layers (`[128x128]` FP32 recurrent state x 32 V-heads: **O(1) flat memory** in context length, 60.0 MiB total)
- **10x Qwen Sparse Attention (QSA)** layers (16 Q / 2 KV heads, `head_dim = 256`, M-RoPE `partial_rotary = 0.25`, Block-4 pooled indexer `budget = 2048` with partial `rotary_dim = 64`), whose KV + indexer caches scale linearly with context length (`--kv-cache nvfp4` compresses them 6.0x; 6.73x combined with the 20 KiB 4-slot indexer ring)
- **40x 256-expert MoE blocks** (top-8 routed + 1 shared expert, `intermediate = 512`)

Hard-coding this exact graph in C++20 + fused Metal shaders gives us:
1. **Strict flat RAM ceilings** with static-checked zero-`mmap` direct-NVMe Engram streaming (`make check-no-mmap`) and pre-load working-set admission (critical for 32 GiB Apple Silicon laptops sharing RAM with other workloads).
2. **Fused Metal kernels** for Hyper-Connections, Gated DeltaNet, radix-compacted sparse QSA, GPU-side grouped MoE prefill (`T >= 64`) with `32x16` FP32 `simdgroup_float8x8` MMA (`T >= 128`) and partitioned pair histograms, fused single-token `Q4_K`/`Q6_K` SwiGLU decode, and threadgroup-local `IQ4_XS` decode LUTs.
3. **Standalone private surface** bound to numeric `127.0.0.1` only: zero outbound network sockets, zero telemetry, zero vendor accounts.

### What runs today

`qwen4-metal` runs **text-only** inference with optional hybrid speculative decoding (`--spec-ngram` / `--spec-mtp`). The Vision tower is not wired into the engine. MTP GGUFs (`qwen4exp.nextn_predict_layers >= 1`, e.g. a 41-block file with one trailing `blk.40.*` layer) load and run their base layers by default, and activate `blk.40` for speculative drafting when `--spec-mtp K` is passed. The O(1) flat-memory property applies to the 30 Gated DeltaNet layers; the 10 QSA layers scale linearly with context length (`220 MiB` at 32K and `880 MiB` at 128K under `--kv-cache nvfp4`).

## Host targets & measured 3-Mac highlights

| Host | Spec / Guardrails | Evaluated GGUF | 28.7K Prefill / Decode (`nvfp4`) | 122.9K (128K) Pre / Dec / Peak | 16K-128K NIAH Recall | 128K RAM vs `llama.cpp` |
|---|---|---|---|---|---|---|
| **Mac Studio (M3 Ultra)** | 60-core GPU, 96 GiB (`studio`: locked 16 GiB floor, `ub=512`) | `i1-Q4_K_M` (33.53 GiB) + `MTP` + `Q8_0` PLE | **894.7** / **50.6** tok/s | **803.2** / **42.6** tok/s @ 22.32 GiB (0 swap) | **24/24** (`12/12` `nvfp4` + `12/12` `f16`) | **-1.76 GiB** vs F16 / **-0.36 GiB** vs Q8_0 (85.5% dec) |
| **MacBook Pro (M4 Pro)** | 20-core GPU, 48 GiB (`macbook`: 38 GiB GPU cap, `ub=512`) | `i1-Q4_K_M` (33.53 GiB) | **361.4** / **37.2** tok/s | **331.0** / **35.1** tok/s @ 22.01 GiB (424.0K host swap) | **9/9** (`nvfp4`, 32K-128K) | **-1.63 GiB** vs F16 / **-0.48 GiB** vs Q8_0 (92.3% dec) |
| **MacBook Pro (M1 Max)** | 32-core GPU, 32 GiB (`m1-32gb`: 19.5 GiB GPU cap, `ub=128`) | `i1-IQ4_XS` (31.15 GiB) + `Q8_0` PLE | **170.9** / **28.9** tok/s | **113.1** / **22.9** tok/s @ 19.34 GiB (54.8K host swap) | **7/7** completed (2 mid-prefill ref.) | **-2.11 GiB** vs F16 / **-0.32 GiB** vs Q4_0 (74.1% dec) |

Additional verified highlights on the Slice 14A engine binary (`0508aab`, with staged Slice 14B benchmark runners verified byte-for-byte via `runner_sha256` and uniform per-host `binary_sha256` in [`benchmarks/results/manifest.json`](benchmarks/results/manifest.json); see [`paper/main.pdf`](paper/main.pdf) and [`benchmarks/README.md`](benchmarks/README.md)):
- **Independent full-model numerical fidelity vs `llama.cpp` (`f5b4584`):** **5/5** top-1 match in `f16` (mean top-64 probability cosine **0.9939** on `i1-Q4_K_M`, identical to 6 decimal places across M3 Ultra and M4 Pro; **5/5** top-1 in both `f16` and `nvfp4` on M1 Max `i1-IQ4_XS`, cosine **0.9989** in `f16` and **0.9911** in `nvfp4`), with exact matched **15,360-token** strided WikiText-2 PPL within **+0.004%** (`5.7770` vs `5.7768`, `f16`) and **+0.27%** (`5.7922`, `nvfp4`) on `i1-Q4_K_M` and **+0.165%** (`f16`) / **+0.62%** (`nvfp4`) on M1 Max `i1-IQ4_XS`.
- **Matched single-slot, 512 MiB cache autonomous repo tasks vs `llama-server`:** across 3 multi-file Python repositories under Seatbelt isolation (including Seatbelt-sandboxed post-run verification against immutable harness-owned reference tests), `qwen4-metal` (`nvfp4` + `turn_snap` + adaptive `ng6`) passes **3/3** immutable reference `unittest` suites on both hosts (**2/3** fully verified within the 16-step cap in **176.6 s** at **22.66 GiB** peak / **21.97 GiB** RSS on Studio; **1/3** verified in **276.2 s** at **22.41 GiB** peak / **11.14 GiB** RSS on M4 Pro), running **1.34x** faster than `llama-server` FP16 on Studio (**1/3** verified, **2/3** ref, 237.0 s, 24.91 GiB Studio RSS; **1.43x** faster on M4 Pro: **1/3** verified, **2/3** ref, 395.5 s, 21.66 GiB RSS) and outperforming `llama-server` Q4_0 (**0/3** verified, 332.4 s Studio / 302.8 s M4 Pro).
- **Multi-workload speculative decoding (5 workloads, 105 modes, 315 trials):** **144/144** primary code-edit trials and **60/60** M1 Max trials match greedy baselines byte-for-byte via SHA-256, reaching **123.0 tok/s (2.14x)** on M3 Ultra JSON schema (`ngram 8`), **110.5 tok/s (1.94x)** Hybrid on C++ bounds, **74.2 tok/s (1.65x)** on M4 Pro, and **62.3 tok/s (1.66x)** on M1 Max.
- **Controlled `llama.cpp` comparison (`f5b4584`, FP16 / Q8_0 / Q4_0 KV):** Slice 14A's `32x16` MMA grouped MoE narrows the 30K-128K prefill gap to **1.52-1.58x** on Studio (`931.0` / `815.3` tok/s in the comparison harness) and **1.67-1.74x** on M4 Pro (`362.2` / `338.1` tok/s). On single-turn 128K prompts, `qwen4-metal` cuts memory by 1.63-2.11 GiB vs FP16 and 0.36-1.11 GiB vs Q8_0 across all three hosts (0.32 GiB below Q4_0 on M1 Max; +0.29 to +0.42 GiB peak relative to Q4_0 RSS on M4 Pro/Studio due to upfront `ub=512` scratch).
- **Multi-turn `turn_snap` prefix reuse:** **4.00x** wall-time speedup on M3 Ultra and **4.04x** on M4 Pro across the 10-turn fixed coding transcript (0.4K to 16.3K tokens, **4.91x** fewer fresh prompt tokens, **10/10** cross-host exact SHA-256; **10/10** within-host OFF vs ON exact in the archived `--ubatch 64` control).

Built-in `--profile` guardrails: `macbook` and `studio` default to `max_ctx = 32768` (`studio` locks `min_free_ram_bytes >= 16 GiB` so resident Ollama services are never starved); `m1-32gb` defaults to `max_ctx = 4096` with a strict 19.5 GiB GPU cap. An explicit `--max-ctx N` always wins, subject to pre-load working-set admission.

## Qwen4 chat

Use `--reasoning-effort off|low|high|xhigh` with `--prompt`, `--chat` or `--serve` (default `high`). `--no-think` selects `off`. Conflicting controls fail. The official Qwen4 text template uses a leading effort instruction, tight think tags, XML function calls and separate tool turns. Only template segments recognize control tokens. `--raw` bypasses chat formatting.

HTTP chat requests accept `reasoning_effort`, `think` or `enable_thinking`. OpenAI completions separate reasoning into `reasoning_content`, including streaming deltas. Replay that field for history, or use `preserve_thinking: false` to drop reasoning before the last user message. CLI output includes generated reasoning. Keep sensitive data out of prompts when a caller lacks access.

## Core engine flags & kernels

- `--kv-cache f32|f16|nvfp4` (default `f32`) selects QSA KV cache storage: `f16` stores IEEE binary16 K/V rows, `nvfp4` stores FP4 E2M1 nibbles with one FP16 scale per 16 elements (both keep FP16 pooled indexer keys, a 20 KiB 4-slot raw-key tail ring, and radix-compacted top-2048 sparse FlashDecoding). Across the 10 QSA layers: 1,320 MiB (`f32`), 660 MiB (`f16`), 220 MiB (`nvfp4`) at 32K, and 880 MiB (`nvfp4`) at 128K.
- `--ple-gguf PATH` streams the Engram table (`per_layer_token_embd.weight`, plus optional scale) from a standalone GGUF through `F_NOCACHE` + `pread()` at 0 MiB extra persistent RAM, allowing a compact `IQ4_XS` / `Q4_K_M` core to stream a `Q8_0` Engram table.
- `--ppl FILE` runs bounded streaming FP64 cross-entropy perplexity (`--ppl-ctx`, `--ppl-stride`, `--ppl-max-tokens`) over a single reusable micro-batch logit slice without materializing full `[T, V]` logit matrices.
- `--spec-ngram K` (0..16), `--no-adaptive-ngram`, and `--spec-mtp K` (0..8) enable hybrid speculative decoding for `--prompt`, `--chat`, and `--serve` with zero-replay `VerifyStepCache` rollback across all KV formats (`f32`/`f16`/`nvfp4`) and Leviathan rejection sampling for `temp > 0`.
- `--dump-next-logits K` with `--prompt` prints a single JSON line containing the top 1 to 256 tokens with full-vocabulary probabilities, 64 stride probes and summary statistics. Add `--max-tokens 0` for JSON alone. No output file is created.
- **Prefill and decode.** The Studio and MacBook profiles default to `--ubatch 512`. The M1 profile stays at 128 and enforces a 19.5 GiB GPU cap. Expert pairs are grouped at 64 tokens. Starting at 128 tokens, eligible projections use 32×16 FP32 Metal MMA tiles. The reduction order differs from scalar grouping and can change greedy continuations. Decode keeps the fused single-token gate and up projections. Run `Q4M_BENCH_PREFILL=1 build/test_slice14a build/qwen4-metal` to compare grouped kernels.

## Private server (`--serve`, 127.0.0.1 only)

- `GET /` Private Chat UI (zero external URLs): context meter, automatic history-reset banner, one-click **Continue**, and **Handoff** with **Apply to System & Reset**.
- `GET /v1/models`, `POST /v1/chat/completions` (OpenAI-compatible): `tools` / `tool_choice`, `role: "tool"` messages and assistant `tool_calls`, exact-prefix reuse, system `prefix_snap`, and pre-assistant `turn_snap`.
- `--turn-snap-max-tokens N` sets the turn snapshot limit from 64 to 32768 tokens (default 16384); `--turn-snap-mb` sets the host RAM cap (default 512 MiB). Snapshots preserve `blk.40` MTP KV/indexer and pending hidden states for bit-identical post-restore drafting.
- `GET /health` reports `kv_cache`, `engram_type`, `ple_external`, Engram LRU counters, speculative counters, adaptive flags (`spec_adaptive_ngram`, `spec_cost_adaptive`), and `turn_snap` limits.
- **Inherited-FD control hooks:** `--port 0 --ready-fd N` emits one JSON readiness line on FD `N` after `listen()`; `--auth-token-fd N` enforces constant-time Bearer auth across all routes without placing secrets in `argv`; `POST /api/tokenize` counts tokens without mutating chat state; `POST /api/stop` cancels active generations cleanly.

## Native SwiftUI workbench (`Genkan.app`)

`app/` builds **Genkan** (`build/Genkan.app`, powered by `qwen4-metal`), a self-contained macOS SwiftUI app (Swift 5, zero third-party packages, zero Xcode.app requirement) with a stock-CLT *agari-kamachi* `AppIcon.icns`, bundled `GenkanKamachi` display fonts, live Menu Bar companion, and strict ad-hoc `codesign`:

```sh
make app
make test-app
open "build/Genkan.app"
```

- **Local engine.** The app discovers primary GGUFs separately from external Engram tables. It defaults to NVFP4, adaptive N-gram 6, and zero persistent Engram cache. Changing the context, batch size, KV format, speculation, cache, checkpoint limit or external table restarts the lazy server. Hybrid mode falls back to N-gram when the GGUF has no MTP layer. Live context shows the active mode.
- **Preferences.** The app saves model and table paths, engine settings, theme and sandbox choice in its own preferences domain. Prompts and credentials stay out of preferences.
- **Private supervision:** supervises `qwen4-metal` over numeric `127.0.0.1` with inherited `--auth-token-fd` and `--ready-fd` pipes, defaulting to `--sandbox` verification isolation.
- **Local-to-Frontier 10-Stage Decompiler:** structures engineering briefs locally with Qwen4, scrubs secrets, paths, and identifiers deterministically, runs pairwise same-packet split checks, exports anonymized packets strictly via manual copy/paste (zero outbound network sockets), and validates imported Frontier plans against bound workspace revisions.

## Local autonomous harness (`tools/q4m_agent.py`)

The Python 3.9+ stdlib harness connects only to `127.0.0.1`:

```sh
python3 tools/q4m_agent.py --workspace /path/to/repo \
  --goal "Add tests for foo.py" \
  --sandbox \
  --verify-cmd 'suite=["python3","-m","unittest","discover","-v"]' \
  --final-verify "python3 -m unittest discover -v"
```

- **Descriptor-relative Workspace Broker (`tools/q4m_broker.py`):** traverses paths relative to a held `dir_fd` with `O_NOFOLLOW`, rejecting symlinks, hardlinks, FIFOs, binaries, and `.git/`, tracking per-file revisions, and replacing files atomically.
- **Verified execution and macOS Seatbelt (`--sandbox`):** arbitrary shell execution (`--allow-unsafe-shell`) is off by default; only locally registered `verify_id` commands run with `shell=False`, sanitized environments, bounded streaming output, and process-group cancellation. On macOS, `--sandbox` wraps commands in `/usr/bin/sandbox-exec`, blocking network access, limiting writes to the workspace and temp directory, and denying both reads and writes on selected credential paths (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.config`, Keychains), failing closed if Seatbelt cannot initialize. (`Genkan.app` enables `--sandbox` by default; CLI invocations default to off unless `--sandbox` is passed.)
- **Predictive compaction and control:** counts exact tokens via `/api/tokenize` before each turn, compacts history into controller-owned state under context or snapshot pressure, and supports `--goal-stdin`, `--no-disk-artifacts`, `--events-jsonl`, `--control-fd`, and `--require-approval`.

## Build, test, and arXiv bundle

```sh
make clean && make
make app
make test          # 15 C++ suites (209,562-209,563 assertions), 275 Swift checks, 37 Python tests, check-no-mmap, check-headers
make arxiv         # validates benchmarks/results/* and builds deterministic build/qwen4-metal-arxiv.tar.gz
```

## Technical paper & benchmarks

- Manuscript: [`paper/main.pdf`](paper/main.pdf) and [`paper/README.md`](paper/README.md)
- Reproducible 3-Mac telemetry and provenance: [`benchmarks/README.md`](benchmarks/README.md) and [`benchmarks/results/manifest.json`](benchmarks/results/manifest.json)

## Governance

Built and governed through Calouste 2 BuilderOS (`calgulbenkian/qwen4-metal`, public sibling product repository). No runtime dependency on Calouste 2 in either direction. See [ARCHITECTURE.md](ARCHITECTURE.md) and [AGENTS.md](AGENTS.md).
