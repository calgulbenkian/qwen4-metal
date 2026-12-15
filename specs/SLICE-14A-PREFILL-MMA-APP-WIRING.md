# Slice 14A: Profile-Guided Prefill MMA Acceleration, Native App Feature Wiring, and Fidelity Probe

**Target repository:** `/Users/caloustemain/qwen4-metal` (`main` base `909a3dd`)  
**Branch:** `feature/s14a-prefill-mma-app-wiring`  
**Hard constraints:** Zero external runtime dependencies, zero `mmap` (`make check-no-mmap`), pure C++ headers (`make check-headers`), zero compiler warnings under `-Wall -Wextra -Werror`, stock CLT SwiftUI build (`make app`, `make test-app`), Studio Ollama (`127.0.0.1:11434`) untouched, and 32 GiB M1 Max strictly under `19.5 GiB` GPU cap.

---

## 1. Profile-Guided Prefill Acceleration

### 1.1 Background and Motivation
At `909a3dd`, controlled 3-Mac comparisons against upstream `llama.cpp` (`f5b4584`, Metal FP16 KV) show `qwen4-metal` trailing prefill throughput by `2.46x` (M3 Ultra: `525.8` vs `1,292.6 tok/s`), `2.55x` (M4 Pro: `230.2` vs `587.0 tok/s`), and `4.28x` (M1 Max: `101.0` vs `432.5 tok/s`) at 128K context, and up to `9.31x` at 461 tokens.

Baseline probe on M3 Ultra (`Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf`, 3,600-token prefill, `nvfp4`):
- `--ubatch 256`: `426.25 tok/s` (`8.446 s`)
- `--ubatch 512`: `603.03 tok/s` (`5.970 s`, `+41.5%` immediately, identical `21029.8 MB` resident GPU memory)
- `--ubatch 1024`: `616.75 tok/s` (`5.837 s`)

### 1.2 Required Measurement First
Before committing kernel designs, instrument a temporary timing breakdown (or microbenchmark via `tests/test_slice14a.mm`) of a 3,600-token prefill (`--ubatch 512`, `i1-Q4_K_M`) on M3 Ultra covering:
1. Grouped MoE `gate_up` and `down` (`mul_mm_id_grp_*`),
2. `kernel_moe_group_pairs` overhead,
3. Dense `mul_mm_sg_*` projections (GDN `qkv_gate` / `out`, QSA `q/k/v/o`, shared FFN, router),
4. GDN recurrence (`kernel_gdn_recurrence_dk128`, 30 layers),
5. QSA attention + indexer (`kernel_qsa_attn_*`, `kernel_index_score_*`, 10 layers),
6. PLE / Hyper-Connections / norms / Engram gather.

Record the before/after breakdown in the commit message and PR summary.

### 1.3 Primary Kernel Target: `simdgroup_float8x8` MMA Grouped MoE (`mul_mm_id_sg_*`)
- `mul_mm_id_grp_<fmt>` currently runs scalar `rows_dot_indexed<FMT, MM_NR=2, MOE_GRP_TT=8>` without Apple Silicon hardware `simdgroup_float8x8` MMA.
- Implement `kernel_mul_mm_id_sg<FMT>` (host name `mul_mm_id_sg_<sfx>`) for all 8 `metal_mm_sg_supported(type)` formats (`f32`, `f16`, `bf16`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `iq4_xs`).
- Register all new pipelines in a dedicated `metal_s14a_kernel_names()` list in `src/metal_shaders.hpp` / `src/metal_shaders.cpp` so all pinned Slice 2 through Slice 13A kernel lists remain unchanged.
- Mirror `kernel_mul_mm_sg`'s verified `unit_w<FMT>` / `unit_x<FMT>` dequantization into threadgroup memory (`sm_w`, `sm_x`) and hierarchical FP32 MMA accumulation so outputs match FP64 references within `<= 1e-4` (matching Slice 9 `mul_mm_sg` tolerance).
- Support both `broadcast_x = 1` (`gate_up` / `gate` / `up`: gather `x` via `pair / k`) and `broadcast_x = 0` (`down`: gather `x` via `pair`), scatter outputs cleanly to `y[pair[t] * out_dim + row]`, and preserve exact `NAN` output when `tile.expert >= n_expert`.
- Benchmark tile sizes (`BN = 16` vs `BN = 32`, `BM = 32` vs `BM = 64`, `kMoeGroupMinT`, and small-tile scalar fallback threshold if sparse tiles with `tile.count <= 4` run faster in scalar `mul_mm_id_grp` or hybrid tile routing) on M3 Ultra and pick the measured winner.
- Keep scalar `mul_mm_id_grp_<fmt>` fallback for unsupported MMA formats (`q4_0`, `q5_0`, `iq4_nl`) or `in_dim < kMetalSgMinK` or `in_dim % 32 != 0`.

### 1.4 Secondary Profile-Guided Prefill Optimizations
Attack the #2 and #3 measured bottlenecks from §1.2 only where measurements on M3 Ultra show clear net gains without violating parity or memory caps:
- **`kernel_moe_group_pairs`:** Replace the `O(experts * n)` inner scan when `T >= 256` if profiling shows measurable grouping latency (keep deterministic input-order pairing within each expert bucket).
- **Dense `mul_mm_sg`:** Optimize inner-loop throughput / tile geometry (`BM=64, BN=32` or reduced barrier/flush overhead while preserving FP32 accuracy `<= 1e-4` and chunk-invariance so prefill chunks match bit-for-bit across chunk sizes).
- **GDN / QSA prefill hotspots:** Optimize only if §1.2 profiling shows GDN recurrence or QSA prefill taking >= 10% of prefill wall time; preserve exact GDN state and QSA parity.
- **Profile `max_ubatch` defaults (`src/profiles.cpp`):**
  - Raise `studio` and `macbook` default `max_ubatch` from `256` to `512` if pre-load working-set admission (`test_slice12b`) and 128K memory footprints stay well within guardrails (confirm arena scratch sizing in `estimate()` matches actual allocations with zero under-count!).
  - Keep `m1-32gb` default `max_ubatch` at `128` (or `256` ONLY if 128K `nvfp4` working set stays strictly under `19.5 GiB` with margin; do NOT regress the M1 Max `19.5 GiB` cap).
- **No decode regression:** Single-token `T = 1` decode path (`mul_mv*`, `pair_mv_*`) must not regress.

### 1.5 Cross-Platform Header Portability
- Inspect all pure C++ headers checked by `make check-headers` for any `size_t` / `uint64_t` overload or format ambiguity on 64-bit Linux (`unsigned long` vs `unsigned long long`), and fix cleanly if found without changing macOS behavior.

---

## 2. Native App Feature Wiring (`Qwen4 Metal.app`)

The third-party audit noted that `app/Sources/EngineSupervisor.swift` currently omits speculative decoding, KV default (`nvfp4`), Engram LRU cache, `turn_snap` token cap, and external `--ple-gguf`, leaving headline features CLI-only.

### 2.1 `EngineConfiguration` (`app/Sources/EngineSupervisor.swift`)
Extend `EngineConfiguration` with:
- `kvCache: String? = "nvfp4"` (default to `"nvfp4"` so MacBook M4 48 GiB and M1 Max 32 GiB users get 6.73x smaller KV cache automatically; passing `--kv-cache <value>` when non-nil).
- `specNgram: Int = 6` (range `0...16`; emit `--spec-ngram K` when `K > 0`; adaptive backoff stays on by default in the server so code edits get 1.5x to 2.0x while open prose stays ~1x).
- `specMtp: Int = 0` (range `0...8`; emit `--spec-mtp K` when `K > 0`).
- `engramCacheMB: Int = 0` (clamped/validated `0...4096`; emit `--engram-cache-mb N` when `N > 0`; default `0` preserves zero-RAM Engram).
- `turnSnapMaxTokens: Int? = nil` (optional override `64...32768`; emit `--turn-snap-max-tokens N` when non-nil).
- `pleGguf: String? = nil` (canonical regular `.gguf` file validated via `ModelDiscovery.canonicalPleModel`; emit `--ple-gguf <path>` when non-nil).
- `ubatch: Int? = nil` (optional override; emit `--ubatch N` when non-nil).

Keep Studio `min_free_gb >= 16` guardrail strictly enforced.

### 2.2 Persistence (`app/Sources/ModelDiscovery.swift`)
- Add `ModelDiscovery.canonicalPleModel(_ path: String) -> String?` (canonical regular `.gguf` file; unlike `canonicalModel`, explicitly permits `ple-` / `-ple-` / `_ple_` filenames!).
- Extend `AppPreferences` (reading only our domain `saved`, never global defaults) with persisted properties:
  - `kvCache: String` (default `"nvfp4"`, valid set `{"nvfp4", "f16", "f32"}`)
  - `specNgram: Int` (default `6`, clamped `0...16`)
  - `specMtp: Int` (default `0`, clamped `0...8`)
  - `engramCacheMB: Int` (default `0`, valid preset / clamped `0...4096`)
  - `turnSnapMaxTokens: Int?` (optional, valid `64...32768`)
  - `maxContext: Int?` (optional, valid `4096...131072`)
  - `pleGgufPath: String?` (validated via `ModelDiscovery.canonicalPleModel`)

### 2.3 Inspector UI (`app/Sources/WorkbenchView.swift` & `app/Sources/Workbench.swift`)
Wire preferences cleanly into `Workbench.init` and restart the engine when changed (disabled while `model.locked`). Add compact, readable controls under `Section("Local engine")`:
- **KV cache:** `4-bit NVFP4` (`nvfp4`, default), `FP16` (`f16`), `FP32` (`f32`)
- **Context window:** `Profile default`, `32K`, `64K`, `128K`
- **Speculative decode:** `Off` (`0`), `Adaptive N-gram (6)` (default), `Hybrid N-gram 6 + MTP 2` (clearly labeled as requiring an MTP GGUF or falling back cleanly; verify server behavior if `--spec-mtp 2` is passed on a non-MTP GGUF and handle gracefully if needed!)
- **Engram SSD cache:** `0 MiB (Zero-RAM)`, `64 MiB`, `256 MiB`
- **Turn checkpoint cap:** `Default (16K)`, `8K`, `32K`
- **External Engram GGUF:** compact row showing current basename (or `Model built-in`) with `Choose…` and `Clear` buttons.
- Under `Section("Live context")`: display active speculative mode (`spec_ngram` / `spec_mtp` / `spec_adaptive_ngram` from `/health` if present, or add them to `HealthSnapshot` since `src/server.cpp` already emits them!).

---

## 3. Zero-Disk Full-Model Fidelity Inspection Hook (`--dump-next-logits`)

To support independent full-model logit comparison against `llama.cpp` on the exact same GGUF and prompt (Track 1 / Slice 14B) without breaking `qwen4-metal`'s "nothing written to disk" guarantee:
- Add CLI flag `--dump-next-logits K` (`K` in `1..256`, default `0` = off; requires `--prompt`; if `--max-tokens` is `0`, stops right after prefill and dumping logits).
- Emits one compact JSON line to **stdout** immediately after prefilling the prompt (computed from the exact FP32 next-token logits):
  - `n_prompt`: prompt token count,
  - `vocab`: vocabulary size,
  - `top_k`: array of `K` objects `{"id": <int>, "logit": <float>, "prob": <float>}` sorted descending by logit (deterministic tie-break by smaller token id),
  - `probe_ids` / `probe_logits`: deterministic stride sample of 64 vocab indices (`0, step, 2*step, ...`) with exact FP32 logits so an external comparator can compute full-vocabulary logit correlation/RMSE as well as top-K KL divergence and top-1/top-5 agreement,
  - `logit_l2`, `logit_mean`, `logit_min`, `logit_max`, `logsumexp`, `entropy`.
- Reject invalid values (`K < 0`, `K > 256`, or `--dump-next-logits` combined with `--serve` / `--chat` / `--ppl`) with clear stderr error and non-zero exit.

---

## 4. Verification Requirements
1. **New C++ suite (`tests/test_slice14a.mm`, wired into `Makefile` `test` target):**
   - Numerical parity of `mul_mm_id_sg_<fmt>` vs FP64 CPU reference across all 8 MMA formats (`f32, f16, bf16, q8_0, q4_k, q5_k, q6_k, iq4_xs`), covering `broadcast_x` true/false, non-multiple `T`, skewed hot experts, empty experts, and out-of-range expert `NAN` handling.
   - Any modified dense `mul_mm_sg` or `kernel_moe_group_pairs` verified bit-exact / within `<= 1e-4` against FP64 reference and chunk-size invariant.
   - `--dump-next-logits` CLI test (valid JSON, exact top-K ordering, `prob` sum sanity, invalid-flag rejection, zero disk writes).
   - Optional `Q4M_BENCH_PREFILL=1` microbenchmark reporting grouped MoE MMA vs scalar speedup on `Q4_K`, `Q6_K`, and `IQ4_XS`.
2. **Existing suites:** `make clean && make && make test` (including `test_slice12b` working-set admission, `test_slice13a`, `test-app`, Python tests, `check-no-mmap`, `check-headers`) must pass with zero compiler warnings.
3. **Real 56.8B hardware sanity check on Studio M3 Ultra (`Q4_K_M`, Ollama untouched):**
   - Measure 3,600-token prefill + 28.7K-token prefill before vs after Slice 14A, verify `decode` speed did not regress, verify greedy output parity on a real prompt, and verify `--dump-next-logits 16 --max-tokens 0` emits valid JSON cleanly.
