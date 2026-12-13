# Slice 12E: Benchmark Methodology Remediation, 3-Mac Hardware Re-Measurement, and arXiv Paper Refresh

## 1. Objective

Remediate every methodological, provenance, figure-generation, and manuscript accuracy finding from Track 3 of the holistic audit, collect fresh hardware measurements across all three Apple Silicon hosts (M3 Ultra 96 GiB, M4 Pro 48 GiB, M1 Max 32 GiB) on the post-Slices 12A-12D engine, and refresh `paper/main.tex`, `paper/figures/`, `paper/main.pdf`, and `benchmarks/README.md` with fail-closed metric generation.

## 2. Engine and Harness Changes

- `src/main.mm`:
  - Add `--turn-snap-mb N` (0..4096 MiB, `--serve` only, default 512; 0 disables `turn_snap`) for controlled multi-turn prefix-snapshot ablations.
  - Add `--no-adaptive-ngram` to disable adaptive N-gram AIMD/cost backoff for controlled fixed-vs-adaptive speculative decoding ablations.
- `tools/q4m_agent.py`:
  - Add `--no-fallback-recovery` (default off, recovery enabled) for controlled 2x2 agent ablations.
- `benchmarks/run_suite.py`:
  - Record full provenance: `git_sha`, `git_dirty`, `binary_sha256`, `runner_sha256`, `clang_version`, `macos_version`, `chip`, `gpu_cores`, `ram_gib`.
  - Fix `exp_ssd` to read `gpu_resident_bytes` (asserting positive integer when loaded), record direct `engram_rows_delta` and `engram_bytes_delta`, and spawn servers with `--port 0 --ready-fd` plus continuous background stderr draining.
  - Remove the two-trial cap on `--repeats`; retain every trial (`trial_decode_tps`, median/min/max, `all_trials_identical_sha`).
  - Never hash or assert parity on failed or empty subprocess runs; classify outcomes explicitly as `ok`, `guardrail_refused`, or `failed`.
  - Add `--exp longctx` (populated 32K, 64K, 96K, and 128K contexts with real decoded tokens, `/usr/bin/time -l` peak footprint and RSS, and `vm_stat` availability/compressor/swapout deltas).
  - Add `--exp longppl` (streaming long-window perplexity at 4096 and 8192 tokens across `f32`, `f16`, and `nvfp4`, exercising active QSA top-2048 sparse block selection).
  - Add `ngram_6_fixed` (`--no-adaptive-ngram`) to `exp_spec`.
- `benchmarks/run_agent_ablation.py`:
  - Run a zero-confounder 10-turn fixed-transcript cache isolation benchmark (`--turn-snap-mb 0` vs `512`, verifying bit-exact SHA-256 greedy output equality on every turn).
  - Run a controlled live 2x2 agent cohort (`q4m_agent.py` + `q4m_broker.py`, frozen 2-task plan, stdlib `unittest`, `--temp 0.0`) crossing `turn_snap` (0 vs 512 MiB) and fallback text-call recovery (OFF vs ON).

## 3. Archive Separation and Fail-Closed Paper Pipeline

- Move historical `c16aab2` / `377e035` records to `benchmarks/results/archive_c16aab2/` so fresh post-Slice-12 hardware data lives cleanly in `benchmarks/results/` with a machine-readable `benchmarks/results/manifest.json`.
- Replace `paper/fill_tables.py` with a fail-closed validator and LaTeX macro generator (`paper/generated_metrics.tex`) that asserts exact row counts, valid non-zero `gpu_resident_bytes`, clean `git_dirty == false`, and exact greedy SHA-256 parity across every speculative configuration, failing loudly on any missing or invalid record.
- Fix `paper/generate_figures.py` to remove silent fallback defaults, fix Figure 2 panel labels so each panel accurately names the plotted host, and regenerate all publication figures from verified fresh JSONs.
- Refresh `paper/main.tex` and `paper/main.pdf` in Mike's house writing style (zero em dashes, zero exclamation marks) addressing every accuracy correction from Track 3 (exact speculative ranges, NVFP4-style terminology, rollback verification-cache RAM disclosure, O(1)-in-context qualification, narrow greedy equivalence wording, real populated long-context capacity table, streaming long-window sparse-selection PPL, before-vs-after Slice 12 optimization deltas, controlled agent ablation, broker execution boundary, and native SwiftUI workbench summary).

## 4. Verification and Guardrails

- Preserve Studio's 16 GiB free-RAM guardrail (`--profile studio`) and never disturb Studio's production Ollama service.
- Maintain zero warnings under `-Wall -Wextra -Werror`, zero `mmap`, zero external runtime dependencies, and green `make clean && make && make app && make test` locally and on `macos-15` CI.
- Pass independent cross-family audit (`grok-4.7` `xhigh`) returning CLEAN before merging.
