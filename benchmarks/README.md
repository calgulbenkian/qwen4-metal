# qwen4-metal Reproducible Benchmark Suite (`benchmarks/`)

Stdlib-only Python 3.9+ benchmark runners (`run_suite.py`, `run_agent_ablation.py`) and verified hardware telemetry (`results/`, indexed by `results/manifest.json`) collected across three physical Apple Silicon hosts after Slices 12A through 12D:

1. **Mac Studio M3 Ultra** (60-core GPU, 96 GiB RAM, macOS 26.6.2): `--profile studio` (locked 16 GiB free-RAM floor; production Ollama undisturbed)
2. **MacBook Pro M4 Pro** (20-core GPU, 48 GiB RAM, macOS 26.6.2): `--profile macbook` (38 GiB GPU cap, 2 GiB free-RAM floor)
3. **MacBook Pro M1 Max** (32-core GPU, 32 GiB RAM, macOS 26.3): `--profile m1-32gb` (strict 19.5 GiB GPU cap, 2 GiB free-RAM floor)

Historical `c16aab2` and `377e035` baselines are archived separately under `results/archive_c16aab2/` so before/after deltas remain reproducible without mixing revisions.

## Exact Reproduction Commands

### Mac Studio M3 Ultra (72 rows)

```sh
python3 benchmarks/run_suite.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf \
  --ple-gguf ~/qwen4-benchmarks/qwen4-obliterated-ple-Q8_0.gguf \
  --mtp-model ~/qwen4-benchmarks/Qwen4-35B-A3B-OBLITERATED-MTP-Q4_K_M.gguf \
  --ppl-file ~/qwen4-benchmarks/wikitext2_test.txt \
  --profile studio \
  --host-label studio-m3ultra \
  --ctx-kv-modes nvfp4,f32 \
  --exp ctx,kvram,longctx,ssd,ppl,longppl,spec \
  --longctx-points 32k,64k,96k,128k \
  --longctx-decode-tokens 32 \
  --longppl-ctxs 4096,8192 \
  --longppl-max-tokens 8192 \
  --repeats 3 \
  --out benchmarks/results/studio_m3ultra
```

### MacBook Pro M4 Pro (38 rows)

```sh
python3 benchmarks/run_suite.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf \
  --profile macbook \
  --host-label macbook-m4pro \
  --exp ctx,kvram,longctx,ssd,spec \
  --longctx-points 32k,64k,96k,128k \
  --longctx-decode-tokens 32 \
  --repeats 3 \
  --out benchmarks/results/macbook_m4pro
```

### MacBook Pro M1 Max (42 main rows + 11 PPL rows)

```sh
python3 benchmarks/run_suite.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-IQ4_XS.gguf \
  --ple-gguf ~/qwen4-benchmarks/qwen4-obliterated-ple-Q8_0.gguf \
  --profile m1-32gb \
  --host-label macbook-m1max \
  --max-ctx 32768 \
  --exp ctx,kvram,longctx,ssd,spec \
  --longctx-points 32k,64k,96k,128k \
  --longctx-decode-tokens 32 \
  --repeats 3 \
  --out benchmarks/results/macbook_m1max

python3 benchmarks/run_suite.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-IQ4_XS.gguf \
  --ple-gguf ~/qwen4-benchmarks/qwen4-obliterated-ple-Q8_0.gguf \
  --ppl-file ~/qwen4-benchmarks/wikitext2_test.txt \
  --profile m1-32gb \
  --host-label macbook-m1max \
  --max-ctx 8192 \
  --exp ppl,longppl \
  --ppl-ctx 2048 \
  --ppl-max-tokens 4096 \
  --longppl-ctxs 4096,8192 \
  --longppl-max-tokens 8192 \
  --out benchmarks/results/macbook_m1max_ppl
```

### Controlled Agent and `turn_snap` Ablation (M3 Ultra and M4 Pro)

```sh
python3 benchmarks/run_agent_ablation.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf \
  --profile <studio|macbook> \
  --host-label <studio-m3ultra|macbook-m4pro> \
  --turns 10 \
  --out benchmarks/results/agent_ablation_<host>.json
```

All outputs record numeric telemetry, provenance hashes, and SHA-256 parity hashes only, never prompt or completion text.
