# qwen4-metal Reproducible Benchmark Suite (`benchmarks/`)

Stdlib-only Python 3.9+ benchmark runners (`run_suite.py`, `run_llamacpp_compare.py`, `run_fidelity_check.py`, `run_agent_ablation.py`, `run_repo_tasks.py`) and verified hardware telemetry (`results/`, indexed by `results/manifest.json`) collected across three physical Apple Silicon hosts on the Slice 14A engine binary (`0508aab`, with staged Slice 14B benchmark runners verified byte-for-byte via `runner_sha256` and uniform per-host `binary_sha256` in `results/manifest.json`: 226 core suite rows + 42 NIAH rows + 48 quantized-KV `llama.cpp` comparison rows + 3 full-model fidelity audits + 2 matched 3-task autonomous repo cohorts + 3 controlled agent ablations including the `--ubatch 64` determinism control):

1. **Mac Studio M3 Ultra** (60-core GPU, 96 GiB RAM, macOS 26.6.2): `--profile studio` (locked 16 GiB free-RAM floor, `ub=512`; production Ollama undisturbed)
2. **MacBook Pro M4 Pro** (20-core GPU, 48 GiB RAM, macOS 26.6.2): `--profile macbook` (38 GiB GPU cap, 2 GiB free-RAM floor, `ub=512`)
3. **MacBook Pro M1 Max** (32-core GPU, 32 GiB RAM, macOS 26.3): `--profile m1-32gb` (strict 19.5 GiB GPU cap, 2 GiB free-RAM floor, `ub=128`)

Historical `c16aab2` and `377e035` baselines are archived separately under `results/archive_c16aab2/` so before/after deltas remain reproducible without mixing revisions. Per-host `make test` logs (15 C++ suites / 209,562-209,563 assertions, 229 Swift checks, 37 Python tests) are archived in `results/test_logs/`.

## Exact Reproduction Commands

### Mac Studio M3 Ultra (105 suite rows + 24 NIAH rows)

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
  --spec-extra-code \
  --longctx-points 32k,64k,96k,128k \
  --longctx-decode-tokens 32 \
  --longppl-ctxs 4096,8192 \
  --longppl-max-tokens 8192 \
  --repeats 3 \
  --out benchmarks/results/studio_m3ultra

python3 benchmarks/run_suite.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf \
  --profile studio \
  --host-label studio-m3ultra \
  --exp niah \
  --niah-points 16k,32k,64k,128k \
  --niah-depths 10,50,90 \
  --niah-kv-modes nvfp4,f16 \
  --out benchmarks/results/studio_m3ultra_niah
```

### MacBook Pro M4 Pro (53 suite rows + 9 NIAH rows)

```sh
python3 benchmarks/run_suite.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf \
  --profile macbook \
  --host-label macbook-m4pro \
  --exp ctx,kvram,longctx,ssd,spec \
  --spec-extra-code \
  --longctx-points 32k,64k,96k,128k \
  --longctx-decode-tokens 32 \
  --repeats 3 \
  --out benchmarks/results/macbook_m4pro

python3 benchmarks/run_suite.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf \
  --profile macbook \
  --host-label macbook-m4pro \
  --exp niah \
  --niah-points 32k,64k,128k \
  --niah-depths 10,50,90 \
  --niah-kv-modes nvfp4 \
  --out benchmarks/results/macbook_m4pro_niah
```

### MacBook Pro M1 Max (57 main rows + 11 PPL rows + 9 NIAH rows)

```sh
python3 benchmarks/run_suite.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-IQ4_XS.gguf \
  --ple-gguf ~/qwen4-benchmarks/qwen4-obliterated-ple-Q8_0.gguf \
  --profile m1-32gb \
  --host-label macbook-m1max \
  --max-ctx 32768 \
  --exp ctx,kvram,longctx,ssd,spec \
  --spec-extra-code \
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

python3 benchmarks/run_suite.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-IQ4_XS.gguf \
  --profile m1-32gb \
  --host-label macbook-m1max \
  --exp niah \
  --niah-points 32k,64k,128k \
  --niah-depths 10,50,90 \
  --niah-kv-modes nvfp4 \
  --out benchmarks/results/macbook_m1max_niah
```

### Controlled Quantized-KV Comparison vs Upstream `llama.cpp` (48 rows across 3 Macs)

Build upstream `llama.cpp` (`f5b4584`) in a scratch directory outside this repository (`-DBUILD_SHARED_LIBS=OFF -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF`), then invoke `run_llamacpp_compare.py` (add `--include-no-mmap` on Studio):

```sh
python3 benchmarks/run_llamacpp_compare.py \
  --q4m-bin ./build/qwen4-metal \
  --llama-bin /path/to/scratch/llama-completion \
  --llama-git-sha f5b4584 \
  --model <gguf> \
  --profile <studio|macbook|m1-32gb> \
  --host-label <studio-m3ultra|macbook-m4pro|macbook-m1max> \
  --points short,30k,128k \
  --llama-kv-modes f16,q8_0,q4_0 \
  --out benchmarks/results/llamacpp_comparison_<host>.json
```

### Independent Full-Model Fidelity Audit vs `llama.cpp` (All 3 Macs)

```sh
python3 benchmarks/run_fidelity_check.py \
  --q4m-bin ./build/qwen4-metal \
  --llama-server /path/to/scratch/llama-server \
  --llama-perplexity /path/to/scratch/llama-perplexity \
  --llama-git-sha f5b4584 \
  --model <gguf> \
  --ppl-file ~/qwen4-benchmarks/wikitext2_test.txt \
  --profile <studio|macbook|m1-32gb> \
  --host-label <studio-m3ultra|macbook-m4pro|macbook-m1max> \
  --ppl-chunks 8 \
  --out benchmarks/results/fidelity_<host>.json
```

### Matched Single-Slot 512 MiB Autonomous Repo Tasks & `turn_snap` Ablation (M3 Ultra and M4 Pro)

```sh
python3 benchmarks/run_repo_tasks.py \
  --q4m-bin ./build/qwen4-metal \
  --llama-server /path/to/scratch/llama-server \
  --llama-chat-template /path/to/scratch/models/templates/Qwen4-35B-A3B.jinja \
  --llama-git-sha f5b4584 \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf \
  --profile <studio|macbook> \
  --host-label <studio-m3ultra|macbook-m4pro> \
  --out benchmarks/results/repo_tasks_<host>.json

python3 benchmarks/run_agent_ablation.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf \
  --profile <studio|macbook> \
  --host-label <studio-m3ultra|macbook-m4pro> \
  --turns 10 \
  --out benchmarks/results/agent_ablation_<host>.json

python3 benchmarks/run_agent_ablation.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf \
  --profile studio \
  --host-label studio-m3ultra \
  --turns 10 \
  --ubatch 64 \
  --skip-live \
  --out benchmarks/results/agent_ablation_studio_ub64.json
```

All outputs record numeric telemetry, provenance hashes, and SHA-256 parity hashes only, never user prompts or free-form completions (NIAH rows record synthetic expected passkeys and guardrail refusal diagnostics).
