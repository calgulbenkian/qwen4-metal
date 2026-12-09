# qwen4-metal Reproducible Benchmark Suite (`benchmarks/`)

Stdlib-only Python 3.9+ benchmark runner (`run_suite.py`) and raw hardware measurement telemetry (`results/`) collected at `main` @ `c16aab2` across three physical Apple Silicon hosts:

1. **Mac Studio M3 Ultra** (60-core GPU, 96 GiB RAM, macOS 26.6.2) — `--profile studio` (16 GiB free-RAM floor; production Ollama untouched)
2. **MacBook Pro M4 Pro** (20-core GPU, 48 GiB RAM, macOS 26.6.2) — `--profile macbook`
3. **MacBook Pro M1 Max** (32-core GPU, 32 GiB RAM, macOS 26.3) — `--profile m1-32gb` (strict 19.5 GiB GPU cap)

## Running

```sh
python3 benchmarks/run_suite.py \
  --binary ./build/qwen4-metal \
  --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf \
  --profile studio \
  --max-ctx 32768 \
  --exp kvram,ctx,ssd,ppl,spec \
  --out benchmarks/results/studio_m3ultra
```

All outputs record numeric telemetry and SHA-256 parity hashes only — never prompt or completion text.
