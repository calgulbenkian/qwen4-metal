# qwen4-metal Technical Paper (`paper/`)

This directory contains the LaTeX source, fail-closed metric validator, BibTeX bibliography, figure generator, and compiled PDF for:

> **Zero-Dependency Local Inference and Autonomous Execution for Hybrid Recurrent-Attention MoE Models on Unified-Memory Apple Silicon**  
> Mike McCormick

## Contents

- `main.tex`: arXiv-ready LaTeX manuscript (two-column preprint format; injects all benchmark values via `generated_metrics.tex`)
- `fill_tables.py`: fail-closed validator that checks provenance, row cardinality, non-zero `gpu_resident_bytes`, and SHA-256 greedy parity across `../benchmarks/results/*.json`, generating `generated_metrics.tex` and `../benchmarks/results/manifest.json`
- `generated_metrics.tex`: auto-generated compile-time checked metric macros (`\qval{...}`)
- `references.bib`: verified BibTeX bibliography
- `generate_figures.py`: fail-closed Matplotlib figure generator reading from `../benchmarks/results/*.json`
- `figures/`: vector PDF figures (`fig1_architecture.pdf` through `fig5_agent_turnsnap.pdf`)
- `main.pdf`: compiled PDF built with Tectonic

## Reproducing Metrics, Figures, and PDF

```sh
# 1. Validate benchmark artifacts and regenerate generated_metrics.tex + manifest.json
python3 paper/fill_tables.py

# 2. Regenerate all vector figures from verified benchmarks/results/*.json
uv run --no-project --with matplotlib --with numpy python3 paper/generate_figures.py

# 3. Compile paper/main.pdf with Tectonic
tectonic paper/main.tex
```

## Reproducing Raw Benchmarks

See [`../benchmarks/README.md`](../benchmarks/README.md) and [`../benchmarks/results/manifest.json`](../benchmarks/results/manifest.json) for exact per-host CLI commands across Apple M3 Ultra (96 GiB), M4 Pro (48 GiB), and M1 Max (32 GiB). Historical `c16aab2` and `377e035` records are preserved separately in [`../benchmarks/results/archive_c16aab2/`](../benchmarks/results/archive_c16aab2/).
