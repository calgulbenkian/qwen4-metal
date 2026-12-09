# qwen4-metal Technical Paper (`paper/`)

This directory contains the LaTeX source, BibTeX bibliography, figure generation script, and compiled PDF for:

> **Zero-Dependency Local Inference and Co-Designed Autonomous Execution for Hybrid Recurrent-Attention MoE Models on Unified-Memory Apple Silicon**  
> Mike McCormick

## Contents

- `main.tex` — Complete arXiv-ready LaTeX manuscript (two-column preprint format)
- `references.bib` — Verified BibTeX bibliography
- `generate_figures.py` — Deterministic Matplotlib figure generator reading directly from `../benchmarks/results/*.json`
- `figures/` — Vector PDF figures (`fig1_architecture.pdf` through `fig5_agent_turnsnap.pdf`)
- `main.pdf` — Compiled PDF produced via Tectonic

## Reproducing Figures & PDF

```sh
# 1. Regenerate all vector figures from benchmarks/results/
uv run --no-project --with matplotlib --with numpy python3 paper/generate_figures.py

# 2. Compile paper/main.pdf with Tectonic
cd paper && tectonic main.tex
```

## Reproducing Raw Benchmarks

See [`../benchmarks/run_suite.py`](../benchmarks/run_suite.py) and [`../benchmarks/results/`](../benchmarks/results/) for the full 3-Mac hardware measurement suite (Apple M3 Ultra 96 GB, Apple M4 Pro 48 GB, and Apple M1 Max 32 GB) with JSON and CSV telemetry logs.
