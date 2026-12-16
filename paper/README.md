# qwen4-metal Technical Paper (`paper/`)

This directory contains the LaTeX source, fail-closed metric validator, BibTeX bibliography, figure generator, arXiv source bundler, and compiled PDF for:

> **Zero-Dependency Local Inference and Autonomous Execution for Hybrid Recurrent-Attention MoE Models on Unified-Memory Apple Silicon**  
> Mike McCormick

## Contents

- `main.tex`: arXiv-ready LaTeX manuscript (two-column preprint format; injects evaluation table and headline metrics via `generated_metrics.tex`)
- `fill_tables.py`: fail-closed validator that checks engine and runner SHA-256 provenance, row cardinality, non-zero `gpu_resident_bytes`, NIAH recall, quantized-KV `llama.cpp` comparisons, exact matched strided full-model fidelity parity, sandboxed autonomous repo tasks with immutable reference tests, and SHA-256 parity across `../benchmarks/results/*.json`, generating `generated_metrics.tex` (1,692 macros) and `../benchmarks/results/manifest.json`
- `generated_metrics.tex`: auto-generated compile-time checked metric macros (`\qval{...}`)
- `references.bib`: verified BibTeX bibliography
- `generate_figures.py`: fail-closed Matplotlib figure generator reading from `../benchmarks/results/*.json` (writes vector PDFs by default; pass `--png` for preview PNGs)
- `figures/`: vector PDF figures (`fig1_architecture.pdf` through `fig6_niah_llamacpp.pdf`)
- `build_arxiv_bundle.py`: fail-closed arXiv source tarball builder (`make arxiv`) that runs `fill_tables.py`, checks a `pdflatex`-incompatible package denylist plus `[T1]{fontenc}`, `[utf8]{inputenc}`, and zero em dashes or exclamation marks in `main.tex`, compiles with Tectonic and checks the build log for zero overfull boxes and extracted PDF text for zero unresolved reference markers or em dashes, packages `main.bbl`, and writes deterministic `../build/qwen4-metal-arxiv.tar.gz`
- `main.pdf`: compiled PDF built with Tectonic

## Reproducing Metrics, Figures, PDF, and arXiv Tarball

```sh
# 1. Validate benchmark artifacts and regenerate generated_metrics.tex + manifest.json
python3 paper/fill_tables.py

# 2. Regenerate all vector PDF figures from verified benchmarks/results/*.json
uv run --no-project --with matplotlib --with numpy python3 paper/generate_figures.py

# 3. Compile paper/main.pdf with Tectonic
tectonic paper/main.tex

# 4. Build and verify deterministic arXiv upload tarball (build/qwen4-metal-arxiv.tar.gz)
make arxiv
```

## Reproducing Raw Benchmarks

See [`../benchmarks/README.md`](../benchmarks/README.md) and [`../benchmarks/results/manifest.json`](../benchmarks/results/manifest.json) for exact per-host CLI commands across Apple M3 Ultra (96 GiB), M4 Pro (48 GiB), and M1 Max (32 GiB). Historical `c16aab2` and `377e035` records are preserved separately in [`../benchmarks/results/archive_c16aab2/`](../benchmarks/results/archive_c16aab2/).
