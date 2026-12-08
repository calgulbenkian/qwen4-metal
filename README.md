# qwen4-metal

Single-model, zero-dependency **C++20 / Objective-C++ + Metal** inference engine built from scratch for **`Qwen4-35B-A3B`** (`qwen4exp` architecture) — specifically targeting [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) (and compatible with any `qwen4exp` GGUF, including `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` and stock `Qwen/Qwen4-35B-A3B`).

No `llama.cpp`. No MLX. No Python. No Xcode CLI required — builds with stock macOS Command Line Tools (`clang++`) and compiles `.metal` shaders at runtime via Apple's public Metal API (runs cleanly on macOS Tahoe 26.3+ with no OS pinning required).

## Why a single-model engine?

`Qwen4-35B-A3B` packs ~56.8B parameters across five specialized blocks:
- **4-stream Hyper-Connections** (`hc_count = 4`, `hc_lowrank = 256`) wrapping all 40 layers
- **20.5B Engram / Per-Layer N-Gram Embedding table** at Layer 2 — streamed straight from internal NVMe via `pread()` + `F_NOCACHE` (**0 MB RAM**, zero macOS page-cache bloat)
- **30× Gated DeltaNet** linear-attention layers (`[128×128]` FP32 recurrent state × 32 V-heads; flat memory up to 1M context)
- **10× Qwen Sparse Attention (QSA)** layers (16 Q / 2 KV heads, `head_dim = 256`, M-RoPE `partial_rotary = 0.25`, block-4 pooled indexer `budget = 2048`)
- **40× 256-expert MoE blocks** (top-8 routed + 1 shared expert, `intermediate = 512`)

Hard-coding this exact graph in C++20 + fused Metal shaders gives us:
1. **Strict flat RAM ceilings** with `F_NOCACHE` direct-NVMe Engram streaming (critical for 32 GB Apple Silicon hosts sharing RAM with other workloads).
2. **Fused Metal kernels** for Hyper-Connections, Gated DeltaNet, and top-8 MoE dequant+SwiGLU.
3. **Standalone private surface** bound to `127.0.0.1` only — zero outbound network, zero telemetry, zero vendor accounts.

## Host targets & recommended quants

| Host | Spec | Recommended GGUF | Resident RAM (Engram on NVMe) | Notes |
|---|---|---|---|---|
| **MacBook Pro (M4 Pro)** | 48 GB RAM, ~273 GB/s | `OBLITERATED.i1-Q4_K_M` (36.0 GB) or `i1-IQ4_XS` (31.0 GB) | ~19.5–22 GB | Independent offline private surface |
| **MacBook Pro (2021 M1 Max)** | 32 GB RAM, 400 GB/s, 4 TB NVMe | `OBLITERATED.i1-IQ4_XS` (31.0 GB) | ~19.5 GB | Coexists with Switchboard, Meet Chrome, CI |
| **Mac Studio (M3 Ultra)** | 96 GB RAM, 800 GB/s | `OBLITERATED.i1-Q4_K_M` (36.0 GB) | ~22 GB (auto-unload 2m) | Studio production guardrails: never touches Ollama; yields to resident Ollama private jobs |

## Build & test

```sh
make
make test
```

## Governance

Built and governed through Calouste 2 BuilderOS (`calgulbenkian/qwen4-metal`, private sibling product repository). No runtime dependency on Calouste 2 in either direction. See [ARCHITECTURE.md](ARCHITECTURE.md) and [AGENTS.md](AGENTS.md).
