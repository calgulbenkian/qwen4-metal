# AGENTS.md — qwen4-metal

Operating manual for Calouste 2 builders and cross-family reviewers working in `qwen4-metal`.

## Rules

1. **Zero external dependencies (stock Apple Command Line Tools only).**
   - Core inference engine (`src/`, `build/qwen4-metal`): pure C++20 / Objective-C++ / Metal only, compiled with `/usr/bin/clang++` alone (no `llama.cpp`, no GGML, no MLX, no `cmake`, no `xcrun metal` CLI, no third-party C++ packages). Link only Apple system frameworks (`Metal`, `Foundation`) and stdlib; compile `.metal` shaders at runtime via `-[MTLDevice newLibraryWithSource:options:error:]`.
   - Local workspace broker and agent harness (`tools/`): Python 3 standard library only.
   - Standalone native macOS workbench (`app/`, `build/Qwen4 Metal.app`): pure Swift 5 compiled with stock `/usr/bin/swiftc -swift-version 5` linking only Apple system frameworks (`SwiftUI`, `AppKit`, `Foundation`, `Security`), with no Xcode project requirement or SwiftPM packages.
2. **Command Line Tools compatibility.** Everything builds and tests cleanly via `make` and `make test` using only stock Apple CLT (`/usr/bin/clang++`, `/usr/bin/swiftc`, `/usr/bin/python3`).
3. **Architecture contract.** `ARCHITECTURE.md` is law for all `qwen4exp` math, tensor names, and memory rules. Never silently approximate or skip a norm, scaling factor, dilation, or residual term.
4. **Zero-RAM Engram invariant.** `per_layer_token_embd.weight` must be read through `fcntl(fd, F_NOCACHE, 1)` + `pread()` and never `mmap`-ed into page cache or pinned in RAM/VRAM.
5. **No secrets, no weights in git.** Never commit `.gguf`, `.bin`, model downloads, tokens, or personal prompts.
6. **Verification bar.** Before reporting done, run `make clean && make && make test`. Every Metal kernel must have a CPU FP64/FP32 numerical parity unit test (`max_abs_err <= 1e-3`).
7. **Cross-family review.** All changes land via `feature/*` branch PRs with green CI and cross-family adversarial review per Calouste 2 governance.
