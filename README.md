<h1 align="center">Splash · Qwen4 35B A3B on Apple&nbsp;Silicon</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="Apple M4 &amp; M5 · 16–32 GB · 120–153.6 GB/s | Qwen4 35B A3B | Metal 4 · Adaptive DFlash-2 · Vision">
</p>

<p align="center">
  Metal 4-optimized fork of <strong>Splash</strong> for <strong>Qwen4 35B A3B</strong> on <strong>Apple Silicon</strong> (<strong>Apple10 M5 32 GB</strong> &amp; <strong>Apple9 M4 16 GB</strong>), featuring <strong>zero-latency hybrid speculative decoding</strong> (<code>DFlash-2 auto/all</code> + <strong>32-row solo SSD-streaming <code>CopySuffix</code></strong> chained <code>2&times;16</code> GDN + rename-aware look-ahead), <strong>disposable <code>-256</code>-token tail checkpoints</strong> (<strong>9.6&times; faster</strong> edited-tail Turn-2 TTFT with <strong>-92.4% re-prefill</strong>), <strong>Apple9 <code>0-ULP</code> integer XOR grid unpack</strong> (<code>0</code> extra threadgroup bytes), <strong><code>EngineBudget</code> reply-capture borrowing</strong>, and <strong>Apple10 NAX</strong> <code>IQ4_XS</code> scale staging at <code>&le;16 KiB</code> threadgroup memory. Qualified live via interleaved <code>A-B-B-A</code> on both a fanless <strong>32 GB MacBook Air M5</strong> (<strong>259.2 tok/s</strong> / <strong>288.6 peak</strong> 32-row SSD edit-copy <strong>+41.4%</strong>, <strong>0.258 s</strong> trimmed-tail Turn-2 <strong>9.6&times;</strong>, <strong>255.2 tok/s</strong> IQ4 rename, <strong>142.8 tok/s</strong> C=2, <strong>49.7 tok/s</strong> 64K <strong>+10.9%</strong>, Vision <strong>0.25–0.37 s PASS</strong>) and a base <strong>16 GB Mac mini M4</strong> (<strong>10 GiB cap</strong>: <strong>153.0 tok/s</strong> peak 32-row edit-copy, <strong>89.6 tok/s</strong> rename <strong>+47.8%</strong>, <strong>54.4 tok/s</strong> code <strong>+30.6%</strong>, <strong>489.2 / 44.3 tok/s</strong> 100K PP/TG <strong>+15.2%</strong>, <strong>0.0 MiB swap</strong>).
</p>

<p align="center">
  <a href="#zero-latency-hybrid-speculative-decoding">Hybrid Speculation</a> · <a href="#benchmarks-apple-m5-32-gb-1536-gbs">M5 32 GB</a> · <a href="#benchmarks-apple-m4-16-gb-120-gbs">M4 16 GB</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 23K/100K: 1,232 tok/s · Decode (1 user): 122.7 tok/s · Decode (2 users): 142.8 tok/s · Long Context: 49.7 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks_m5.svg" alt="Decode Throughput on Base Apple M5 32 GB (153.6 GB/s Only)" width="100%"></p>

---

## Hardware & Memory Envelope Disclosure

> **Every benchmark below was measured live via interleaved `A-B-B-A` on exact `v1.6.0` binaries against `v1.5.0` and Upstream Splash 1.9.3 on unmodified retail Apple Silicon Macs (zero clock/power overrides, Vision ON, read-only native GGUF weights):**
> - **Apple M5 32 GB (`Apple10`, fanless MacBook Air M5, 10-core NAX GPU, 153.6 GB/s, macOS 26.6.1):** Stock passive thermal envelope. Resident profiles: `UD-IQ4_XS` (`--max-memory 24G --max-context 131072 --activations bf16 --kv-format int8 --state-format fp32`, `100%` routed experts in RAM = `16,641 MiB`, PLE streamed from SSD, Vision `mmproj-BF16` active) and `UD-IQ3_XXS` Dynamic v3.5 (`--max-memory 22G --max-concurrent-requests 2`, `100%` resident experts). SSD-streaming profile: `UD-IQ4_XS` at `--max-memory 14G` (`0.0 MiB` swap growth across all rounds).
> - **Apple M4 16 GB (`Apple9`, Mac mini M4, 10-core GPU, 120 GB/s, macOS 26.5.2):** Stock thermal profile, strictly bounded to `--max-memory 10G --max-context 102400 --kv-format nvfp4 --state-format bf16`, `UD-IQ2_XXS` + `incoai/Qwen4-35B-A3B-DFlash2` + active Vision, **`0.0 MiB` swap delta** across the full 21-minute ABBA + 100K + `EXACT_512` run. Higher-bandwidth Macs (M4/M5 Pro, Max) scale proportionally higher and are excluded from same-silicon charts.
> - **Parity & verification:** **`0/3,072` token diffs** on M5 vs `v1.5.0` and Upstream Splash 1.9.3 (`--verify-rows all`), **`0/2,560` token diffs** on M4 vs `v1.5.0` (end-to-end `0-ULP` proof of Apple9 XOR grid unpack), **`0/512` diffs** vs true `--no-draft` AR on `det_seq` on both M4 and M5, **2,057 kernels / 64 `.air` files** verified `<= 16 KiB` threadgroup memory (`0` faults), `engine` (**608/608 PASS**), `runtime-resources` (**PASS on both Apple9 M4 & Apple10 M5 — 0 pipelines compiled while serving**), `gdn-decode` (`chainOfTwoBlocks` exact-buffer `rows=16..32` boundary **PASS** under `MTL_SHADER_VALIDATION=1`), `qwen4-kernels` + `bitwise`, `gguf-projection` (all 5 grid formats **PASS** under `MTL_SHADER_VALIDATION=1`), and `gguf-moe` (`chained-stress` **PASS** on M4 & M5, **0 skipped**).

---

## Zero-Latency Hybrid Speculative Decoding

Splash combines **`--verify-rows auto`** (online `VerifyBudget` choosing **1-row AR to 16-row DFlash-2**, or **up to 32 rows** when solo SSD-streaming `CopySuffix` fires) with **zero-allocation rename-aware `CopySuffix`** (`LookupProposals.cpp`):

- **32-row solo SSD-streaming `CopySuffix` (`2&times;16` chained GDN):** When routed experts stream from SSD on a single lane (`--max-memory 14G` on M5 or `10G` on M4 16 GB), long edit/refactor spans skip the GPU draft pass and verify up to **32 tokens in a single expert-store load round** — reaching **259.2 tok/s** (**288.6 peak**, **24.1 tok/cyc**, **+41.4% vs v1.5.0**, **2.65&times; vs Upstream 1.9.3**) on M5 `UD-IQ4_XS` and **153.0 tok/s** peak (**25.8 tok/cyc**, **-41.1% SSD load rounds**) on M4 `UD-IQ2_XXS`.
- **Disposable `-256`-token tail checkpoints + `EngineBudget` borrowing:** Plans a disposable checkpoint 256 tokens before the prompt replay boundary so agent turns that edit or trim the end of the previous turn skip multi-thousand-token grid fallbacks — cutting Turn-2 re-prefill by **-92.4%** (`7,648/7,941` cached vs `4,096/7,941`) and Turn-2 TTFT by **9.6&times;** (**2.48 s &rarr; 0.258 s** on M5 `UD-IQ3_XXS`, **5.4&times;–7.3&times;** on SSD-streaming `UD-IQ4_XS`), while preserving `EngineBudget` reply-capture borrowing (**0.125 s** Turn-2 TTFT under tight caps).

---

## Benchmarks: Apple M5 32 GB (153.6 GB/s)

### Interleaved ABBA: This Engine (`v1.6.0`) vs `v1.5.0` & Upstream Splash 1.9.3 (MacBook Air M5 32 GB, Vision ON)

| Task (Base MacBook Air M5 32 GB) | This Engine (v1.6.0) | Baseline (v1.5.0 / 1.9.3) | Gain |
| :--- | ---: | ---: | ---: |
| Edit-Copy 32-Row (`UD-IQ4_XS`, 14G SSD) | **259.2 tok/s** (288.6 pk) | 183.3 / 97.9 tok/s | **+41.4% vs v1.5 · 2.65&times; vs 1.9.3** |
| Rename Refactor 32-Row (`UD-IQ4_XS`, 14G SSD) | **176.4 tok/s** (203.9 pk) | 143.8 / 99.0 tok/s | **+22.7% vs v1.5 · +78.2% vs 1.9.3** |
| Trimmed-Tail Turn-2 (`UD-IQ3_XXS`, 7.9K) | **0.258 s** (7,648 cached) | 2.480 s (4,096 cached) | **9.6&times; faster** (-92.4% re-prefill) |
| Trimmed-Tail Turn-2 (`UD-IQ4_XS`, 14G SSD) | **0.892 s** (7,648 cached) | 4.80 / 6.51 s | **5.4&times; vs v1.5 · 7.3&times; vs 1.9.3** |
| Tight `EngineBudget` Turn-2 (`UD-IQ3_XXS`, 8.7K) | **0.125 s** (8,672/8,684) | 0.100 s / 0.160 s | **99.9% hit** (borrowing preserved) |
| Rename Refactor (`UD-IQ4_XS`, 24G resident) | **255.2 tok/s** (257.9 pk) | 256.8 tok/s (v1.5) | Parity (`13.6 tok/cyc`) |
| Rename Refactor (`UD-IQ3_XXS`, 22G resident) | **254.5 tok/s** (256.6 pk) | 254.1 / 218.4 tok/s | **+16.5% vs 1.9.3** |
| 2 Users Concurrent (`UD-IQ3_XXS`, C=2, 22G) | **142.8 tok/s** (146.0 pk) | 142.8 tok/s (v1.5) | Parity · `0.0 MiB` swap |
| Decode Math (`UD-IQ4_XS`, 24G resident) | **144.9 tok/s** (147.9 pk) | 140.6 tok/s (v1.5) | **+3.1%** |
| Decode Code (`UD-IQ4_XS`, 24G resident) | **122.7 tok/s** (123.9 pk) | 121.2 tok/s (v1.5) | **+1.2%** |
| Decode Table (`UD-IQ4_XS`, 24G resident) | **93.7 tok/s** (94.9 pk) | 94.3 tok/s (v1.5) | Parity |
| Prompt 23.5K / 64K TG (`UD-IQ4_XS`, 4/4 needle) | **1,232 PP / 49.7 TG** | 1,292 PP / 44.8 TG | **+10.9% 64K TG** · 4/4 PASS |
| Vision Synthetic PNG (`IQ3` / `IQ4`) | **0.254 s / 0.374 s** | 0.255 s / 0.383 s | **PASS** (-2.3% IQ4) |
| Peak Metal (`IQ4` 24G / `IQ3` 22G C=2) | **20.88 / 18.27 GiB** | 20.87 / 18.25 GiB | `0.0 MiB` swap growth |

<sub>*Measured on exact release binary (`splash` `f2bbd9c9…`, `splash.metallib` `cb4441e1…`) vs `v1.5.0` (`8dad6905…`, `26b6ec75…`) and Homebrew Splash 1.9.3 (`f2528955…`). Same-Mac community references (153.6 GB/s): Sushi 1.9.2 (`STQ-4bpw`, MTP, no vision) = `44.3` code / `71.3` copy / `719` PP; oMLX 0.8.5 (`oQ4e-mtp`, Vision) = `39.8` code / `52.4` copy / `459` PP. M5 Pro/Max excluded.*</sub>

---

## Benchmarks: Apple M4 16 GB (120 GB/s)

<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on Apple M4 16 GB (120 GB/s Only)" width="100%"></p>

| Task (M4 16 GB, 10 GiB Cap, 100K Ctx, Vision ON) | This Engine (v1.6.0) | v1.5.0 / Upstream 1.9.3 | Gain |
| :--- | ---: | ---: | ---: |
| Edit-Copy 32-Row (`UD-IQ2_XXS`, peak / avg) | **153.0 / 133.9 tok/s** | 138.2 / 90.1 tok/s | **+48.5% vs 1.9.3** (`25.8 t/c` pk) |
| Rename Refactor 32-Row (`DF2 auto`, ABBA) | **89.6 tok/s** (`13.5 t/c`) | 83.1 / 60.6 tok/s | **+7.8% vs v1.5 · +47.8% vs 1.9.3** |
| JSON / Math (`DF2 all`, `0/512` vs v1.5) | **94.3 / 86.5 tok/s** | 96.6 / 86.6 tok/s | `0-ULP` XOR · `0.0 MiB` swap |
| Table (`DF2 all` / `DF2 auto` ABBA) | **72.3 / 55.1 tok/s** | 53.5 / 50.1 tok/s (auto) | **+3.0% vs v1.5 · +9.9% vs 1.9.3** |
| Code (`DF2 all` / `DF2 auto` ABBA) | **68.2 / 54.4 tok/s** | 50.2 / 41.7 tok/s (auto) | **+8.5% vs v1.5 · +30.6% vs 1.9.3** |
| Prose (`DF2 auto`, ABBA) | **44.9 tok/s** | 43.0 / 40.9 tok/s | **+4.4% vs v1.5 · +9.9% vs 1.9.3** |
| Prompt 100K / Decode 100K (needle PASS) | **489.2 / 44.3 tok/s** | 477.4 / 38.5 tok/s | **+2.5% PP · +15.2% TG** (+21.8% vs 1.9.3) |
| Vision Synthetic PNG / Swap Delta | **2.07 s PASS · 0.0 MiB** | 2.04 s / 2.05 s | `0.0 MiB` swap growth |

<sub>*Measured on exact M4 binary (`splash` `5fed7f5f…`, `splash.metallib` `cb4441e1…`) at `--max-memory 10G --max-context 102400 --kv-format nvfp4 --state-format bf16`. Same-silicon M4 community ref: `llama.cpp` b13007/b13132 achieves `25.5–30.0 tok/s` with `3.0–11.8 GB` swap ([report](https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/)).*</sub>

---

## Key Optimizations

- **32-Row Solo SSD-Streaming `CopySuffix` (`Runtime.cpp`, `GDN.cpp`, `gdn_decode.h`, `block_indexer.metal`):** Chains two 16-row GDN blocks in a single expert-store SSD load round (`SPLASH_LONGEST_VERIFY_ROWS = 32`) with a zero-row second-block guard (`rows == 0` underflow fix) and `<= 16 KiB` double-wide `IndexerKeyTile` scoring (**+41.4%** M5 SSD edit-copy, **+48.5%** vs 1.9.3 on M4).
- **Disposable `-256`-Token Tail Checkpoints (`Engine.cpp`, `StateCache.cpp`, `Cache.cpp`):** Plans a disposable tail checkpoint 256 tokens before the prompt replay boundary under strict `EngineBudget` accounting (`Refusal::SettledOnce`), cutting trimmed/edited-tail Turn-2 re-prefill by **-92.4%** and TTFT by **9.6&times;** with zero swap growth while preserving `EngineBudget` reply-capture borrowing.
- **Apple9 `0-ULP` Integer XOR Grid Unpack (`quant_formats.h`, `linear_gguf_sgmatrix.metal`):** Replaces FP32 sign-negation selects on all five grid formats (`IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`) with constant-memory `bf16` magnitude tables and pure integer XOR sign-bit masking (`0` extra threadgroup bytes, `0/2,560` token diffs vs `v1.5.0`, **+8.5%** M4 code / **+15.2%** M4 100K TG).
- **Zero-Stall Startup Pipeline Warmup (`QwenTarget.cpp`, `Sampling.cpp`):** Ensures `graph.preparesAlternates()` always pre-compiles fused greedy LM-head argmax (`gguf_matrix_argmax_m16/m32`, `gguf_column_argmax`, `gguf_decode_sg_*`) and `decode_sample_argmax_tiles` during startup even when cached step-cost validation sets `RequestIgnoreEndOfSequence` (**0 pipelines compiled while serving**).
- **Apple10 NAX & Cumulative Scratch Foundation (`moe_matrix_tile.h`, `RuntimeArenas.cpp`, `MemoryGovernor.cpp`):** Retains `IQ4_XS` threadgroup scale staging, 8-row `Q5_K/Q6_K/Q8_0` short-tiles, **167.7 MiB** cumulative Metal scratch reclamation, fused greedy LM-head argmax (`S=1..32`), and idle KV extent trimming.

---

## Quick Start

Requires Apple Silicon (M3 / M4 / M5), macOS 26.4+, Xcode Metal 4 toolchain, and Python 3.13+. Model weights are not included. *(Native macOS execution is required — Docker and Podman run inside a Linux VM on macOS without native Metal 4 GPU access.)*

```bash
# 1. Build the engine binary and Metal 4 library
make build/splash build/splash.metallib

# 2a. Serve on Apple M5 32 GB (UD-IQ4_XS, 100% resident experts, 131K ctx, Vision ON)
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  --max-memory 24G --max-context 131072 --activations bf16 \
  --kv-format int8 --state-format fp32 --max-concurrent-requests 1 --port 8080

# 2b. Serve on Apple M5 32 GB with C=2 concurrency (UD-IQ3_XXS Dynamic v3.5, 100% experts)
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS \
  --max-memory 22G --max-context 131072 --activations bf16 \
  --kv-format int8 --state-format fp32 --max-concurrent-requests 2 --port 8080

# 2c. Serve on Apple M4 16 GB (UD-IQ2_XXS, 100K ctx, 10 GiB cap, 0 swap, Vision ON)
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS \
  --max-memory 10G --max-context 102400 \
  --kv-format nvfp4 --state-format bf16 --max-concurrent-requests 1 --port 8080
```

Query OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`) endpoints at `http://127.0.0.1:8080`.

---

## License & Attribution

- **Engine Upstream:** Built upon [**incoai/splash**](https://github.com/incoai/splash) (`Copyright (c) 2026 Inco AI / Splash Contributors`, Apache License 2.0, including upstream PRs `#784`, `#1674`, and `#1706`).
- **Third-Party Design Credits:** Rename-aware `CopySuffix` inspired by [**jesdga95/basalt**](https://github.com/jesdga95/basalt) (MIT License); fused LM-head argmax inspired by [**zouyee/dmlx**](https://github.com/zouyee/dmlx) (Apache License 2.0); idle KV extent trim and host-pressure quiet window inspired by [**gufo-org/gufo**](https://github.com/gufo-org/gufo) (MIT License).
- **Model Weights & Draft (not included):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with matching DFlash-2 draft weights are distributed separately under their respective licenses.
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: retain `LICENSE` and `NOTICE` crediting **PwnPeter**, **Inco AI / Splash Contributors**, and third-party credits (Apache-2.0 §4(c)-(d)).
