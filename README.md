<h1 align="center">Splash · Qwen4 35B A3B on Apple&nbsp;Silicon</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="Apple M4 &amp; M5 · 16–32 GB · 120–153.6 GB/s | Qwen4 35B A3B | Metal 4 · Adaptive DFlash-2 · Vision">
</p>

<p align="center">
  Metal 4-optimized fork of <strong>Splash</strong> for <strong>Qwen4 35B A3B</strong> on <strong>Apple Silicon</strong> (<strong>Apple10 M5 32 GB</strong> &amp; <strong>Apple9 M4 16 GB</strong>), featuring <strong>zero-latency hybrid speculative decoding</strong> (<code>DFlash-2 auto/all</code> + <strong>rename-aware <code>CopySuffix</code></strong> look-ahead), <strong><code>EngineBudget</code> reply-capture borrowing</strong> (<strong>8.0&times; faster</strong> Turn-2 TTFT under tight memory caps with <strong>0 extra bytes</strong>), <strong>Apple10 Neural Accelerator (NAX)</strong> <code>IQ4_XS</code> scale staging &amp; 8-row <code>Q5_K/Q6_K/Q8_0</code> short-tiles, <strong>167.7 MiB cumulative Metal scratch reclamation</strong>, and fused Metal greedy LM-head argmax at <code>&le;16 KiB</code> threadgroup memory. Qualified live on both a fanless <strong>32 GB MacBook Air M5</strong> (<strong>153.6 GB/s</strong>, <strong>100% resident experts</strong>: <strong>255.0 tok/s</strong> IQ3 rename <strong>+16.8%</strong>, <strong>179.2 tok/s</strong> IQ4 rename <strong>+24.8%</strong>, <strong>148.3 tok/s</strong> C=2 <strong>+3.4%</strong>, <strong>126.2 tok/s</strong> IQ4 code, <strong>60.6 tok/s</strong> 64K <strong>+15.0%</strong>, <strong>-117 to -149 MiB</strong> peak Metal, Vision <strong>0.25–0.39 s PASS</strong>) and a base <strong>16 GB Mac mini M4</strong> (<strong>120 GB/s</strong>, <strong>10 GiB cap</strong>: <strong>125.7 tok/s</strong> table, <strong>65.8 tok/s</strong> code, <strong>492.6 tok/s</strong> 100K PP, <strong>39.6 tok/s</strong> 100K TG, <strong>0.0 MiB swap</strong>).
</p>

<p align="center">
  <a href="#zero-latency-hybrid-speculative-decoding">Hybrid Speculation</a> · <a href="#benchmarks-apple-m5-32-gb-1536-gbs">M5 32 GB</a> · <a href="#benchmarks-apple-m4-16-gb-120-gbs">M4 16 GB</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 64K/100K: 896.2 tok/s · Decode (1 user): 126.2 tok/s · Decode (2 users): 148.3 tok/s · Long Context: 60.6 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks_m5.svg" alt="Decode Throughput on Base Apple M5 32 GB (153.6 GB/s Only)" width="100%"></p>

---

## Hardware & Memory Envelope Disclosure

> **Every benchmark below was measured live via interleaved `A-B-B-A` against Upstream Splash 1.9.3 on unmodified retail Apple Silicon Macs (zero clock/power overrides, Vision ON, read-only native GGUF weights):**
> - **Apple M5 32 GB (`Apple10`, fanless MacBook Air M5, 10-core NAX GPU, 153.6 GB/s, macOS 26.6):** Stock passive thermal envelope (`thermalState=0..1`, no throttle escalation across sustained decode). Profile 1: `UD-IQ4_XS` (`100%` routed experts in RAM = `16,641 MiB`, PLE streamed from SSD, `--max-memory 24G --max-context 131072 --activations bf16 --kv-format int8 --state-format fp32`, Vision `mmproj-BF16` active). Profile 2: `UD-IQ3_XXS` Dynamic v3.5 (`100%` resident experts = `14,017 MiB`, `--max-memory 22G --max-concurrent-requests 2`, Vision active). **`0.0 MiB` swap growth** across all settled ABBA and sustained thermal runs.
> - **Apple M4 16 GB (`Apple9`, Mac mini M4, 10-core GPU, 120 GB/s, macOS 26.5.2):** Stock thermal profile, strictly bounded to `--max-memory 10G --max-context 102400 --kv-format nvfp4 --state-format bf16`, `UD-IQ2_XXS` + `incoai/Qwen4-35B-A3B-DFlash2` + active Vision, **`0.0 MiB` swap delta**. Higher-bandwidth Macs (M4/M5 Pro, Max) scale proportionally higher and are excluded from same-silicon charts.
> - **Parity & verification:** **`0/3,072` token diffs** on M5 (`0/2,560` on M4) vs Upstream Splash 1.9.3 (`--verify-rows all`), **`0/512` diffs** vs true `--no-draft` AR on deterministic sequences (`det_seq` M5, `det_table` M4; free-form BF16 `M=1` vs `M=8` carries the exact pre-existing 1-ULP rounding divergence of Upstream Splash 1.9.3), **2,056 kernels / 64 `.air` files** verified `<= 16 KiB` threadgroup memory (`0` faults), `engine` (**597/597 PASS**), `lookup-proposals` (**13/13 PASS**), `kernel-selection` (**781 pipelines / 15.9M plans PASS**), `qwen4-kernels` + `bitwise`, `gguf-projection` (all 55 formats + shader-validated Qwen4 matrix/split), and `gguf-moe` (`chained-stress` 168/168 + shader-validated `IQ4_XS` matrix tiles PASS, **0 skipped**).

---

## Zero-Latency Hybrid Speculative Decoding

Splash combines **`--verify-rows auto`** (online `VerifyBudget` choosing **1-row AR to 16-row DFlash-2** per step from live target GPU latency) with **zero-allocation rename-aware `CopySuffix`** (`LookupProposals.cpp`):

- **Rename-aware `CopySuffix` look-ahead:** Automatically bridges renamed identifiers across refactoring edits via deterministic multi-token prefix verification with zero GPU draft cost — hitting **255.0 tok/s** (`13.6 tok/cyc`, **+16.8%**) on M5 `UD-IQ3_XXS` and **179.2 tok/s** (**202.8 tok/s** peak, `13.0 tok/cyc`, **+24.8%**) on M5 `UD-IQ4_XS`, with **zero regression** on ordinary prose, code, math, or tables.
- **Adaptive & deterministic `DFlash-2`:** Uses `incoai/Qwen4-35B-A3B-DFlash2` (`af4g64`, 387 MiB, up to 7 parallel draft tokens per pass) with **0-diff** `--verify-rows all` parity matching Upstream Splash 1.9.3 and **0.0% switch tax** against `--verify-rows auto`.

---

## Benchmarks: Apple M5 32 GB (153.6 GB/s)

### Interleaved ABBA: This Engine (`v1.5.0`) vs Upstream Splash 1.9.3 (MacBook Air M5 32 GB, Vision ON)

| Task (M5 32 GB, 100% Resident Experts) | This Engine (v1.5.0) | Upstream 1.9.3 | Gain |
| :--- | ---: | ---: | ---: |
| Rename Refactor (`UD-IQ3_XXS`, C=1) | **255.0 tok/s** | 218.4 tok/s | **+16.8%** (+17.2% t/c) |
| Rename Refactor (`UD-IQ4_XS`, auto) | **179.2 tok/s** | 143.6 tok/s | **+24.8%** (202.8 peak) |
| Rename Refactor (`UD-IQ4_XS`, DF2 all) | **179.8 tok/s** | 170.1 tok/s | **+5.7%** (-6 cycles) |
| 2 Users Concurrent (`UD-IQ3_XXS`, C=2) | **148.3 tok/s** | 143.5 tok/s | **+3.4%** (151.0 peak) |
| Decode Code (`UD-IQ3_XXS`, C=1) | **145.9 tok/s** | 143.3 tok/s | **+1.9%** (149.8 peak) |
| Decode Code (`UD-IQ4_XS`, DF2 all) | **126.2 tok/s** | 126.7 tok/s | Parity (127.9 peak) |
| Decode Math (`UD-IQ4_XS`, DF2 all) | **118.9 tok/s** | 118.0 tok/s | **+0.8%** (119.8 peak) |
| Decode Table (`UD-IQ4_XS`, DF2 all) | **96.2 tok/s** | 91.8 tok/s | **+4.8%** (-4.8% ms/cyc) |
| Decode Prose (`UD-IQ4_XS`, DF2 all) | **70.0 tok/s** | 71.0 tok/s | Parity (71.6 peak) |
| Prompt 23.5K / Decode (`UD-IQ4_XS`) | **961.2 / 64.0 tok/s** | 938.2 / 62.3 tok/s | **+2.5% PP · +2.7% TG** |
| Prompt 64K / Decode (`UD-IQ4_XS`, needle) | **896.2 / 60.6 tok/s** | 900.3 / 52.8 tok/s | **+15.0% TG** · PASS |
| Tight `EngineBudget` Turn-2 TTFT (`8.7K` ctx) | **0.123 s** (99.6% hit) | 0.982 s (0% reply hit) | **8.0&times; faster** (-99.6% recalc) |
| Vision Synthetic PNG (`IQ3` / `IQ4`) | **0.255 s / 0.395 s** | 0.255 s / 0.467 s | **PASS** (-15.5% IQ4) |
| Cold Boot / Peak Metal (`UD-IQ4_XS`, 131K) | **7.07 s · 20.89 GiB** | 10.33 s · 21.01 GiB | **-31.6% boot · -117 MiB** |
| Peak Metal (`UD-IQ3_XXS`, C=2, 131K) | **18.07 GiB** | 18.22 GiB | **-148.8 MiB** · 0 swap |
| Sustained Warm Decode (5 rounds, fanless) | **84.5–95.4 tok/s** | — | **89.9 avg · 0.0 MiB swap** |

<sub>*Measured on exact release binary (`splash` `8dad6905…`, `splash.metallib` `26b6ec75…`) vs Homebrew Splash 1.9.3 (`f2528955…`, `965cb667…`). Startup GPU decode step latencies (`UD-IQ4_XS`, 1 lane) improve across all 9 calibrated row counts (`1..16`), including `-5.0%` at 8 rows (`37.41` vs `39.36 ms`) and `-6.9%` at 16 rows (`39.90` vs `42.87 ms`).*</sub>

### Same-Silicon Community Comparison (Base Apple M5 32 GB · 153.6 GB/s Only)

| Stack (Base MacBook Air M5 32 GB) | Format & Vision | Decode / Copy | Prefill & Turn-2 |
| :--- | :--- | ---: | :--- |
| **This Engine (v1.5.0)** | UD-IQ4_XS / IQ3_XXS · DF2 · Vision | **126–146 code · 179–255 rename** | **961** (23.5K) · **896** (64K) · **0.12 s** T2 |
| Upstream Splash 1.9.3 (same Mac, ABBA) | UD-IQ4_XS / IQ3_XXS · DF2 · Vision | 127–143 code · 144–218 rename | 938 (23.5K) · 900 (64K) · 0.98 s tight T2 |
| Sushi 1.9.2 (same Mac, STQ-4bpw, MTP) | STQ-4bpw · 32K · no vision | 44.3 code · 71.3 copy | 719 (23.5K) · 0.56 s T2 |
| oMLX 0.8.5 + Lightning MTP (same Mac) | oQ4e-mtp · `ple_ssd` · Vision | 39.8 code · 52.4 copy | 459 (23.5K) · 0.80 s T2 |

<sub>*M5 Pro and M5 Max figures are excluded to preserve strict same-bandwidth (`153.6 GB/s`) comparisons.*</sub>

---

## Benchmarks: Apple M4 16 GB (120 GB/s)

<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on Apple M4 16 GB (120 GB/s Only)" width="100%"></p>

| Task (M4 16 GB, 10 GiB Cap, 100K Ctx) | This Engine (v1.4.0 / v1.5.0) | Upstream 1.9.3 | Gain |
| :--- | ---: | ---: | ---: |
| Prompt 100K / 16K (`UD-IQ2_XXS`, ABBA) | **492.6 / 525.5 tok/s** | 477.8 / — tok/s | **+3.1% (100K)** |
| Structured Table (`DF2 all` / HTTP) | **125.7 / 127.8 tok/s** | 97.5 tok/s | **+28.9%** |
| JSON / Math (`DF2 all`, 0 diffs) | **92.0 / 80.9 tok/s** | — | 0 diffs · 0 swap |
| Code (`DF2 auto` / HTTP) | **65.8 / 76.3 tok/s** | 48.1 tok/s | **+36.8%** |
| Prose (`DF2 auto`) / 100K Context (needle) | **50.3 / 39.6 tok/s** | — / 36.4 tok/s | **+8.8% (100K)** |
| Ready Boot / Vision / Swap | **2.90 s · 2/2 PASS · 0.0 MiB** | 3.61 s · PASS | **-19.7% boot** |

<sub>*Apple9 (M4) pipeline hashes and kernels are 100% preserved unchanged in `v1.5.0` (verified by `kernel-selection` golden across 19 devices). Same-silicon M4 community ref: `llama.cpp` b13007/b13132 achieves `25.5–30.0 tok/s` with `3.0–11.8 GB` swap ([report](https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/)).*</sub>

---

## Key Optimizations

- **Rename-Aware `CopySuffix` Exact Look-Ahead (`LookupProposals.cpp`, `Runtime.cpp`):** Extends the zero-alloc prompt/reply suffix matcher with deterministic identifier-rename bridging so refactoring edits verify up to 15 tokens per cycle (**+16.8% to +24.8%** tok/s on M5, up to **255.0 tok/s**).
- **`EngineBudget` Reply-Capture Borrowing (`EngineMemory.cpp`):** Allows `reserveReplyCapture()` to borrow an idle prefill workspace slot when `--max-memory` caps concurrent reply capture under normal host headroom, cutting Turn-2 reply recalculation by **-99.6%** and Turn-2 TTFT by **8.0&times;** (**0.982 s &rarr; 0.123 s**) with zero extra memory.
- **Apple10 (M5) NAX `IQ4_XS` Scale Staging & 8-Row `shortTile` (`moe_matrix_tile.h`, `linear_gguf_matrix.metal`, `gguf_matrix_tile.h`):** Stages `IQ4_XS` super-block scales in threadgroup memory (eliminating 32&times; redundant `loadMeta` reads and 4&times; unpacks across all 80 MoE gate/up tensors) and extends 8-row Neural Accelerator `shortTile` to `Q5_K`, `Q6_K`, and `Q8_0` (`<= 16 KiB` TG, `-5.0%` 8-row / `-6.9%` 16-row decode step latency, zero impact on Apple9 M4).
- **167.7 MiB Cumulative Metal Scratch Reclamation & Fused Greedy Argmax (`Qwen4Steps.cpp`, `RuntimeArenas.cpp`, `linear_gguf_*.metal`, `sampling.metal`):** Reclaims **-117 to -149 MiB** peak Metal on M5 32 GB and **+162 permanent 4-lane / +58 live 1-lane** expert slots on M4 16 GB, while fusing LM-head greedy argmax across `S=1..32` (**32&times;–64&times;** less logits DRAM traffic).
- **Unified-Memory Hygiene & Apple9 MoE Stack (`MemoryGovernor.cpp`, `moe_gguf.metal`, `sparse_row_attention.metal`):** Idle empty KV extent trim, 30 s host-pressure quiet window, half-group `simdgroup_matrix` Apple9 MoE decode, NVFP4 `KV_BLOCK_2` sparse prefill, and retiring async SSD read-ahead ring.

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

- **Engine Upstream:** Built upon [**incoai/splash**](https://github.com/incoai/splash) (`Copyright (c) 2026 Inco AI / Splash Contributors`, Apache License 2.0).
- **Third-Party Design Credits:** Rename-aware `CopySuffix` inspired by [**jesdga95/basalt**](https://github.com/jesdga95/basalt) (MIT License); fused LM-head argmax inspired by [**zouyee/dmlx**](https://github.com/zouyee/dmlx) (Apache License 2.0); idle KV extent trim and host-pressure quiet window inspired by [**gufo-org/gufo**](https://github.com/gufo-org/gufo) (MIT License).
- **Model Weights & Draft (not included):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with matching DFlash-2 draft weights are distributed separately under their respective licenses.
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: retain `LICENSE` and `NOTICE` crediting **PwnPeter**, **Inco AI / Splash Contributors**, and third-party credits (Apache-2.0 §4(c)-(d)).
