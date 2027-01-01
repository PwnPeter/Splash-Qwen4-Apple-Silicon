<h1 align="center">Splash · Qwen4 35B A3B on Apple&nbsp;Silicon</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="Apple M4 · 16 GB · 120 GB/s | Qwen4 35B A3B | Metal 4 · Adaptive DFlash-2 · Vision">
</p>

<p align="center">
  Metal 4-optimized fork of <strong>Splash</strong> for <strong>Qwen4 35B A3B</strong> on <strong>Apple Silicon</strong> (Apple9 M4 &amp; Apple10 M5), featuring <strong>zero-latency adaptive speculative decoding</strong> (<code>DFlash-2 auto/all</code> + zero-alloc suffix-copy look-ahead), <strong>167.7 MiB cumulative Metal scratch reclamation</strong> (<strong>+72.8 MiB</strong> in v1.4.0 → <strong>+162 permanent 4-lane</strong> / <strong>+58 live 1-lane</strong> <code>ExpertStore</code> slots), <strong>fused Metal greedy LM-head argmax</strong> across <code>S=1..32</code> at <code>&le;16 KiB</code> threadgroup memory, and idle KV extent trim under host pressure — qualified live on a base <strong>16 GB Mac mini M4</strong> (10-core GPU, 120 GB/s) inside a strict <strong>10 GiB</strong> memory budget with <strong>0.0 MiB swap growth</strong>, hitting <strong>125.7 tok/s</strong> structured decode (<strong>127.8 tok/s</strong> HTTP API, <strong>-4.4%</strong> SSD misses vs v1.3.0), <strong>65.8 tok/s</strong> adaptive code (<strong>76.3 tok/s</strong> HTTP, <strong>+3.2%</strong> deterministic), <strong>80.9 tok/s</strong> math (<strong>+3.5%</strong>, <strong>-7.5%</strong> misses), <strong>525.5 tok/s</strong> 16K prefill (<strong>+2.8%</strong>), <strong>492.6 tok/s</strong> 100K prefill, <strong>39.6 tok/s</strong> 100K decode (<strong>+3.3%</strong>, <strong>-119 MiB</strong> peak), <strong>2.90 s</strong> ready boot (<strong>-19.7%</strong> vs Upstream), and active vision (<strong>2/2 PASS</strong>).
</p>

<p align="center">
  <a href="#zero-latency-adaptive-speculative-decoding">Adaptive DFlash-2</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 492.6 tok/s · Decode (1 user): 65.8 tok/s · Decode (Table / 4-Lane): 125.7 tok/s · 100K Context: 39.6 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on Apple M4 16 GB (120 GB/s Only)" width="100%"></p>

---

## Hardware & Memory Envelope Disclosure

> **Every number below was measured live on an unmodified base 16 GB Mac mini M4** (`Mac16,10`, macOS 26.5.2, Metal 4):
> - **Silicon & envelope:** Apple M4 (10-core CPU 4P+6E, 10-core GPU, **120 GB/s** unified memory, **16 GB** total UMA), stock thermal profile (no clock or power cap), strictly bounded to **`--max-memory 10G`** with **0 macOS swapouts / 0.0 MiB swap delta** across all short, 16K, 100K, and vision runs. Higher-bandwidth Macs (M4 Pro 273 GB/s, M4 Max 546 GB/s, M5) scale proportionally higher.
> - **Weights, vision & parity:** `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS` (read-only native weights, SSD-streamed routed experts + 10.7 GiB PLE table) + `incoai/Qwen4-35B-A3B-DFlash2` draft (`af4g64`, 387 MiB) + **active Vision (`mmproj`, 860 MiB, 2/2 synthetic PNG PASS)**, `--max-context 102400 --kv-format nvfp4 --state-format bf16`. Bit-exact **0/2,560** token diffs across 5 × 512-token benchmarks matching `v1.3.0` (`--no-draft` AR and `--verify-rows all`) and Upstream Splash 1.9.3 (`--verify-rows all`), plus **0/128** diffs and **needle PASS** at 16K and 100K (including **0/128** on forced 4-batch splits). On `det_table`, `--no-draft` AR and `DFlash-2 all` match **0/512**; on free-form `UD-IQ2_XXS` BF16 prompts under Apple9 M4, `M=1` matvec vs `M=8` batched GEMM (or dynamic prefill capture-cut splits under host pressure) carries a pre-existing 1-ULP rounding divergence identical to `v1.0.0`–`v1.3.0` and Upstream Splash 1.9.3.
> - **Verification:** `kernel-memory-check` (**2,056 kernels / 64 files**, 0 faults, Apple9 max TG **5,136 B ≤ 16 KiB**), full C++ CPU suite (`make test-engine-cpu`, all 60+ suites, **0 skipped**), `runtime-resources` (**62/62 PASS**, 0 skipped), and `MTL_SHADER_VALIDATION=1` on `qwen4-kernels`, `linear-plan`, `target-sampling`, `target-sampling-16`, and `expert-store` (**0 shader validation warnings**).

---

## Zero-Latency Adaptive Speculative Decoding

Splash pairs **`--verify-rows auto`** (online `VerifyBudget` dynamically choosing **1-row AR → 8-row DFlash-2** per step from live target GPU latency, acceptance rate, and SSD cost) with a **zero-allocation suffix-copy look-ahead** (`LookupIndex` + `needsCopyDraft()`):

- **Adaptive prose & code (`--verify-rows auto`):** Reaches **65.8 tok/s** on code (**+3.0%** vs v1.3.0, **76.3 tok/s** HTTP API), **122.9 tok/s** on structured tables (**+1.3%**), and **50.3 tok/s** on technical prose (**+1.8%**), cutting SSD expert misses across workloads (**-3.4% to -9.1%**).
- **Full-block deterministic (`--verify-rows all`):** Repeatable greedy outputs (**0/2,560** diffs vs v1.3.0 and Upstream Splash 1.9.3) reaching **125.7 tok/s** on structured tables (**127.8** HTTP, **-4.4%** misses), **92.0 tok/s** JSON (**93.0** HTTP), **80.9 tok/s** math (**+3.5%**, **-7.5%** misses), **62.9 tok/s** code (**+3.2%**, **-4.6%** misses), and **39.6 tok/s** at 100K context (**+3.3%**, **-119 MiB** peak).
- **DFlash-2 vs Qwen4 native MTP:** Splash drafts with **`incoai/Qwen4-35B-A3B-DFlash2`** (up to **7 tokens** per parallel forward pass, **1.99 ms** overlapped on M4), avoiding 1-token MTP stalls on 16 GB SSD-streamed weights (`0.96×` on llama.cpp).

---

## Benchmarks

### Interleaved ABBA: This Engine (`v1.4.0`) vs `v1.3.0` vs Upstream Splash 1.9.3 (Apple M4 16 GB, 10 GiB, 102,400 Context)

| Task | This Engine (v1.4.0) | v1.3.0 | Gain vs v1.3.0 |
| :--- | ---: | ---: | ---: |
| Prompt 100K (95.9K, ABBA) | **492.6 tok/s** | 491.7 tok/s | +0.2% (+3.1% vs Upstream) |
| Prompt 16K (15.4K, ABBA) | **525.5 tok/s** | 511.2 tok/s | +2.8% |
| Structured Table (`DF2 all`, 0 diffs) | **125.7 tok/s** | 124.0 tok/s | +1.4% (-4.4% misses) |
| Structured Table (`DF2 auto`) | **122.9 tok/s** | 121.3 tok/s | +1.3% (-3.4% misses) |
| JSON Array (`DF2 all`, 0 diffs) | **92.0 tok/s** | 91.4 tok/s | +0.7% (-3.2% misses) |
| Math Step (`DF2 all`, 0 diffs) | **80.9 tok/s** | 78.2 tok/s | +3.5% (-7.5% misses) |
| Code (`DF2 auto`) | **65.8 tok/s** | 63.9 tok/s | +3.0% (-6.7% misses) |
| Code (`DF2 all`, 0 diffs) | **62.9 tok/s** | 61.0 tok/s | +3.2% (-4.6% misses) |
| Technical Prose (`DF2 auto`) | **50.3 tok/s** | 49.4 tok/s | +1.8% (-7.0% misses) |
| Technical Prose (`DF2 all`, 0 diffs) | **47.6 tok/s** | 47.4 tok/s | +0.6% (-5.4% misses) |
| Decode 16K Context (`DF2 all`, needle) | **40.7 tok/s** | 40.2 tok/s | +1.1% (-2.6% misses) |
| Decode 100K Context (`DF2 all`, needle) | **39.6 tok/s** | 38.4 tok/s | +3.3% (-119 MiB peak) |
| Ready Boot (`serve-native` 100K, 10G) | **2.90 s** | 2.88 s | -19.7% vs Upstream (3.61 s) |
| Shared Decode Arena (1-lane / 4-lane) | **10.7 / 34.9 MiB** | 27.4 / 101.9 MiB | -61.1% / -65.7% |
| Expert Slots (4-lane floor / 1-lane live) | **5,296 / 5,510–5,668** | 5,134 / 5,452–5,640 | +162 perm / +58 live |
| Swap Delta / Vision | **0.0 MiB · 2/2 PASS** | 0.0 MiB · 2/2 PASS | 0.0 MiB swap |

<sub>*Measured on exact release binary (`splash` `d44c2d8c2249…`, `splash.metallib` `499fe8def24e…`) via interleaved `A-B-B-A` against `v1.3.0` (`5fc948167f31…`) on the same Mac mini M4 16 GB (`120 GB/s`), `--max-context 102400 --max-memory 10G --kv-format nvfp4 --state-format bf16 --expert-file-cache off --ple-file-cache off`. OpenAI HTTP API (`enable_thinking=False`, `DF2 all`) ABBA on the same binary also won 4/4 workloads: Table **127.8** vs 126.2 tok/s (+1.3%), JSON **93.0** vs 92.0 (+1.1%), Code **66.3** vs 65.9 (+0.7%, **76.3** auto), Prose **49.4** vs 48.4 (+2.1%).*</sub>

### Same-Silicon Community Comparison (Apple M4 16 GB · 120 GB/s Only)

| Stack (Apple M4 16 GB) | Format | Decode | Prefill & Swap |
| :--- | :--- | ---: | :--- |
| **This Engine (v1.4.0)** | UD-IQ2_XXS · DF2 · Vision | **39.6–125.7 tok/s** | **492.6** (100K) · **0.0 MiB** swap |
| Upstream Splash 1.9.3 (same Mac) | UD-IQ2_XXS · DF2 · Vision | 36.4–97.5 tok/s | 477.8 (100K) · 0.0 MiB swap |
| Upstream Splash ([docs](https://github.com/incoai/splash/blob/main/docs/performance.md#smaller-ggufs-on-16-gb-macs)) | UD-Q2_K_XL · DF2 · Vision | 31–42 tok/s | ~503 (3.4K) · 29–39% experts |
| llama.cpp b13007 ([report](https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/)) | UD-IQ2_XXS Metal | ~30.0 tok/s | 264 (14K) · **11.8 GB** swap |
| llama.cpp b13132 ([report](https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/)) | UD-IQ2_XXS Metal | 25.0–25.5 tok/s | 267–286 · **3.0–3.8 GB** swap |
| Ollama / MLX 4-bit / LM Studio | Q4_K_M / 4-bit (25–35 GB) | Exceeds 16 GB | No verified 0-swap 16 GB run |

<sub>*M4 Pro (273 GB/s) and M4 Max (546 GB/s) benchmarks are intentionally excluded to preserve strict same-bandwidth comparisons.*</sub>

---

## Key Optimizations

- **72.8 MiB Additional Metal Scratch Reclamation → +162 Permanent 4-Lane / +58 Live 1-Lane Expert Slots (`Qwen4Steps.cpp`, `RuntimeArenas.hpp/.cpp`, `Runtime.cpp`):** Aliases disjoint PLE and QSA scratch unions from offset 0 in prefill transient and decode arenas (**-10.4 MiB**), shares `PrefillArena`'s idle transient tail with `DecodeTensor::Logits` while keeping `ReplyDraft` slots disjoint, and caps decode `PageTable` / `IndexTable` to `servedContextCap` (**-62.4 MiB**, page tables **-88% to -89%**), expanding the 1-lane `ExpertStore` to **34 fine-grained chunks** and **167.7 MiB** cumulative scratch reclaimed since Upstream.
- **Fused Metal Greedy LM-Head Argmax Across `S=1..32` (`linear_gguf_*.metal`, `sampling.metal`, `Runtime.cpp`):** Emits compact 8-byte `GgufArgmaxTile` partials directly from registers/dead coefficients (**0 B** extra threadgroup memory, **≤ 5.1 KiB** on Apple9, **32×–64×** DRAM write/read cut vs `[rows, 248320]` fp32 logits) across `gguf_column_argmax`, Apple9 `gguf_decode_sg_* [ARGMAX]`, and Apple10+ `gguf_matrix_argmax_m16/m32`, reduced in a single pass by `decode_sample_argmax_tiles` with bit-exact lowest-ID tie-breaking.
- **Unified-Memory Pressure Hygiene (`EngineMemory.cpp`, `MemoryGovernor.cpp`, `MemoryLedger.cpp`, `RuntimeResources.mm`, `GgufPreparation.cpp`):** Trims idle empty KV extents alongside idle state buffers under pressure, pauses post-release pool refills during a 30 s quiet window so elastic stores do not undo host reclaims, clamps unreachable QSA scratch past 128K on tight-budget relaunches, and bounds `GgufLoadSession` staging proportionally (`residentBytes / 8`) for small models while preserving full 32 MiB pipelined startup on production weights.
- **Loan-Balanced `ExpertStore` Growth & Zero-Alloc Look-Ahead (`ExpertStore.cpp`, `SparseRowStore.cpp`, `LookupProposals.cpp`):** Retains `aboveOwnFloor()` balanced elastic chunk growth, worst-case `commandLoads()` bounds, 256-row ascending-LBA PLE prefetch sorting, and zero-allocation `needsCopyDraft()` suffix-copy look-ahead.
- **Apple9 Metal 4 MoE & Attention Stack (`moe_gguf.metal`, `sparse_row_attention.metal`, `MetalBackend.mm`):** Retains half-group `simdgroup_matrix` MoE decode tiles, single-stage `6 KiB` prefill fragments, NVFP4 `KV_BLOCK_2` sparse prefill, fused 0-ULP HyperConnection Table16 norm, retiring async SSD read-ahead ring, and lock-free `HostStepRunner` watchdog with 12 ms decode spin.

---

## Quick Start

Requires Apple Silicon (M3 / M4 / M5), macOS 26.4+, Xcode Metal 4 toolchain, and Python 3.13+. Model weights are not included. *(Native macOS execution is required — Docker and Podman run inside a Linux VM on macOS without native Metal 4 GPU access.)*

```bash
# 1. Build the engine binary and Metal 4 library
make build/splash build/splash.metallib

# 2. Serve Qwen4-35B-A3B on a 16 GB Mac with 100K context and active vision
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS \
  --max-memory 10G --max-context 102400 \
  --kv-format nvfp4 --state-format bf16 \
  --max-concurrent-requests 1 --port 8080

# 3. Verify 0-draft AR (--no-draft) vs adaptive DFlash-2 parity (default 8G, override via --max-memory)
python3 -m dev.benchmarks.exact_512 /path/to/prepared-qwen4-model --binary build/splash --max-memory 8G
```

Query OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`) endpoints at `http://127.0.0.1:8080`.

---

## License & Attribution

- **Engine Upstream:** Built upon [**incoai/splash**](https://github.com/incoai/splash) (`Copyright (c) 2026 Inco AI / Splash Contributors`, Apache License 2.0).
- **Third-Party Design Credits:** Fused LM-head argmax inspired by [**zouyee/dmlx**](https://github.com/zouyee/dmlx) (Apache License 2.0); idle KV extent trim and post-release host-pressure quiet window inspired by [**gufo-org/gufo**](https://github.com/gufo-org/gufo) (MIT License).
- **Model Weights & Draft (not included):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with matching DFlash-2 draft weights are distributed separately under their respective licenses.
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: retain `LICENSE` and `NOTICE` crediting **PwnPeter**, **Inco AI / Splash Contributors**, and third-party credits (Apache-2.0 §4(c)-(d)).
