<h1 align="center">Splash · Qwen4 35B A3B on Apple&nbsp;Silicon</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="Apple M4 · 16 GB · 120 GB/s | Qwen4 35B A3B | Metal 4 · Adaptive DFlash-2 · Vision">
</p>

<p align="center">
  Metal 4-optimized fork of <strong>Splash</strong> for <strong>Qwen4 35B A3B</strong> on <strong>Apple Silicon</strong> (Apple9 M4 &amp; Apple10 M5), featuring <strong>zero-latency adaptive speculative decoding</strong> (<code>DFlash-2 auto/all</code> with <strong>0/512</strong> bit-exact AR parity) and qualified live on a base <strong>16 GB Mac mini M4</strong> (10-core GPU, 120 GB/s) inside a strict <strong>10 GiB</strong> memory budget with <strong>0.0 MiB swap growth</strong> — hitting <strong>61.8 tok/s</strong> single-user decode (<strong>62.4 tok/s</strong> warm, <strong>67.3 tok/s</strong> peak, <strong>124.7 tok/s</strong> structured), <strong>508.1 tok/s</strong> 100K prefill (<strong>510.2</strong> peak), <strong>33.4 tok/s</strong> at 100K context (<strong>34.7 tok/s</strong> peak), <strong>3.36 s</strong> cold boot (<strong>-27.1%</strong>), and active vision.
</p>

<p align="center">
  <a href="#zero-latency-adaptive-speculative-decoding">Adaptive DFlash-2</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 508.1 tok/s · Decode (1 user): 61.8 tok/s · Cold Boot: 3.36 s · 100K Context: 33.4 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on Apple M4 16 GB (120 GB/s Only)" width="100%"></p>

---

## Hardware & Memory Envelope Disclosure

> **Every number below was measured live on an unmodified base 16 GB Mac mini M4** (`Mac16,10`, macOS 26.5.2, Metal 4):
> - **Silicon & envelope:** Apple M4 (10-core CPU 4P+6E, 10-core GPU, **120 GB/s** unified memory, **16 GB** total UMA), stock thermal profile (`thermal_state = 0` nominal, no clock cap), strictly bounded to **`--max-memory 10G`** so macOS and background apps keep headroom with **0.0 MiB swap delta**. Higher-bandwidth Macs (M4 Pro 273 GB/s, M4 Max 546 GB/s, M5) scale proportionally higher.
> - **Weights, vision & verification:** `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS` (read-only weights, SSD-streamed routed experts + 10.7 GiB PLE table) + `incoai/Qwen4-35B-A3B-DFlash2` draft (`af4g64`, 387 MiB) + **active Vision (`mmproj`, 860 MiB, 2/2 PASS)**, `--max-context 102400 --kv-format nvfp4 --state-format bf16`, Tools PASS, 100K Needle PASS, **0/512** real 0-draft AR (`--no-draft`) vs DFlash-2 parity, **595/595** engine tests, **69/69** Metal backend tests, **22/22** `verify-budget`, **11/11** `ssd-readers`, shader-validated (`MTL_SHADER_VALIDATION=1`) `gguf-moe`, `expert-store`, `draft-attention`, and `gguf-preparation`, **2,052/2,052** kernel memory checks, **9,253** golden kernel-selection groups, and **56/56** Python tool tests PASS (**0 skipped**).

---

## Zero-Latency Adaptive Speculative Decoding

Splash ships with **`--verify-rows auto`** enabled by default: its online `VerifyBudget` controller dynamically selects the exact verification width (**1-row AR → 8-row DFlash-2 block**) on every step using live target GPU latency, acceptance rates, and SSD expert-streaming cost — switching with **zero mode-switch overhead** (the `DFlash-2` drafter reuses live target hidden states and skips its forward pass whenever `auto` drops to 1 row).

- **Adaptive prose & reasoning (`--verify-rows auto`):** Hits **61.8 tok/s** chat (**62.4** warm, **67.3** peak) and lifts technical-spec decode to **46.7 tok/s** (**+11.2%** vs v1.1.0), structured tables to **88.9 tok/s** (**+4.2%**), and JSON arrays to **78.1 tok/s** (**+4.2%**, **2.5× AR**) with **0/512** greedy token differences against `--no-draft` AR.
- **Full-block deterministic (`--verify-rows all`):** Verifies all 8 rows every step for peak structured throughput (**124.7 tok/s** on tables, **51.0 tok/s** on dense technical specs) and repeatable greedy outputs (**0/512** diffs vs AR and Stock 1.9.3).
- **DFlash-2 vs Qwen4 native MTP:** Splash intentionally excludes Qwen4's 1-token native MTP head and drafts with **`incoai/Qwen4-35B-A3B-DFlash2`**, proposing up to **7 tokens per parallel forward pass** — delivering **2.5×–4.0×** over AR on structured workloads where 1-token MTP stalls on 16 GB SSD-streamed weights (`0.96×` on llama.cpp).

---

## Benchmarks

### This Engine (`v1.2.0`) vs `v1.1.0` vs Upstream Splash 1.9.3 (Apple M4 16 GB, 10 GiB Budget, 6-Run Median)

| Task | This Engine (v1.2.0) | v1.1.0 | Upstream Splash 1.9.3 |
| :--- | ---: | ---: | ---: |
| Prompt 100K (cooled) | **508.1 tok/s** | 507.9 tok/s | 477.8 tok/s |
| Prompt Short (512) | **429.4 tok/s** | 426.4 tok/s | 414.6 tok/s |
| Decode (1 user, short) | **61.8 tok/s** | 58.2 tok/s | 51.9 tok/s |
| Decode Warm (1 user) | **62.4 tok/s** | 60.0 tok/s | 51.9 tok/s |
| Decode 100K Context | **33.4 tok/s** | 33.7 tok/s | 30.0 tok/s |
| Adaptive Spec (`DF2 auto`, prose) | **46.7 tok/s** | 42.0 tok/s | — |
| Adaptive Table (`DF2 auto`, 0 diffs) | **88.9 tok/s** | 85.3 tok/s | — |
| Structured Table (`DF2 all`, 0 diffs) | **124.7 tok/s** | 122.6 tok/s | — |
| JSON Array (`DF2 auto`, 8G, 0 diffs) | **78.1 tok/s** | 75.0 tok/s | — |
| Cold Boot to Ready | **3.36 s** | 3.36 s | 4.61 s |
| Swap Delta / Thermal | **0.0 MiB · Nominal** | 0.0 MiB · Nominal | 0.0 MiB · Nominal |

<sub>*6 independent 5-repeat live runs (30 repeats total, including 4 runs with 240 s thermal cooldown) on exact release build (`splash` `8663c564fe…`, `splash.metallib` `465b1e1a0e…`): short decode hits **+19.1%** vs Stock (**+6.1%** vs v1.1.0, peaking at **67.3 tok/s** client / **68.2** server), 100K prefill peaks at **510.2 tok/s** (**507.4** all-6 median, **508.1** cooled median), 100K decode hits a new **34.7 tok/s** client / **35.1 tok/s** server peak (**+15.7%** vs Stock) with faster per-batch latency (**64.4** vs **65.9 ms/batch**), standalone 8 GiB `--no-draft` AR runs at **30.9 tok/s**, and single-lane concurrency (`C1`) is enforced by the MemoryGovernor at 10 GiB on 16 GB UMA. All parity runs pass **0/512** diffs (`AR == DFlash-2 all == DFlash-2 auto == Stock 1.9.3`).*</sub>

### Same-Silicon Community Comparison (Apple M4 16 GB · 120 GB/s Only)

| Stack (Apple M4 16 GB) | Format | Decode | Prefill & Swap |
| :--- | :--- | ---: | :--- |
| **This Engine (v1.2.0)** | UD-IQ2_XXS · DF2 · Vision | **61.8–124.7 tok/s** | **508.1** (100K) · **0.0 MiB** swap |
| Upstream Splash 1.9.3 (same Mac) | UD-IQ2_XXS · DF2 · Vision | 51.9 tok/s | 477.8 (100K) · 0.0 MiB swap |
| Upstream Splash ([docs](https://github.com/incoai/splash/blob/main/docs/performance.md#smaller-ggufs-on-16-gb-macs)) | UD-Q2_K_XL · DF2 · Vision | 31–42 tok/s | ~503 (3.4K) · 29–39% experts |
| llama.cpp b13007 ([report](https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/)) | UD-IQ2_XXS Metal | ~30.0 tok/s | 264 (14K) · **11.8 GB** swap |
| llama.cpp b13132 ([report](https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/)) | UD-IQ2_XXS Metal | 25.0–25.5 tok/s | 267–286 · **3.0–3.8 GB** swap |
| Ollama / MLX 4-bit / LM Studio | Q4_K_M / 4-bit (25–35 GB) | Exceeds 16 GB | No verified 0-swap 16 GB run |

<sub>*M4 Pro (273 GB/s) and M4 Max (546 GB/s) benchmarks are intentionally excluded to preserve strict same-bandwidth comparisons.*</sub>

---

## Key Optimizations

- **Apple9 Half-Group `simdgroup_matrix` MoE Decode & Single-Stage Prefill (`moe_gguf.metal`, `moe_gguf_expert_tile.h`, `moe_fragments.metal`):** Replaces 8-row MPP `matmul2d` GGUF MoE decode tiles with a `4 KiB` threadgroup half-group `simdgroup_matrix` path (`dequant16`, removing partial-tile TG stalls for **-3.3% to -7.2%** pooled decode kernel time) and introduces single-stage `6 KiB` gate/up + shared codebook table (`9 KiB` down) Apple9 MoE prefill fragments (**-3.1%** at 64–128 rows, **81%** M4 BF16 peak at 2048 rows).
- **Non-Blocking Retiring SSD Read-Ahead Ring & LBA-Sorted Demand Loads (`ExpertStore.cpp`, `SsdReaders.hpp`):** Defers cancelled decode read-ahead teardown to an asynchronous retiring ring (`sweepRetiring()` + `SsdReaders::Batch::finished()`) so `HostStepRunner` never stalls on halting SSD `pread()`s, sorts multi-expert demand reads in ascending LBA order for sequential NVMe sweeps, and combines with 1→4 AIMD multi-guess staging retention, 4 KiB APFS `F_NOCACHE` alignment, and router-margin bias ranking (**2.06×** prefetched hits, **0 extra RAM**).
- **Lock-Free Host-Step Watchdog & 12 ms Decode Spin (`MetalBackend.mm`):** Replaces ~25K per-run `gateMutex` locks on `HostStepRunner` watchdog progress with acquire/release atomics, defers `steps.ran()` timing past GPU release, and extends `kHostStepSpin` to `12 ms` to cover long-context inter-layer gaps without IPC sleep — cutting total decode wall time to **17.6–17.8 s** and peak host pickup spikes by **2.5×** while holding **3.36 s** cold boot (**-27.1%** vs Stock).
- **Apple9 Prefill Roofline, Sparse NVFP4 Attention & Zero-ULP Decode Kernels:** Pairs optimal Apple9 whole/short row-group selection (`KernelSelection.cpp`), `KV_BLOCK_2` own-blocks sparse prefill above 8K tokens (`sparse_row_attention.metal`), `<= 16 KiB` sharded `block_indexer` + 32× bin-0 `radix_select`, fused 0-ULP HyperConnection Table16 norm (eliminating 81 dispatches/step), ping-pong Q8_0 decode linear, and C1 SIMD sampling while preserving Apple10 M5 `gdn_sg16` and Neural Accelerator paths.
- **Zero-Swap UMA Ceiling & Configurable `EXACT_512` Parity Harness (`RuntimeResources.hpp`, `exact_512.py`):** Honors explicit `--max-memory` overrides above the safe 8/10 GiB low-RAM UMA default, exposes `--max-memory` (default `8G`, e.g. `10G` for 100K runs) in `dev/benchmarks/exact_512.py`, and verifies **0/512** bit-exact parity against `--no-draft` AR with active vision.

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

# 3. Verify 0-draft AR (--no-draft) vs adaptive DFlash-2 EXACT_512 parity (default 8G, override via --max-memory)
python3 -m dev.benchmarks.exact_512 /path/to/prepared-qwen4-model --binary build/splash --max-memory 8G
```

Query OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`) endpoints at `http://127.0.0.1:8080`.

---

## License & Attribution

- **Engine Upstream:** Built upon [**incoai/splash**](https://github.com/incoai/splash) (`Copyright (c) 2026 Inco AI / Splash Contributors`, Apache License 2.0).
- **Model Weights & Draft (not included):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with matching DFlash-2 draft weights are distributed separately under their respective licenses.
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: retain `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Inco AI / Splash Contributors** (Apache-2.0 §4(c)-(d)).
