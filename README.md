<h1 align="center">Splash · Qwen4 35B A3B on Apple&nbsp;Silicon</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="Apple M4 · 16 GB · 120 GB/s | Qwen4 35B A3B | Metal 4 · DFlash-2 · Vision">
</p>

<p align="center">
  Metal 4-optimized fork of <strong>Splash</strong> for <strong>Qwen4 35B A3B</strong> on <strong>Apple Silicon</strong> (Apple9 M4 &amp; Apple10 M5), qualified live on a base <strong>16 GB Mac mini M4</strong> (10-core GPU, 120 GB/s) inside a strict <strong>10 GiB</strong> memory budget with <strong>0.0 MiB swap growth</strong> — hitting <strong>510.0 tok/s</strong> at 100K prefill (<strong>+6.7%</strong>, -13.2 s TTFT), <strong>56.3 tok/s</strong> single-user decode (<strong>+8.4%</strong>, <strong>65.5 tok/s</strong> peak, <strong>94.9 tok/s</strong> structured), <strong>3.88 s</strong> cold boot (<strong>-16.0%</strong>), active vision, and <strong>0/512</strong> bit-identical <code>EXACT_512</code> parity against a real 0-draft AR witness (<code>--no-draft</code>).
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 510.0 tok/s · Decode (1 user): 56.3 tok/s · Cold Boot: 3.88 s · 100K Context: 30.3 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on Apple M4 16 GB (120 GB/s Only)" width="100%"></p>

---

## Hardware & Memory Envelope Disclosure

> **Every number below was measured live on an unmodified base 16 GB Mac mini M4** (`Mac16,10`, macOS 26.5.2, Metal 4):
> - **Silicon & envelope:** Apple M4 (10-core CPU 4P+6E, 10-core GPU, **120 GB/s** unified memory, **16 GB** total UMA), stock thermal profile (`thermal_state = 0` nominal, no clock cap), strictly bounded to **`--max-memory 10G`** so macOS and background apps keep headroom with **0.0 MiB swap delta**. Larger-RAM or higher-bandwidth Macs (M4 Pro 273 GB/s, M4 Max 546 GB/s, M5) score proportionally higher.
> - **Weights, vision & verification:** `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS` (read-only weights, SSD-streamed routed experts + 10.7 GiB PLE table) + matching DFlash-2 draft + **active Vision (`mmproj`, 860 MiB, 2/2 PASS)**, `--max-context 102400 --kv-format nvfp4 --state-format bf16`, Tools PASS, 100K Needle PASS, **0/512** real 0-draft AR (`--no-draft`) vs DFlash-2 parity, **595/595** engine tests, shader-validated `draft-attention`, **2,052/2,052** kernel memory checks, **9,253** golden kernel-selection groups, and **43/43** Python tests PASS (**0 skipped**).

---

## Benchmarks

### Splash v1.0.0 vs Stock Splash 1.9.3 (Apple M4 16 GB, 10 GiB Budget, 3-Run Median)

| Task | Splash v1.0.0 | Stock 1.9.3 | Gain |
| :--- | ---: | ---: | ---: |
| Prompt 100K | **510.0 tok/s** | 477.8 tok/s | **+6.7%** |
| Prompt Short (512) | 411.2 tok/s | **414.6 tok/s** | -0.8% |
| Decode (1 user, short) | **56.3 tok/s** | 51.9 tok/s | **+8.4%** |
| Decode Warm (1 user) | **57.4 tok/s** | 51.9 tok/s | **+10.6%** |
| Decode 100K Context | **30.3 tok/s** | 30.0 tok/s | **+1.0%** |
| Structured Table (`--no-draft` parity) | **94.9 tok/s** | — | **3.2× AR** |
| JSON Array (`--no-draft` parity) | **72.6 tok/s** | — | **2.4× AR** |
| Cold Boot to Ready | **3.88 s** | 4.61 s | **-16.0%** |
| Swap Delta / Thermal | **0.0 MiB · Nominal** | 0.0 MiB · Nominal | **0 swap** |

<sub>*3 independent 5-repeat live runs on exact release build (`splash` `086281ef14…`, `splash.metallib` `2c0a465f95…`): short decode peaks at **65.5 tok/s**, 100K prefill peaks at **511.2 tok/s** (**-13.2 s** TTFT vs Stock 209.4 s), 100K decode peaks at **30.8 tok/s** (+2.6%). Single-lane concurrency (`C1`) is enforced by the MemoryGovernor on 16 GB UMA at 10 GiB cap. All parity runs pass **0/512** diffs (`AR == DFlash-2 all == DFlash-2 auto == Stock 1.9.3`).*</sub>

### Same-Silicon Community Comparison (Apple M4 16 GB · 120 GB/s Only)

| Stack (Apple M4 16 GB) | Format | Decode | Prefill & Swap |
| :--- | :--- | ---: | :--- |
| **Splash v1.0.0** (this repo) | UD-IQ2_XXS · DF2 · Vision | **56.3–94.9 tok/s** | **510.0** (100K) · **0.0 MiB** swap |
| Stock Splash 1.9.3 (same Mac) | UD-IQ2_XXS · DF2 · Vision | 51.9 tok/s | 477.8 (100K) · 0.0 MiB swap |
| Upstream Splash ([docs](https://github.com/incoai/splash/blob/main/docs/performance.md#smaller-ggufs-on-16-gb-macs)) | UD-Q2_K_XL · DF2 · Vision | 31–42 tok/s | ~503 (3.4K) · 29–39% experts |
| llama.cpp b13007 ([report](https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/)) | UD-IQ2_XXS Metal | ~30.0 tok/s | 264 (14K) · **11.8 GB** swap |
| llama.cpp b13132 ([report](https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/)) | UD-IQ2_XXS Metal | 25.0–25.5 tok/s | 267–286 · **3.0–3.8 GB** swap |
| Ollama / MLX 4-bit / LM Studio | Q4_K_M / 4-bit (25–35 GB) | Exceeds 16 GB | No verified 0-swap 16 GB run |

<sub>*M4 Pro (273 GB/s) and M4 Max (546 GB/s) benchmarks are intentionally excluded to preserve strict same-bandwidth comparisons.*</sub>

---

## Key Optimizations

- **Apple9 Prefill Roofline & Sparse NVFP4 Attention:** Adds gated MoE fragment prefill tiles (`moe_fragments.metal`, `Inputs=4`), optimal Apple9 whole/short row-group mixing (`KernelSelection.cpp`), `KV_BLOCK_2` own-blocks sparse prefill above 8K tokens (`sparse_row_attention.metal`), and `<= 16 KiB` sharded `block_indexer` with `float4` stores and 32× bin-0 `radix_select` — lifting 100K prefill **+6.7%** to **510.0 tok/s** (-13.2 s TTFT).
- **Zero-ULP Decode Kernels:** Fuses HyperConnection RMS norm + Table16 preparation (`hyper_connection.metal`, eliminating 81 dispatches per step), adds software-pipelined ping-pong Q8_0 decode linear (`linear_gguf_sgmatrix.metal`), C1 SIMD `simd_sum` sampling (`sampling.metal`), and specialized `IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`/`Q2_K`/`IQ3_S`/`IQ2` GGUF repack + `IQ3_S` INT8 MoE kernels while preserving bit-identical `draft.metal` parity.
- **Zero-Swap SSD Streaming & UMA Ceiling:** Honors explicit `--max-memory` overrides above the safe 8/10 GiB low-RAM UMA auto-default (`RuntimeResources.hpp`), pairs scan-aware ARC `ExpertStore` with allocation-free plan reuse, single-mutex batch-retired `SparseRowStore` PLE hints with ascending LBA sort, bounded `SsdReaders` wakeups, and `MemoryGovernor` soft-warning hardening — cutting cold boot **-16.0%** to **3.88 s** with **0.0 MiB** swap growth.
- **Real 0-Draft AR Witness & Verification:** Introduces `--no-draft` / `--verify-rows one` for true zero-speculation autoregressive execution alongside `dev/benchmarks/exact_512.py`, verifying **0/512** bit-identical parity between AR and DFlash-2 while keeping Vision (`mmproj`) 100% active.
- **Apple9 & Apple10 Unified Support:** Preserves Apple10 M5 16-simdgroup wide GDN decode (`gdn_sg16`) and Neural Accelerator `IQ3_S` INT8 MoE paths alongside Apple9 M4 kernels, all enabled by default with zero skipped tests.

---

## Quick Start

Requires Apple Silicon (M3 / M4 / M5), macOS 26.4+, Xcode Metal 4 toolchain, and Python 3.13+. Model weights are not included.

```bash
# 1. Build the engine binary and Metal 4 library
make build/splash build/splash.metallib

# 2. Serve Qwen4-35B-A3B on a 16 GB Mac with 100K context and active vision
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS \
  --max-memory 10G --max-context 102400 \
  --kv-format nvfp4 --state-format bf16 \
  --max-concurrent-requests 1 --port 8080

# 3. Verify 0-draft AR (--no-draft) vs DFlash-2 EXACT_512 parity
python3 -m dev.benchmarks.exact_512 /path/to/prepared-qwen4-model --binary build/splash
```

Query OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`) endpoints at `http://127.0.0.1:8080`.

---

## License & Attribution

- **Engine Upstream:** Built upon [**incoai/splash**](https://github.com/incoai/splash) (`Copyright (c) 2026 Inco AI / Splash Contributors`, Apache License 2.0).
- **Model Weights & Draft (not included):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with matching DFlash-2 draft weights are distributed separately under their respective licenses.
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: retain `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Inco AI / Splash Contributors** (Apache-2.0 §4(c)-(d)).
