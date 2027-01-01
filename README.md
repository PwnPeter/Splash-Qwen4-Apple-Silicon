<h1 align="center">Splash · Qwen4 35B A3B on Apple&nbsp;Silicon</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="Apple M4 · 16 GB · 120 GB/s | Qwen4 35B A3B | Metal 4 · Adaptive DFlash-2 · Vision">
</p>

<p align="center">
  Metal 4-optimized fork of <strong>Splash</strong> for <strong>Qwen4 35B A3B</strong> on <strong>Apple Silicon</strong> (Apple9 M4 &amp; Apple10 M5), featuring <strong>zero-latency adaptive speculative decoding</strong> (<code>DFlash-2 auto/all</code> + zero-alloc suffix-copy look-ahead), <strong>94.9 MiB Metal scratch reclamation</strong> converted directly into balanced permanent <code>ExpertStore</code> slots, and pipelined GGUF startup — qualified live on a base <strong>16 GB Mac mini M4</strong> (10-core GPU, 120 GB/s) inside a strict <strong>10 GiB</strong> memory budget with <strong>0.0 MiB swap growth</strong>, hitting <strong>105.0 tok/s</strong> structured decode (<strong>+4.2%</strong> vs v1.2.0, <strong>-10.0%</strong> SSD misses), <strong>54.0 tok/s</strong> code (<strong>+4.5%</strong>), <strong>501.1 tok/s</strong> 100K prefill (<strong>+1.0%</strong>), <strong>44.3 tok/s</strong> 100K decode (<strong>+1.6%</strong>, <strong>-45 MiB</strong> peak), <strong>2.86 s</strong> ready boot (<strong>-20.9%</strong> vs Upstream), and active vision (<strong>2/2 PASS</strong>).
</p>

<p align="center">
  <a href="#zero-latency-adaptive-speculative-decoding">Adaptive DFlash-2</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 501.1 tok/s · Decode (1 user): 54.0 tok/s · Ready Boot: 2.86 s · 100K Context: 44.3 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on Apple M4 16 GB (120 GB/s Only)" width="100%"></p>

---

## Hardware & Memory Envelope Disclosure

> **Every number below was measured live on an unmodified base 16 GB Mac mini M4** (`Mac16,10`, macOS 26.5.2, Metal 4):
> - **Silicon & envelope:** Apple M4 (10-core CPU 4P+6E, 10-core GPU, **120 GB/s** unified memory, **16 GB** total UMA), stock thermal profile (`thermal_state = 0` nominal, no clock cap), strictly bounded to **`--max-memory 10G`** with **0 macOS swapouts / 0.0 MiB swap delta** across all short, 16K, 100K, and vision runs. Higher-bandwidth Macs (M4 Pro 273 GB/s, M4 Max 546 GB/s, M5) scale proportionally higher.
> - **Weights, vision & parity:** `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS` (read-only native weights, SSD-streamed routed experts + 10.7 GiB PLE table) + `incoai/Qwen4-35B-A3B-DFlash2` draft (`af4g64`, 387 MiB) + **active Vision (`mmproj`, 860 MiB, 2/2 synthetic PNG PASS)**, `--max-context 102400 --kv-format nvfp4 --state-format bf16`. Bit-exact **0/2,560** token diffs across 5 × 512-token benchmarks matching `v1.2.0` (`--no-draft` AR and `--verify-rows all`) and Upstream Splash 1.9.3 (`--verify-rows all`), plus **0/128** diffs and **needle PASS** at 16K and 100K. On `det_table`, `--no-draft` AR and `DFlash-2 all` match **0/512**; on free-form `UD-IQ2_XXS` BF16 prompts under Apple9 M4, `M=1` matvec (`--no-draft`) vs `M=8` batched GEMM (`--verify-rows all`) carries a pre-existing 1-ULP rounding divergence identical to `v1.0.0`–`v1.2.0` and Upstream Splash 1.9.3.
> - **Verification:** Full C++ CPU test suite (`make test-engine-cpu`, including `model-execution-plans`, `lookup-proposals` 11,264-case look-ahead parity, `sparse-row-store` 256-row LBA sort, and 16/16 `engine-sim`), shader-validated Metal GPU suites (`MTL_SHADER_VALIDATION=1` `qwen4-kernels` and `expert-store`), and Python tool tests PASS (**0 skipped**).

---

## Zero-Latency Adaptive Speculative Decoding

Splash pairs **`--verify-rows auto`** (online `VerifyBudget` dynamically choosing **1-row AR → 8-row DFlash-2** per step from live target GPU latency, acceptance rate, and SSD cost) with a **zero-allocation suffix-copy look-ahead** (`LookupIndex` + `needsCopyDraft()`):

- **Adaptive prose & code (`--verify-rows auto`):** Lifts code decode to **54.0 tok/s** (**+4.5%** vs v1.2.0), structured tables to **102.7 tok/s** (**+6.6%**), JSON arrays to **76.8 tok/s** (**+3.1%**), and technical prose up to **50.1 tok/s** peak (**43.1** median) while cutting SSD expert misses across every workload (**-1.6% to -9.3%**).
- **Full-block deterministic (`--verify-rows all`):** Repeatable greedy outputs (**0/2,560** diffs vs v1.2.0 and Upstream Splash 1.9.3) reaching **105.0 tok/s** on structured tables (**+4.2%**, **-10.0%** SSD misses), **77.9 tok/s** JSON (**83.6** at 4K/8G, **+10.0%** vs Upstream), **53.2 tok/s** code (**+2.1%**, **+10.7%** vs Upstream), and **44.3 tok/s** at 100K context (**+1.6%**, **-3.7%** misses).
- **DFlash-2 vs Qwen4 native MTP:** Splash drafts with **`incoai/Qwen4-35B-A3B-DFlash2`** (up to **7 tokens** per parallel forward pass, **1.99 ms** overlapped on M4), avoiding 1-token MTP stalls on 16 GB SSD-streamed weights (`0.96×` on llama.cpp).

---

## Benchmarks

### Interleaved ABBA: This Engine (`v1.3.0`) vs `v1.2.0` vs Upstream Splash 1.9.3 (Apple M4 16 GB, 10 GiB, 102,400 Context)

| Task | This Engine (v1.3.0) | v1.2.0 | Upstream Splash 1.9.3 |
| :--- | ---: | ---: | ---: |
| Prompt 100K (95.9K, cooled ABBA) | **501.1 tok/s** | 496.1 tok/s | 477.8 tok/s |
| Prompt 16K (15.4K, ABBA) | **520.7 tok/s** | 523.0 tok/s | — |
| Structured Table (`DF2 all`, 0 diffs) | **105.0 tok/s** | 100.7 tok/s | 97.5 tok/s |
| Structured Table (`DF2 auto`) | **102.7 tok/s** | 96.3 tok/s | 96.4 tok/s |
| JSON Array (`DF2 all`, 0 diffs) | **77.9 tok/s** | 77.9 tok/s | 73.2 tok/s |
| JSON Array (`DF2 auto`) | **76.8 tok/s** | 74.5 tok/s | 73.3 tok/s |
| Code (`DF2 auto`) | **54.0 tok/s** | 51.6 tok/s | 53.2 tok/s |
| Code (`DF2 all`, 0 diffs) | **53.2 tok/s** | 52.1 tok/s | 48.1 tok/s |
| Technical Prose (`DF2 all`, 0 diffs) | **39.3 tok/s** | 38.6 tok/s | 36.4 tok/s |
| Decode 100K Context (`DF2 all`, needle) | **44.3 tok/s** | 43.6 tok/s | — |
| Decode 16K Context (`DF2 all`, needle) | **40.3 tok/s** | 39.7 tok/s | — |
| Ready Boot (`serve-native` 100K, 10G) | **2.86 s** | 2.98 s | 3.61 s |
| Expert Floor / Balanced Live Slots | **5,298 / 5,452–5,834** | 5,106 / 5,254–5,702 | 5,106 / 5,254–5,702 |
| Swap Delta / Vision | **0.0 MiB · 2/2 PASS** | 0.0 MiB · 2/2 PASS | 0.0 MiB · 2/2 PASS |

<sub>*Measured on exact release binary (`splash` `5fc948167f31…`, `splash.metallib` `465b1e1a0e…`) via interleaved `A-B-B-A` against `v1.2.0` (`8663c564fe…`) and Upstream Splash 1.9.3 on the same Mac mini M4 16 GB (`120 GB/s`), `--max-context 102400 --max-memory 10G --kv-format nvfp4 --state-format bf16 --expert-file-cache off --ple-file-cache off`. Every single workload reduced SSD expert misses (**-1.6% to -10.0%**), 100K peak Metal allocation dropped **-45 MiB** (**8,914** vs **8,959 MiB**), and `Weights loaded` dropped to **1.24–1.26 s** (vs **1.36–1.44 s**).*</sub>

### Same-Silicon Community Comparison (Apple M4 16 GB · 120 GB/s Only)

| Stack (Apple M4 16 GB) | Format | Decode | Prefill & Swap |
| :--- | :--- | ---: | :--- |
| **This Engine (v1.3.0)** | UD-IQ2_XXS · DF2 · Vision | **44.3–105.0 tok/s** | **501.1** (100K) · **0.0 MiB** swap |
| Upstream Splash 1.9.3 (same Mac) | UD-IQ2_XXS · DF2 · Vision | 36.4–97.5 tok/s | 477.8 (100K) · 0.0 MiB swap |
| Upstream Splash ([docs](https://github.com/incoai/splash/blob/main/docs/performance.md#smaller-ggufs-on-16-gb-macs)) | UD-Q2_K_XL · DF2 · Vision | 31–42 tok/s | ~503 (3.4K) · 29–39% experts |
| llama.cpp b13007 ([report](https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/)) | UD-IQ2_XXS Metal | ~30.0 tok/s | 264 (14K) · **11.8 GB** swap |
| llama.cpp b13132 ([report](https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/)) | UD-IQ2_XXS Metal | 25.0–25.5 tok/s | 267–286 · **3.0–3.8 GB** swap |
| Ollama / MLX 4-bit / LM Studio | Q4_K_M / 4-bit (25–35 GB) | Exceeds 16 GB | No verified 0-swap 16 GB run |

<sub>*M4 Pro (273 GB/s) and M4 Max (546 GB/s) benchmarks are intentionally excluded to preserve strict same-bandwidth comparisons.*</sub>

---

## Key Optimizations

- **94.9 MiB Metal Scratch Reclamation → +192 Permanent Expert Slots (`Qwen4Steps.cpp`, `RuntimeArenas.hpp`, `RuntimeResources.mm`):** Bounds QSA indexer scratch (`qsaMask` and decode `qsaScores`) to the served context cap (`scratchContextTokens()`, **-62.9 MiB**) and aliases disjoint PLE `gate` / `pleConvolution` streams in-place across `ngram_embedding_gate`'s threadgroup barriers (`4× → 3×` stream slab, **-32.0 MiB**), shrinking `shared_prefill` (**691.3 → 611.2 MiB**) and `shared_decode` (**42.3 → 27.4 MiB**) without reducing context, lanes, chunks, or vision.
- **Loan-Balanced Elastic `ExpertStore` Growth & Round-Bound Hardening (`ExpertStore.cpp`):** Tracks `aboveOwnFloor()` (counting vision-loan chunks) in `growingSize()` so multi-size expert stores grow the least-resident size class first instead of stranding large-expert layers behind `2×` admission checks (**+198** balanced live slots under load, **-2.6% to -10.0%** SSD misses across 9/9 workloads), plus worst-case streaming round bounds in `commandLoads()`.
- **Pipelined GGUF Startup & Ascending-LBA PLE Prefetch (`GgufPreparation.cpp`, `SparseRowStore.cpp`):** Overlaps GGUF disk reads with Metal staging via `GgufLoadSession` (**-105 to -205 ms** weight load, **2.86 s** ready boot, **-20.9%** vs Upstream, **0 MiB** post-boot RSS delta) and sorts 256-row streamed-PLE prefetch windows in ascending file-offset order for sequential NVMe sweeps.
- **Zero-Allocation Suffix-Copy Look-Ahead (`LookupProposals.cpp`, `Runtime.cpp`):** Evaluates next-cycle draft necessity directly via `needsCopyDraft()` / `needsNextDraft()` without constructing temporary `std::vector<float>` probability curves (verified bit-identical across 11,264 test combinations).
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
- **Model Weights & Draft (not included):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with matching DFlash-2 draft weights are distributed separately under their respective licenses.
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: retain `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Inco AI / Splash Contributors** (Apache-2.0 §4(c)-(d)).
