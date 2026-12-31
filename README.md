# GLM-5.4 EXL3 (2.0 bpw MoE + 3.0 bpw Dense `mcg`) + DFlash2 on 1x Apple M5 Ultra (512 GB)

- **Live Qualification Dossier:** [Run `20261231-143304-logic`](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-143304-logic/) | [Target History](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/)
- **Hugging Face Weights:** [`BobClawblaw/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg`](https://huggingface.co/BobClawblaw/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg) (pinned weight revision `cc16377f5af5fc192c9af1a205ae33254554b3e7`, quantized from [`zai-org/GLM-5.4-BF16`](https://huggingface.co/zai-org/GLM-5.4-BF16) @ `a546af7b525a`)
- **Speculative Drafter:** [`Inferact/GLM-5.4-DFlash2`](https://huggingface.co/Inferact/GLM-5.4-DFlash2) @ `395bae955efe` (loaded as Q8 SK=4 via `TF_GLM_LOOP_DFLASH2_QUANT=q8`, `2,018 MiB`, `4.02 ms/block`)
- **Engine:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/glm54-fitq2-dflash2-fast) branch `feat/glm54-fitq2-dflash2-fast`, commit `f45779f447` (native Metal 4 NAX)
- **Official Lossless Baseline Reports (2x Apple M5 Ultra 512 GB TB5 RDMA):** [Official MXFP8](https://recipes.c21r.com/target/glm54-mxfp8-2x-m5-ultra-rdma/) | [Official MXFP8 + DFlash2](https://recipes.c21r.com/target/glm54-mxfp8-dflash2-2x-m5-ultra-rdma/)
- **FITQ 2.0 2.0 bpw + 3.0 bpw Comparison Report:** [`cantkow/glm54-fitq2-2p0bpw-m5-ultra`](https://github.com/cantkow/glm54-fitq2-2p0bpw-m5-ultra) ([`20261231-141642-logic`](https://recipes.c21r.com/target/glm54-fitq2-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-141642-logic/))

## Overview

This recipe serves **GLM-5.4** (754B total parameters, 78 physical / 106 effective looped layers, DSA sparse MLA + Cycle-1 SWA, 256-expert MoE, 24L ViT vision tower) on a **single Apple M5 Ultra (512 GB unified memory)** at 131,072 context (`188.0 GiB` total wired memory, `58%` free RAM), loading in `27.6s` cold (`7.4s` warm), and also supports up to `1,048,576` (1M) context with GPU prefix KV caching.

Key engine and quantization choices (`f45779f447`):

- **Uniform 2.0 bpw MoE + 3.0 bpw Dense (`mcg` codebook, dedicated `m8`/`m16` `dense_sk`):** Quantizing with the 4-op `mcg` codebook removes the Apple M5 Ultra INT32 decode ALU bottleneck and saturates DRAM bandwidth (`171.89 GiB` single-class NAX MoE), paired with `3.0 bpw` dense/attention/shared (`5.98 GiB`, dedicated `MAX_M=8` and `MAX_M=16` `dense_sk` kernels), `6.0 bpw` `lm_head` (`42.82 dB` H-SNR), `2.0 bpw` MTP Layer 78, and verbatim BF16 vision/`kv_a`/indexer/router/norms/embeddings.
- **Metal 4 NAX prefill acceleration (`R=4096` chunks, M64 Flash-MLA, Q64 NAX DSA indexer, `p128_i8_h4_mcg` SRAM ping-pong MoE):** Uses `R=4096` prefill chunks, single-TG 64-head Flash-MLA BF16 prefill (`gl_nax_mla_attend_prefill_m64_bf16`, gated at `rows >= 64`), 64x64x128 NAX DSA indexer scoring (`gl_nax_index_scores_q64_h32_bf16`, with 256-row score capping for 1M context), and vectorized `half4` TG-SRAM INT8 `h4_mcg` MoE prefill (`p64_i8` for `512..2048` rows, 16.5 KB ping-pong `p128_i8` for `> 2048` rows, `1.26x` faster MoE prefill per 2048 rows). Raises cold prefill to **`541.4 / 533.8 / 530.6 tok/s`** at `4.4K / 17.5K / 35K` tokens (`+25.0%` vs `e81de4c39a` and `1.87x` vs `e5f1109a4b` at 35K).
- **DFlash2-compatible GPU prefix KV cache (`snapshot.zig`, `dflash2.zig`):** Captures and restores both target MLA/SWA/indexer KV and DFlash2 5-layer SWA-2048 ring states with `min_state = 256` and `warm_turns = false`, completing the multi-turn `agentic-hermes` benchmark in **`51.0s`** (`6.29x` faster than uncached `320.9s`, **`88.7%` warm cache**, **`4.39s` avg TTFT**, Turn-1 `12,017` tok at **`511.4 tok/s`**).
- **Load-time OCP MXFP8 `kv_b` + confidence-gated 2-step chained DFlash2 Q8:** Repacks `kv_b_proj` weights to OCP MXFP8 at load (`1.11 GiB`), runs pure FP32 8-split Flash-MLA (`gl_nax_mla_attend_sk8_m32_bf16`) and 2-pass full-GPU combine+residual+RMSNorm+rot_in with 0-ULP `rows=1..16` parity (`160/160` tokens across 34 verify rounds of widths `1..16`), and delivers **`51.3 vs 23.8 tok/s (2.16x)`** speculative decode with `4/4` exact greedy parity and `10/10` Thinking Off + `10/10` Thinking On logic accuracy.

## Comparison vs FITQ 2.0 2.0 bpw + 3.0 bpw and Official Lossless MXFP8 + DFlash2

| Metric | EXL3 2.0 bpw MoE + 3.0 bpw Dense (`mcg`) + DFlash2 Q8 (1x M5 Ultra 512 GB) | FITQ 2.0 2.0 bpw MoE + 3.0 bpw Dense + DFlash2 Q8 (1x M5 Ultra 512 GB) | Official Lossless MXFP8 + DFlash2 (2x M5 Ultra 512 GB RDMA) |
|---|---|---|---|
| **Live Dossier** | [`20261231-143304-logic`](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-143304-logic/) | [`20261231-141642-logic`](https://recipes.c21r.com/target/glm54-fitq2-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-141642-logic/) | [`20261230-041400-logic`](https://recipes.c21r.com/target/glm54-mxfp8-dflash2-2x-m5-ultra-rdma/20261230-041400-logic/) |
| **Hardware / Footprint** | 1x M5 Ultra 512 GB (`188.0 GiB` wired, `27.6s` load, 131K ctx) | 1x M5 Ultra 512 GB (`187.9 GiB` wired, `7.7s` warm load, 131K ctx) | 2x M5 Ultra 512 GB TB5 RDMA (65K ctx) |
| **Speculative Decode** | **51.3 tok/s** (`2.16x` vs **23.8** plain; `62.0` list, `52.0` struct, `50.1` code, `4/4` EXACT, `3.51 tok/rnd`, `63%` accept) | **56.8 tok/s** (`2.28x` vs **24.9** plain; `69.9` struct, `57.9` list, `57.4` code, `4/4` EXACT, `3.66 tok/rnd`, `69%` accept) | **16.7 tok/s** (`2.35x` vs **7.1** plain, `4/4` EXACT, `272.5 ms/rnd`) |
| **Cold Prefill (4.4K / 17.5K / 35K)** | **`541.4 / 533.8 / 530.6 tok/s`** (`8.15s / 32.84s / 65.82s`) | **`575.8 / 570.2 / 564.7 tok/s`** (`7.61s / 30.64s / 62.09s`) | `43.6 / 41.8 / 40.7 tok/s` (`100.75s / 418.71s / 859.42s`) |
| **Hermes Multi-Turn Agentic** | **PASS (`51.0s`)** (`88.7%` warm cache, `4.39s` avg TTFT, `511.4 tok/s` T1, `4/4` modules, `0` repeats) | **PASS (`49.7s`)** (`88.7%` warm cache, `4.16s` avg TTFT, `550.1 tok/s` T1, `4/4` modules, `0` repeats) | **PASS (`2,513.3s`)** (`4/4` modules, `0` repeats, `38.9 tok/s` T1) |
| **Logic Gate (Off / On)** | **10/10** (`53.7 tok/s`, peak `61.5`) / **10/10** (`56.6 tok/s`, peak `69.1`, 0 leaks) | **10/10** (`55.0 tok/s`, peak `65.1`) / **10/10** (`56.6 tok/s`, peak `69.5`, 0 leaks) | **10/10** (`15.0 tok/s`) / **10/10** (`16.6 tok/s`, 0 leaks) |
| **MMLU-57 / GSM8K-50 (Off)** | **49/57 (86.0%)** @ `36.2 tok/s` / **49/50 (98.0%)** @ **`55.4 tok/s`** | **48/57 (84.2%)** @ **`40.4 tok/s`** / **49/50 (98.0%)** @ `54.2 tok/s` | **50/57 (87.7%)** @ `10.4 tok/s` / **50/50 (100.0%)** @ `16.0 tok/s` |
| **Built-in Vision (`24L ViT`)** | **6/6 (100.0%)** (`14.8 tok/s`, `10.5s`) | **6/6 (100.0%)** (`7.5 tok/s`, `8.8s`) | **6/6 (100.0%)** (`3.3 tok/s`) |
| **Structured / Tools** | **18/18** (`12/12` parity) / **5/5** | **18/18** (`12/12` parity) / **5/5** | **18/18** (`12/12` parity) / **5/5** |

## Quick Start

### 1. Build TensorFold (`f45779f447`, Zig 0.17.0)

```bash
git clone -b feat/glm54-fitq2-dflash2-fast https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold
git checkout f45779f447
zig build native -Doptimize=ReleaseFast
```

### 2. Download Weights and Drafter

```bash
hf download BobClawblaw/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg \
  --revision cc16377f5af5fc192c9af1a205ae33254554b3e7 \
  --local-dir ~/models/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg

hf download Inferact/GLM-5.4-DFlash2 \
  --revision 395bae955efe3bb37d8ad810dc7c2faf61abc1bb \
  --local-dir ~/models/GLM-5.4-DFlash2
```

### 3. Serve on `0.0.0.0:8888`

```bash
./serve_target.sh up 8888
./serve_target.sh status 8888
```

For network binds (`0.0.0.0`), supply an API key via `API_KEY_FILE=/path/to/key` or `TENSORFOLD_API_KEY=...`. For 1M context on a 512 GB M5 Ultra, pass `--context 1048576 --prompt-cache-gib 110`.

## Qualification Results (`recipe-harness`)

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/) | [Run `20261231-143304-logic` Dossier](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-143304-logic/)

- **Thinking Off** (`max_tokens=16,384`): **10/10 (100.0%)** | **53.7 tok/s** | 3,220 completion tokens | 60.0s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **56.6 tok/s** | 6,916 completion tokens | 11,911 reasoning chars | 122.2s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 48.0 tok/s, 11.91s, 571 tok) | **PASS** (`3`, 47.7 tok/s, 22.58s, 1,078 tok, 2,875c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 55.0 tok/s, 4.29s, 236 tok) | **PASS** (`C`, 47.0 tok/s, 7.77s, 365 tok, 1,077c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 56.9 tok/s, 6.59s, 375 tok) | **PASS** (`Bob`, 57.9 tok/s, 20.29s, 1,174 tok, 2,298c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 55.0 tok/s, 4.38s, 241 tok) | **PASS** (`Delta`, 62.8 tok/s, 8.31s, 522 tok, 726c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 58.0 tok/s, 2.78s, 161 tok) | **PASS** (`25`, 68.0 tok/s, 5.99s, 407 tok, 250c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 60.8 tok/s, 5.33s, 324 tok) | **PASS** (`23`, 69.1 tok/s, 8.00s, 553 tok, 661c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 61.3 tok/s, 4.41s, 270 tok) | **PASS** (`68`, 66.1 tok/s, 11.51s, 761 tok, 755c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 47.6 tok/s, 11.81s, 562 tok) | **PASS** (`21`, 48.7 tok/s, 20.27s, 987 tok, 2,228c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 61.5 tok/s, 4.51s, 277 tok) | **PASS** (`58`, 67.2 tok/s, 11.20s, 753 tok, 720c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 51.3 tok/s, 3.96s, 203 tok) | **PASS** (`100`, 50.7 tok/s, 6.23s, 316 tok, 321c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **51.3 tok/s** vs Undrafted **23.8 tok/s** (**2.16x** speedup) | Greedy parity **4/4** exact | Engine **3.51 tok/round**, 63% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 41.0 | 23.8 | **1.72x** | 0.54s | **EXACT** (`53d7dc770a13`) |
| `code` | 50.1 | 23.8 | **2.11x** | 0.57s | **EXACT** (`8554474c8f47`) |
| `structured` | 52.0 | 23.8 | **2.18x** | 0.55s | **EXACT** (`abb93a1e0002`) |
| `list` | 62.0 | 23.8 | **2.61x** | 0.55s | **EXACT** (`b3524abeee07`) |

### built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **14.8 tok/s** | 155 completion tokens | 10.5s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 14.4 tok/s, 1.53s, 22 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 10.6 tok/s, 1.32s, 14 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 17.6 tok/s, 1.87s, 33 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 15.1 tok/s, 1.79s, 27 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 15.6 tok/s, 1.93s, 30 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 14.2 tok/s, 2.04s, 29 tok) |

### checks

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 21495 tokens; turn1 12017 tok @ 511.4 tok/s (23.496s), warm cache 88.7% (avg ttft 4.39s), 51.0 s |
| gsm8k | gsm8k (thinking off): 49/50 (98.0%); 0 errors, 0 cut, 55.4 tok/s (152s) |
| mmlu | mmlu (thinking off): 49/57 (86.0%, 57 subj x 1); 0 errors, 0 cut, 36.2 tok/s (160s) |
| prefill | 4411 tokens 541.4 tok/s (8.148 s), 17530 tokens 533.8 tok/s (32.842 s), 34925 tokens 530.6 tok/s (65.822 s) |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## License

Model weights are governed by the [GLM-5.4 License](LICENSE). Recipe scripts and documentation follow the same terms.
