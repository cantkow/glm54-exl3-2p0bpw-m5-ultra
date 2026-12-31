# GLM-5.4 EXL3 (2.0 bpw MoE + 3.0 bpw Dense `mcg`) + DFlash2 on 1x Apple M5 Ultra (512 GB)

- **Live Qualification Dossier:** [Run `20261231-114836-logic`](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-114836-logic/) | [Target History](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/)
- **Hugging Face Weights:** [`BobClawblaw/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg`](https://huggingface.co/BobClawblaw/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg) (pinned weight revision `cc16377f5af5fc192c9af1a205ae33254554b3e7`, quantized from [`zai-org/GLM-5.4-BF16`](https://huggingface.co/zai-org/GLM-5.4-BF16) @ `a546af7b525a`)
- **Speculative Drafter:** [`Inferact/GLM-5.4-DFlash2`](https://huggingface.co/Inferact/GLM-5.4-DFlash2) @ `395bae955efe` (loaded as Q8 SK=4 via `TF_GLM_LOOP_DFLASH2_QUANT=q8`, `2,018 MiB`, `4.04 ms/block`)
- **Engine:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/glm54-fitq2-dflash2-fast) branch `feat/glm54-fitq2-dflash2-fast`, commit `e81de4c39a` (native Metal 4 NAX)
- **Official Lossless Baseline Reports (2x Apple M5 Ultra 512 GB TB5 RDMA):** [Official MXFP8](https://recipes.c21r.com/target/glm54-mxfp8-2x-m5-ultra-rdma/) | [Official MXFP8 + DFlash2](https://recipes.c21r.com/target/glm54-mxfp8-dflash2-2x-m5-ultra-rdma/)
- **FITQ 2.0 2.0 bpw + 3.0 bpw Comparison Report:** [`cantkow/glm54-fitq2-2p0bpw-m5-ultra`](https://github.com/cantkow/glm54-fitq2-2p0bpw-m5-ultra) ([`20261231-113117-logic`](https://recipes.c21r.com/target/glm54-fitq2-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-113117-logic/))

## Overview

This recipe serves **GLM-5.4** (754B total parameters, 78 physical / 106 effective looped layers, DSA sparse MLA + Cycle-1 SWA, 256-expert MoE, 24L ViT vision tower) on a **single Apple M5 Ultra (512 GB unified memory)** at 131,072 context with `188.0 GiB` total wired memory (`58%` free RAM), loading in `27.6s` cold (`7.4s` warm).

Key engine and quantization choices (`e81de4c39a`):

- **Uniform 2.0 bpw MoE + 3.0 bpw Dense (`mcg` codebook, SK=4 `gate_up` + SK=2 `down`):** Quantizing with the 4-op `mcg` codebook removes the Apple M5 Ultra INT32 decode ALU bottleneck and saturates DRAM bandwidth (`171.89 GiB` single-class NAX MoE), paired with `3.0 bpw` dense/attention/shared (`5.98 GiB`, Split-K `ks=5` `q_a`/`sh_gu` and `ks=2` `o_proj`), `6.0 bpw` `lm_head` (`42.82 dB` H-SNR), `2.0 bpw` MTP Layer 78, and verbatim BF16 vision/`kv_a`/indexer/router/norms/embeddings.
- **Metal 4 NAX prefill acceleration (`R=2048` chunks, INT8 `W*A8` dense, FP16 `p64` MoE, NAX tensor-core DSA indexer):** Uses `R=2048` prefill chunks, Metal 4 NAX tensor-core DSA indexer scoring (`gl_nax_index_scores_h32_bf16`, cutting 34K indexer scoring from `3,015 ms` to `291 ms`), Metal 4 NAX INT8 (`W*A8`) dense prefill, and grouped FP16 `p64` MoE prefill gated at `rows >= 512` (keeping `< 512`-row prompts bit-identical to decode/verify). Raises cold prefill from `379.9 / 329.2 / 284.0 tok/s` to **`457.6 / 438.7 / 424.5 tok/s`** at `4.4K / 17.5K / 35K` tokens (`1.49x` faster at 35K).
- **DFlash2-compatible GPU prefix KV cache (`snapshot.zig`, `dflash2.zig`):** Captures and restores both target MLA/SWA/indexer KV and DFlash2 5-layer SWA-2048 ring states with `min_state = 256` and `warm_turns = false` (preventing short-prompt header pollution and queue stalls), cutting the multi-turn `agentic-hermes` benchmark from `320.9s` (`0.0%` warm cache, `55.46s` avg TTFT) to **`60.2s`** (**`5.33x` faster**, **`88.7%` warm cache**, **`5.24s` avg TTFT**).
- **Load-time OCP MXFP8 `kv_b` + fused `v_up + o_proj rot_in` + 8-split NAX Flash-MLA + overlapped Q8 SK=4 DFlash2:** Repacks `kv_b_proj` weights to OCP MXFP8 at load (`1.11 GiB`), runs pure FP32 8-split Flash-MLA (`gl_nax_mla_attend_sk8_m32_bf16`) and 2-pass full-GPU combine+residual+RMSNorm+rot_in with 0-ULP `rows=1..16` parity (`160/160` tokens across 34 verify rounds of widths `1..16`), and delivers **`51.6 vs 23.9 tok/s (2.16x)`** speculative decode with `4/4` exact greedy parity.

## Comparison vs FITQ 2.0 2.0 bpw + 3.0 bpw and Official Lossless MXFP8 + DFlash2

| Metric | EXL3 2.0 bpw MoE + 3.0 bpw Dense (`mcg`) + DFlash2 Q8 (1x M5 Ultra 512 GB) | FITQ 2.0 2.0 bpw MoE + 3.0 bpw Dense + DFlash2 Q8 (1x M5 Ultra 512 GB) | Official Lossless MXFP8 + DFlash2 (2x M5 Ultra 512 GB RDMA) |
|---|---|---|---|
| **Live Dossier** | [`20261231-114836-logic`](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-114836-logic/) | [`20261231-113117-logic`](https://recipes.c21r.com/target/glm54-fitq2-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-113117-logic/) | [`20261230-041400-logic`](https://recipes.c21r.com/target/glm54-mxfp8-dflash2-2x-m5-ultra-rdma/20261230-041400-logic/) |
| **Hardware / Footprint** | 1x M5 Ultra 512 GB (`188.0 GiB` wired, `27.6s` load, 131K ctx) | 1x M5 Ultra 512 GB (`187.9 GiB` wired, `7.7s` load, 131K ctx) | 2x M5 Ultra 512 GB TB5 RDMA (65K ctx) |
| **Speculative Decode** | **51.6 tok/s** (`2.16x` vs **23.9** plain; `61.5` list, `53.7` struct, `50.9` code, `4/4` EXACT, `3.46 tok/rnd`, `64%` accept) | **57.3 tok/s** (`2.29x` vs **25.0** plain; `70.4` struct, `58.9` list, `57.9` code, `4/4` EXACT, `3.66 tok/rnd`, `69%` accept) | **16.7 tok/s** (`2.35x` vs **7.1** plain, `4/4` EXACT, `272.5 ms/rnd`) |
| **Cold Prefill (4.4K / 17.5K / 35K)** | **`457.6 / 438.7 / 424.5 tok/s`** (`9.65s / 39.97s / 82.31s`) | **`507.1 / 487.2 / 472.6 tok/s`** (`8.72s / 35.93s / 74.00s`) | `43.6 / 41.8 / 40.7 tok/s` (`100.75s / 418.71s / 859.42s`) |
| **Hermes Multi-Turn Agentic** | **PASS (`60.2s`)** (`88.7%` warm cache, `5.24s` avg TTFT, `426.3 tok/s` T1, `4/4` modules, `0` repeats) | **PASS (`56.4s`)** (`88.7%` warm cache, `4.88s` avg TTFT, `470.9 tok/s` T1, `4/4` modules, `0` repeats) | **PASS (`2,513.3s`)** (`4/4` modules, `0` repeats, `38.9 tok/s` T1) |
| **Logic Gate (Off / On)** | **9/10** (`51.7 tok/s`, peak `63.0`) / **10/10** (`58.7 tok/s`, peak `67.4`, 0 leaks) | **10/10** (`52.8 tok/s`, peak `68.0`) / **10/10** (`58.2 tok/s`, peak `67.8`, 0 leaks) | **10/10** (`15.0 tok/s`) / **10/10** (`16.6 tok/s`, 0 leaks) |
| **MMLU-57 / GSM8K-50 (Off)** | **50/57 (87.7%)** @ `36.9 tok/s` / **49/50 (98.0%)** @ **`56.0 tok/s`** | **50/57 (87.7%)** @ **`41.4 tok/s`** / **49/50 (98.0%)** @ `54.9 tok/s` | **50/57 (87.7%)** @ `10.4 tok/s` / **50/50 (100.0%)** @ `16.0 tok/s` |
| **Built-in Vision (`24L ViT`)** | **6/6 (100.0%)** (`14.7 tok/s`, `10.6s`) | **6/6 (100.0%)** (`13.3 tok/s`, `10.0s`) | **6/6 (100.0%)** (`3.3 tok/s`) |
| **Structured / Tools** | **18/18** (`12/12` parity) / **5/5** | **18/18** (`12/12` parity) / **5/5** | **18/18** (`12/12` parity) / **5/5** |

## Quick Start

### 1. Build TensorFold (`e81de4c39a`, Zig 0.17.0)

```bash
git clone -b feat/glm54-fitq2-dflash2-fast https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold
git checkout e81de4c39a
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

For network binds (`0.0.0.0`), supply an API key via `API_KEY_FILE=/path/to/key` or `TENSORFOLD_API_KEY=...`.

## Qualification Results (`recipe-harness`)

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/) | [Run `20261231-114836-logic` Dossier](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-114836-logic/)

- **Thinking Off** (`max_tokens=16,384`): **9/10 (90.0%)** | **51.7 tok/s** | 3,077 completion tokens | 59.6s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **58.7 tok/s** | 6,758 completion tokens | 11,730 reasoning chars | 115.1s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 45.5 tok/s, 11.74s, 534 tok) | **PASS** (`3`, 49.5 tok/s, 17.62s, 872 tok, 2,218c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 51.9 tok/s, 4.53s, 235 tok) | **PASS** (`C`, 53.3 tok/s, 7.94s, 423 tok, 1,122c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 57.0 tok/s, 8.43s, 481 tok) | **PASS** (`Bob`, 58.6 tok/s, 15.57s, 912 tok, 2,197c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 55.5 tok/s, 5.64s, 313 tok) | **PASS** (`Delta`, 64.9 tok/s, 8.30s, 539 tok, 801c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 50.3 tok/s, 2.01s, 101 tok) | **PASS** (`25`, 66.2 tok/s, 6.83s, 452 tok, 250c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 63.0 tok/s, 4.16s, 262 tok) | **PASS** (`23`, 67.4 tok/s, 7.77s, 524 tok, 657c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 56.1 tok/s, 4.88s, 274 tok) | **PASS** (`68`, 67.1 tok/s, 13.76s, 924 tok, 1,068c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 48.3 tok/s, 10.57s, 511 tok) | **PASS** (`21`, 50.3 tok/s, 19.99s, 1,005 tok, 2,275c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **FAIL** (`38`, 48.1 tok/s, 3.41s, 164 tok) | **PASS** (`58`, 63.0 tok/s, 11.88s, 749 tok, 739c think) | **+thinking fixed** | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 48.2 tok/s, 4.19s, 202 tok) | **PASS** (`100`, 65.6 tok/s, 5.46s, 358 tok, 403c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **51.6 tok/s** vs Undrafted **23.9 tok/s** (**2.16x** speedup) | Greedy parity **4/4** exact | Engine **3.46 tok/round**, 64% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 40.5 | 23.9 | **1.69x** | 0.52s | **EXACT** (`53d7dc770a13`) |
| `code` | 50.9 | 23.9 | **2.13x** | 0.55s | **EXACT** (`8554474c8f47`) |
| `structured` | 53.7 | 23.9 | **2.25x** | 0.58s | **EXACT** (`abb93a1e0002`) |
| `list` | 61.5 | 23.9 | **2.57x** | 0.54s | **EXACT** (`b3524abeee07`) |

### built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **14.7 tok/s** | 155 completion tokens | 10.6s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 15.0 tok/s, 1.47s, 22 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 10.5 tok/s, 1.33s, 14 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 17.3 tok/s, 1.96s, 34 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 15.3 tok/s, 1.77s, 27 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 15.6 tok/s, 1.92s, 30 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 13.2 tok/s, 2.12s, 28 tok) |

### checks

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 21495 tokens; turn1 12015 tok @ 426.3 tok/s (28.184s), warm cache 88.7% (avg ttft 5.24s), 60.2 s |
| gsm8k | gsm8k (thinking off): 49/50 (98.0%); 0 errors, 0 cut, 56.0 tok/s (151s) |
| mmlu | mmlu (thinking off): 50/57 (87.7%, 57 subj x 1); 0 errors, 0 cut, 36.9 tok/s (173s) |
| prefill | 4414 tokens 457.6 tok/s (9.647 s), 17533 tokens 438.7 tok/s (39.967 s), 34941 tokens 424.5 tok/s (82.309 s) |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## License

Model weights are governed by the [GLM-5.4 License](LICENSE). Recipe scripts and documentation follow the same terms.
