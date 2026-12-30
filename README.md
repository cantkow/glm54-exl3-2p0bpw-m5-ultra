# GLM-5.4 EXL3 (2.0 bpw MoE + 3.0 bpw Dense `mcg`) + DFlash2 on 1x Apple M5 Ultra (512 GB)

- **Live Qualification Dossier:** [Run `20261230-180340-logic`](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261230-180340-logic/) | [Target History](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/)
- **Hugging Face Weights:** [`BobClawblaw/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg`](https://huggingface.co/BobClawblaw/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg) (pinned weight revision `cc16377f5af5fc192c9af1a205ae33254554b3e7`, quantized from [`zai-org/GLM-5.4-BF16`](https://huggingface.co/zai-org/GLM-5.4-BF16) @ `a546af7b525a`)
- **Speculative Drafter:** [`Inferact/GLM-5.4-DFlash2`](https://huggingface.co/Inferact/GLM-5.4-DFlash2) @ `395bae955efe` (loaded as Q8 SK=4 via `TF_GLM_LOOP_DFLASH2_QUANT=q8`, `2,018 MiB`, `3.83 ms/block`)
- **Engine:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/glm54-exl3-dflash2-fast) branch `feat/glm54-exl3-dflash2-fast`, commit `4714e97d04` (native Metal 4 NAX)
- **Official Lossless Baseline Reports (2x Apple M5 Ultra 512 GB TB5 RDMA):** [Official MXFP8](https://recipes.c21r.com/target/glm54-mxfp8-2x-m5-ultra-rdma/) | [Official MXFP8 + DFlash2](https://recipes.c21r.com/target/glm54-mxfp8-dflash2-2x-m5-ultra-rdma/)

## Overview

This recipe serves **GLM-5.4** (754B total parameters, 78 physical / 106 effective looped layers, DSA sparse MLA + Cycle-1 SWA, 256-expert MoE, 24L ViT vision tower) on a **single Apple M5 Ultra (512 GB unified memory)** at 131,072 context with `188.0 GiB` total wired memory (`58%` free RAM), loading in `9.5s` warm.

Key engine and quantization choices:

- **Uniform 2.0 bpw MoE + 3.0 bpw Dense (`mcg` codebook):** Quantizing with the `mcg` codebook (4 ALU ops/weight vs 8 for `mul1`) removes the Apple M5 Ultra INT32 decode ALU bottleneck and saturates DRAM bandwidth (~718 GB/s routed `gate_up`, ~673 GB/s routed `down`). Uniform `2.0 bpw` across all `38,912` routed MoE matrices eliminates mixed-bit kernel bucket fragmentation (`171.89 GiB` single-class NAX MoE), paired with `3.0 bpw` dense/attention/shared (`5.98 GiB`), `6.0 bpw` `lm_head` (`42.82 dB` H-SNR), `2.0 bpw` MTP Layer 78, and verbatim BF16 vision/`kv_a`/router/norms/embeddings.
- **Load-time OCP MXFP8 `kv_b`:** Repacks `kv_b_proj` weights to OCP MXFP8 at load (`1.11 GiB`), cutting MLA Q-absorb and V-up bandwidth by 1.6x with 0-ULP verify parity.
- **16-split Metal 4 NAX Flash-MLA BF16 decode (`gl_nax_mla_attend_sk_bf16`):** Replaces scalar single-pass BF16 MLA decode with 16-split Metal 4 NAX tensor ops (`16x64x32` QK and PV) + exact FP32 LSE merge (`gl_mla_merge`), cutting 106-layer decode MLA time at 2,048+512 keys from `125.9 ms` to `19.6 ms` (`r=8`) and `9.8 ms` (`r=1`) while maintaining 0-ULP bit-exact `rows=1..16` parity.
- **Q8 SK=4 DFlash2 speculative decoding:** Runs `Inferact/GLM-5.4-DFlash2` in `3.83 ms` per 8-token draft block with calibrated 2.0 bpw verify window costs and `4/4` exact greedy parity against undrafted decoding (`80/80` tokens across 17 verify rounds of widths `1..16` with rejected drafts bit-exact in `tf-glm-loop-check --row-parity`).

## Comparison vs Official Lossless MXFP8 + DFlash2 (2x 512 GB M5 Ultra RDMA)

| Metric | EXL3 2.0 bpw MoE + 3.0 bpw Dense (`mcg`) + DFlash2 Q8 (1x M5 Ultra 512 GB) | Official Lossless MXFP8 + DFlash2 (2x M5 Ultra 512 GB RDMA) |
|---|---|---|
| **Live Dossier** | [`20261230-180340-logic`](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261230-180340-logic/) | [`20261230-041400-logic`](https://recipes.c21r.com/target/glm54-mxfp8-dflash2-2x-m5-ultra-rdma/20261230-041400-logic/) |
| **Hardware / Footprint** | 1x M5 Ultra 512 GB (`188.0 GiB` wired, `9.5s` load, 131K ctx) | 2x M5 Ultra 512 GB TB5 RDMA (65K ctx) |
| **Speculative Decode** | **47.0 tok/s** (`2.34x` vs **20.1** plain; `56.9` struct, `51.1` code, `4/4` EXACT, `83.2 ms/rnd`) | **16.7 tok/s** (`2.35x` vs **7.1** plain, `4/4` EXACT, `272.5 ms/rnd`) |
| **Cold Prefill (4.4K / 17.5K / 35K)** | **336.1 / 289.5 / 256.9 tok/s** (`13.15s / 60.64s / 136.21s`) | **43.6 / 41.8 / 40.7 tok/s** (`100.75s / 418.71s / 859.42s`) |
| **Logic Gate (Off / On)** | **10/10** (`46.0 tok/s`, peak `53.2`) / **10/10** (`51.4 tok/s`, peak `60.6`, 0 leaks) | **10/10** (`15.0 tok/s`) / **10/10** (`16.6 tok/s`, 0 leaks) |
| **MMLU-57 / GSM8K-50 (Off)** | **48/57 (84.2%)** @ `32.0 tok/s` / **48/50 (96.0%)** @ **`50.4 tok/s`** | **50/57 (87.7%)** @ `10.4 tok/s` / **50/50 (100.0%)** @ `16.0 tok/s` |
| **Built-in Vision (`24L ViT`)** | **6/6 (100.0%)** (`13.7 tok/s`, `11.1s`) | **6/6 (100.0%)** (`3.3 tok/s`) |
| **Hermes Multi-Turn Agentic** | **PASS (`350.3s`)** (`4/4` modules, `0` repeats, `290.4 tok/s` T1) | **PASS (`2,513.3s`)** (`4/4` modules, `0` repeats, `38.9 tok/s` T1) |
| **Structured / Tools** | **18/18** (`12/12` parity) / **5/5** | **18/18** (`12/12` parity) / **5/5** |

## Quick Start

### 1. Build TensorFold (`4714e97d04`, Zig 0.17.0)

```bash
git clone -b feat/glm54-exl3-dflash2-fast https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold
git checkout 4714e97d04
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

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/) | [Run `20261230-180340-logic` Dossier](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261230-180340-logic/)

- **Thinking Off** (`max_tokens=16,384`): **10/10 (100.0%)** | **46.0 tok/s** | 2,983 completion tokens | 64.8s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **51.4 tok/s** | 6,331 completion tokens | 10,619 reasoning chars | 123.2s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 41.0 tok/s, 13.26s, 543 tok) | **PASS** (`3`, 42.4 tok/s, 19.84s, 842 tok, 2,318c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 35.0 tok/s, 3.88s, 136 tok) | **PASS** (`C`, 48.7 tok/s, 10.34s, 504 tok, 1,158c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 47.0 tok/s, 9.13s, 429 tok) | **PASS** (`Bob`, 49.1 tok/s, 15.83s, 778 tok, 1,788c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 48.3 tok/s, 6.95s, 336 tok) | **PASS** (`Delta`, 53.3 tok/s, 8.88s, 473 tok, 799c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 45.3 tok/s, 2.23s, 101 tok) | **PASS** (`25`, 58.9 tok/s, 7.77s, 458 tok, 250c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 52.8 tok/s, 3.73s, 197 tok) | **PASS** (`23`, 56.9 tok/s, 9.70s, 552 tok, 661c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 53.2 tok/s, 5.43s, 289 tok) | **PASS** (`68`, 60.6 tok/s, 15.47s, 938 tok, 1,060c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 42.6 tok/s, 10.65s, 454 tok) | **PASS** (`21`, 44.7 tok/s, 17.26s, 771 tok, 1,703c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 53.2 tok/s, 5.26s, 280 tok) | **PASS** (`58`, 56.9 tok/s, 11.80s, 671 tok, 528c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 51.1 tok/s, 4.27s, 218 tok) | **PASS** (`100`, 54.3 tok/s, 6.34s, 344 tok, 354c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **47.0 tok/s** vs Undrafted **20.1 tok/s** (**2.34x** speedup) | Greedy parity **4/4** exact | Engine **3.91 tok/round**, 56% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 35.9 | 20.1 | **1.79x** | 0.54s | **EXACT** (`f89cda037c1f`) |
| `code` | 51.1 | 20.1 | **2.54x** | 0.55s | **EXACT** (`0f32ca492fff`) |
| `structured` | 56.9 | 20.1 | **2.83x** | 0.58s | **EXACT** (`59ab9f65a397`) |
| `list` | 43.9 | 20.1 | **2.18x** | 0.59s | **EXACT** (`b6efdd1d00a0`) |

### built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **13.7 tok/s** | 152 completion tokens | 11.1s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 13.9 tok/s, 1.58s, 22 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 10.0 tok/s, 1.41s, 14 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 15.0 tok/s, 2.00s, 30 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 14.4 tok/s, 1.88s, 27 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 15.3 tok/s, 1.96s, 30 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 13.0 tok/s, 2.23s, 29 tok) |

### checks

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 21531 tokens; turn1 12049 tok @ 290.4 tok/s (41.488s), warm cache 0.0% (avg ttft 60.46s), 350.3 s |
| gsm8k | gsm8k (thinking off): 48/50 (96.0%); 0 errors, 0 cut, 50.4 tok/s (170s) |
| mmlu | mmlu (thinking off): 48/57 (84.2%, 57 subj x 1); 0 errors, 0 cut, 32.0 tok/s (189s) |
| prefill | 4418 tokens 336.1 tok/s (13.145 s), 17558 tokens 289.5 tok/s (60.643 s), 34997 tokens 256.9 tok/s (136.206 s) |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## License

Model weights are governed by the [GLM-5.4 License](LICENSE). Recipe scripts and documentation follow the same terms.
