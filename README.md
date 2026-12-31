# GLM-5.4 EXL3 (2.0 bpw MoE + 3.0 bpw Dense `mcg`) + DFlash2 on 1x Apple M5 Ultra (512 GB)

- **Live Qualification Dossier:** [Run `20261231-001707-logic`](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-001707-logic/) | [Target History](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/)
- **Hugging Face Weights:** [`BobClawblaw/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg`](https://huggingface.co/BobClawblaw/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg) (pinned weight revision `cc16377f5af5fc192c9af1a205ae33254554b3e7`, quantized from [`zai-org/GLM-5.4-BF16`](https://huggingface.co/zai-org/GLM-5.4-BF16) @ `a546af7b525a`)
- **Speculative Drafter:** [`Inferact/GLM-5.4-DFlash2`](https://huggingface.co/Inferact/GLM-5.4-DFlash2) @ `395bae955efe` (loaded as Q8 SK=4 via `TF_GLM_LOOP_DFLASH2_QUANT=q8`, `2,018 MiB`, `4.01 ms/block`)
- **Engine:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/glm54-fitq2-dflash2-fast) branch `feat/glm54-fitq2-dflash2-fast`, commit `e5f1109a4b` (native Metal 4 NAX)
- **Official Lossless Baseline Reports (2x Apple M5 Ultra 512 GB TB5 RDMA):** [Official MXFP8](https://recipes.c21r.com/target/glm54-mxfp8-2x-m5-ultra-rdma/) | [Official MXFP8 + DFlash2](https://recipes.c21r.com/target/glm54-mxfp8-dflash2-2x-m5-ultra-rdma/)

## Overview

This recipe serves **GLM-5.4** (754B total parameters, 78 physical / 106 effective looped layers, DSA sparse MLA + Cycle-1 SWA, 256-expert MoE, 24L ViT vision tower) on a **single Apple M5 Ultra (512 GB unified memory)** at 131,072 context with `188.0 GiB` total wired memory (`58%` free RAM), loading in `7.4s` warm.

Key engine and quantization choices (`e5f1109a4b`):

- **Uniform 2.0 bpw MoE + 3.0 bpw Dense (`mcg` codebook, SK=4 `gate_up` + SK=2 `down`):** Quantizing with the 4-op `mcg` codebook removes the Apple M5 Ultra INT32 decode ALU bottleneck and saturates DRAM bandwidth (~929 GB/s routed `gate_up` with SK=4 4-step quad bursts, ~868 GB/s routed `down` with SK=2 64-thread groups). Uniform `2.0 bpw` across all `38,912` routed MoE matrices eliminates mixed-bit bucket fragmentation (`171.89 GiB` single-class NAX MoE), paired with `3.0 bpw` dense/attention/shared (`5.98 GiB`, Split-K `ks=5` `q_a`/`sh_gu` and `ks=2` `o_proj`), `6.0 bpw` `lm_head` (`42.82 dB` H-SNR), `2.0 bpw` MTP Layer 78, and verbatim BF16 vision/`kv_a`/indexer/router/norms/embeddings.
- **Load-time OCP MXFP8 `kv_b` + software-pipelined fused `v_up + o_proj rot_in`:** Repacks `kv_b_proj` weights to OCP MXFP8 at load (`1.11 GiB`, matching upstream `GLM-5.4-MXFP8`), while keeping `kv_a` and indexer projections verbatim BF16 to preserve KV latent and RoPE key accuracy. Fused `gl_nax_mla_v_up_mxfp8_m8_rot_sk2` eliminates the standalone `o_proj` Hadamard rotation dispatch and barrier.
- **Pure FP32 8-split Metal 4 NAX Flash-MLA BF16 decode (`gl_nax_mla_attend_sk8_m32_bf16`) + 2-pass full-GPU combine/RMSNorm:** Uses `32x64x64` Metal 4 NAX tensor ops with pure FP32 partials and exact LSE merge (`gl_mla_merge_sk`), plus 2-pass full-GPU combine+residual+RMSNorm+rot_in fusions, maintaining 0-ULP bit-exact `rows=1..16` parity.
- **Overlapped Q8 SK=4 DFlash2 speculative decoding:** Overlaps `absorbRows` waves with `encodeBlock` waves in `dflash2_forward.zig`, enables `copy_first = true`, uses a concave MoE verify cost table (`42.2..82.2 ms`), and applies `greedy_pow = 1.6` tail trimming on greedy decode (leaving sampled decoding untouched) with `4/4` exact greedy parity against undrafted decoding (`32/32` tokens across 8 verify rounds of widths `1..16` with rejected drafts 0-ULP bit-exact in `tf-glm-loop-check --row-parity`).

## Comparison vs Official Lossless MXFP8 + DFlash2 (2x 512 GB M5 Ultra RDMA)

| Metric | EXL3 2.0 bpw MoE + 3.0 bpw Dense (`mcg`) + DFlash2 Q8 (1x M5 Ultra 512 GB) | Official Lossless MXFP8 + DFlash2 (2x M5 Ultra 512 GB RDMA) |
|---|---|---|
| **Live Dossier** | [`20261231-001707-logic`](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-001707-logic/) | [`20261230-041400-logic`](https://recipes.c21r.com/target/glm54-mxfp8-dflash2-2x-m5-ultra-rdma/20261230-041400-logic/) |
| **Hardware / Footprint** | 1x M5 Ultra 512 GB (`188.0 GiB` wired, `7.4s` load, 131K ctx) | 2x M5 Ultra 512 GB TB5 RDMA (65K ctx) |
| **Speculative Decode** | **51.2 tok/s** (`2.14x` vs **23.9** plain; `61.5` list, `53.1` struct, `50.4` code, `4/4` EXACT, `67.6 ms/rnd`) | **16.7 tok/s** (`2.35x` vs **7.1** plain, `4/4` EXACT, `272.5 ms/rnd`) |
| **Cold Prefill (4.4K / 17.5K / 35K)** | **379.9 / 329.2 / 284.0 tok/s** (`11.56s / 53.28s / 123.17s`) | **43.6 / 41.8 / 40.7 tok/s** (`100.75s / 418.71s / 859.42s`) |
| **Logic Gate (Off / On)** | **9/10** (`51.7 tok/s`, peak `63.1`) / **10/10** (**`58.2 tok/s`**, peak **`67.5`**, 0 leaks) | **10/10** (`15.0 tok/s`) / **10/10** (`16.6 tok/s`, 0 leaks) |
| **MMLU-57 / GSM8K-50 (Off)** | **50/57 (87.7%)** @ `35.2 tok/s` / **49/50 (98.0%)** @ **`53.1 tok/s`** | **50/57 (87.7%)** @ `10.4 tok/s` / **50/50 (100.0%)** @ `16.0 tok/s` |
| **Built-in Vision (`24L ViT`)** | **6/6 (100.0%)** (`14.3 tok/s`, `10.8s`) | **6/6 (100.0%)** (`3.3 tok/s`) |
| **Hermes Multi-Turn Agentic** | **PASS (`320.9s`)** (`4/4` modules, `0` repeats, `318.9 tok/s` T1) | **PASS (`2,513.3s`)** (`4/4` modules, `0` repeats, `38.9 tok/s` T1) |
| **Structured / Tools** | **18/18** (`12/12` parity) / **5/5** | **18/18** (`12/12` parity) / **5/5** |

## Quick Start

### 1. Build TensorFold (`e5f1109a4b`, Zig 0.17.0)

```bash
git clone -b feat/glm54-fitq2-dflash2-fast https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold
git checkout e5f1109a4b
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

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/) | [Run `20261231-001707-logic` Dossier](https://recipes.c21r.com/target/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/20261231-001707-logic/)

- **Thinking Off** (`max_tokens=16,384`): **9/10 (90.0%)** | **51.7 tok/s** | 3,077 completion tokens | 59.6s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **58.2 tok/s** | 6,272 completion tokens | 10,576 reasoning chars | 107.7s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 45.5 tok/s, 11.74s, 534 tok) | **PASS** (`3`, 48.5 tok/s, 15.70s, 761 tok, 2,215c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 52.1 tok/s, 4.51s, 235 tok) | **PASS** (`C`, 55.1 tok/s, 7.88s, 434 tok, 1,122c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 57.1 tok/s, 8.42s, 481 tok) | **PASS** (`Bob`, 58.8 tok/s, 12.35s, 727 tok, 1,530c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 55.5 tok/s, 5.64s, 313 tok) | **PASS** (`Delta`, 63.8 tok/s, 8.44s, 539 tok, 820c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 50.3 tok/s, 2.01s, 101 tok) | **PASS** (`25`, 67.5 tok/s, 6.80s, 459 tok, 250c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 63.1 tok/s, 4.15s, 262 tok) | **PASS** (`23`, 64.5 tok/s, 9.31s, 600 tok, 855c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 56.1 tok/s, 4.88s, 274 tok) | **PASS** (`68`, 64.3 tok/s, 14.28s, 918 tok, 1,073c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 48.3 tok/s, 10.59s, 511 tok) | **PASS** (`21`, 48.8 tok/s, 15.43s, 753 tok, 1,629c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **FAIL** (`38`, 47.6 tok/s, 3.45s, 164 tok) | **PASS** (`58`, 63.9 tok/s, 11.21s, 716 tok, 679c think) | **+thinking fixed** | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 48.3 tok/s, 4.18s, 202 tok) | **PASS** (`100`, 58.0 tok/s, 6.29s, 365 tok, 403c think) | both pass | [Before/After](https://recipes.c21r.com/logic/glm54-exl3-2p0bpw-dense3bpw-dflash2-m5-ultra/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **51.2 tok/s** vs Undrafted **23.9 tok/s** (**2.14x** speedup) | Greedy parity **4/4** exact | Engine **3.46 tok/round**, 64% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 39.7 | 23.9 | **1.66x** | 0.54s | **EXACT** (`53d7dc770a13`) |
| `code` | 50.4 | 23.9 | **2.11x** | 0.56s | **EXACT** (`8554474c8f47`) |
| `structured` | 53.1 | 23.9 | **2.22x** | 0.55s | **EXACT** (`abb93a1e0002`) |
| `list` | 61.5 | 23.9 | **2.57x** | 0.55s | **EXACT** (`b3524abeee07`) |

### built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **14.3 tok/s** | 155 completion tokens | 10.8s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 14.7 tok/s, 1.49s, 22 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 10.2 tok/s, 1.38s, 14 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 17.2 tok/s, 1.98s, 34 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 14.8 tok/s, 1.82s, 27 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 15.5 tok/s, 1.94s, 30 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 12.6 tok/s, 2.22s, 28 tok) |

### checks

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 21455 tokens; turn1 11977 tok @ 318.9 tok/s (37.555s), warm cache 0.0% (avg ttft 55.46s), 320.9 s |
| gsm8k | gsm8k (thinking off): 49/50 (98.0%); 0 errors, 0 cut, 53.1 tok/s (159s) |
| mmlu | mmlu (thinking off): 50/57 (87.7%, 57 subj x 1); 0 errors, 0 cut, 35.2 tok/s (179s) |
| prefill | 4392 tokens 379.9 tok/s (11.562 s), 17538 tokens 329.2 tok/s (53.282 s), 34980 tokens 284.0 tok/s (123.169 s) |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## License

Model weights are governed by the [GLM-5.4 License](LICENSE). Recipe scripts and documentation follow the same terms.
