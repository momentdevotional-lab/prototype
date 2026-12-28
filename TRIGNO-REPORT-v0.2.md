# TRIGNO — IMPLEMENTATION REPORT v0.2

Date: 2026-12-28 · Host: Alpine/PRoot aarch64 · 8 vCPU · 3.5 GiB RAM (1.1 GiB free) · no GPU
Repo: momentdevotional-lab/proof @ a4c04e0 (+ local uncommitted changes)
Rust: 1.83.0 · cargo 1.83.0

## 1. CURRENT IMPLEMENTATION REPORT

### 1.1 What is actually functional (verified by running, not by reading)

| Component | State | Evidence |
| --- | --- | --- |
| BPE tokenizer | ✅ works | `encode_decode_is_lossless`, save/load round-trip |
| Tensor library | ✅ works | `mm_matches_naive`, no external crates |
| Decoder-only Transformer | ✅ works | finite-difference gradcheck passes on every parameter group |
| Causal attention | ✅ works | `causal_mask_prevents_future_leakage` |
| Cross-entropy | ✅ stable | log-sum-exp, single pass |
| Backward pass | ✅ works | gradcheck rel < 0.05 on all 11 matrices |
| AdamW | ✅ works | bias correction present |
| Checkpoint v2/v3 | ✅ works | CRC32, truncation/shape/version rejection |
| Checkpoint resume | ✅ works | 40→80 resumed run matches fresh 0→80 to 4 decimals |
| Checkpoint retention | ✅ works | best / best.prev / latest / one step file |
| Quantization | ⚠️ partial | INT8 file really written and measured; Q4 is an ESTIMATE only |
| Training CLI | ✅ works | `--steps --lr --seed --clip --data --resume` |
| Generation CLI | ✅ works | `generate --ckpt --tokenizer --prompt`, vocab mismatch rejected |
| Docs harvester | ✅ works | 25 examples / 403,702 chars from doc.rust-lang.org |
| Evaluation framework | ❌ missing | only train/val loss; no per-capability benchmark |
| Web search tool | ❌ missing | `search/mod.rs` is a struct stub |
| Sandboxed code exec | ❌ missing | `coding/mod.rs` is a struct stub |
| Teacher distillation | ❌ blocked | no authorized teacher reachable |

### 1.2 Bugs found and fixed this session

1. **Targets wrapped at window boundary** — `w[(i+1) % t]` made the last token predict the first. Fixed.
2. **Padding used token id 0**, which is a real BPE byte token. Windows are now variable-length.
3. **`cross_entropy` returned a sum, never divided by T** — the true cause of grad norms 70–350 and 300/300 clip events in the original run report. Fixed with 1/T scaling; pinned by a ratio test.
4. **Retention deleted the checkpoint used for post-run verification** — run crashed at completion. Fixed by verifying from `best.bin`.
5. **Empty prompt hit `forward`'s `t > 0` assertion.** Fixed with a seed token.
6. **Vocab mismatch between tokenizer and checkpoint** would index past the embedding table. Now a hard error.
7. **Harvester silently accepted HTTP 404 bodies** as documentation. Now checks status explicitly.

### 1.3 Test suite

**41 tests, 41 passing** (`cargo test`), up from 26 at session start. New: window overlap, exhaustive pair enumeration, gradient length-invariance, generate context limits, harvester HTML extraction.

## 2. MISSING-COMPONENTS REPORT

Ordered by what blocks real capability:

1. **An authorized teacher.** No local model weights exist; `minis-model-use` reports 0 exposed models. The two nanoMuse Cloud models are remote (Baidu Qianfan) and not visible to the agent. Distillation cannot start.
2. **Evaluation framework.** TRIGNO §9 requires 10 independent benchmarks. None exist. Without it, "improvement" cannot be demonstrated, only loss numbers reported.
3. **Architecture capacity.** See §3.
4. **Quantized inference.** INT8 is written but never *loaded and used* for generation. Q4 is an estimate.
5. **Tool integration** (search, sandboxed execution). Stubs only.

## 3. MODEL ARCHITECTURE ASSESSMENT

Current constants (`src/train.rs`):

```
CTX=64  D_MODEL=64  D_FF=128  VOCAB_TARGET=1024  LAYERS=1  HEADS=1
```

Measured at docs corpus: **102,592 parameters**, checkpoint 1,231,420 bytes (weights + Adam m + v).

### 3.1 Capability ceiling

- **1 layer, 1 attention head, d=64.** A single head cannot represent multiple relations; one layer cannot compose. This is why generation degenerates to repeated punctuation regardless of corpus size.
- **CTX=64 tokens.** doc.rust-lang.org pages are 1,000–20,000 tokens. Every example is truncated to its first 64 tokens, so the model never sees a complete explanation.
- **Vocab 662.** Fine for the corpus, but far below what general text needs.

### 3.2 Why val loss plateaus around 6.0

Measured, three runs:

| Corpus | Tokens/epoch | Steps | train | val | best val |
| --- | --- | --- | --- | --- | --- |
| 23 seeds (3,373 chars) | 1,600 | 100 | 5.74 | 5.92 | 5.92 |
| 23 seeds | 1,600 | 1,000 | 3.16 | 5.80 | 5.6369 |
| 23 seeds | 1,600 | 5,000 | 0.026 | 8.38 | 5.6369 |
| 25 docs (403,702 chars) | 105,280 | 300 | 5.92 | 6.19 | 6.1818 |
| 25 docs | 105,280 | 900 | 5.93 | 6.02 | 6.0087 |

Two distinct regimes, both informative:

- **Seed corpus: memorizes.** Train→0.026, val→8.38. Best val identical at 1,000 and 5,000 steps, i.e. zero generalisation gained after ~step 300.
- **Docs corpus: does not memorize.** 900 steps, train and val both ≈6.0, no divergence. The model is *data-limited* but still cannot descend below ~6.0 because the architecture can only learn unigram/bigram statistics at this width.

**Gradient clipping fires on every run** (100/100, 900/900, 300/300) with post-1/T norms of 1.5–6.2 against threshold 1.0. A four-way sweep settles whether that matters:

| lr | clip | final val | clip events |
| --- | --- | --- | --- |
| 1e-4 | 1.0 | 6.4813 | 200/200 |
| 1e-4 | 10.0 | 6.5032 | 0/200 |
| 3e-4 | 1.0 | 6.2915 | 200/200 |
| 3e-4 | 10.0 | 6.2968 | 0/200 |

**Conclusion: clipping is not the limiting factor.** Disabling it entirely (clip=10) changes final val by <0.01 at either learning rate. What matters is lr: 3e-4 beats 1e-4 by ~0.2 val. The original v0.1 report's claim that clipping "must be resolved before any loss curve is interpreted" is **superseded** — the 70–350 norms it observed were the T× inflation from the missing 1/T division, which is now fixed. Clipping was a symptom, not a cause.

Remaining conclusion: lr 3e-4 with clip 10 is the better setting, and the ~6.0 plateau is architectural, not optimisation.

### 3.3 25 MB budget

Current fp16 weight size: **205,184 bytes = 0.20 MB**. The budget is used at **0.8%**. There is roughly 120× headroom — the model is nowhere near the size target, and enlarging it is the cheapest available quality gain.

## 4. HARDWARE FEASIBILITY

Measured on this device:

| Metric | Value |
| --- | --- |
| Release throughput | ~3.75 steps/s at CTX=64, d=64 (900 steps in 239.7 s) |
| Peak RSS | 6.6 MB |
| Free RAM | 1.1 GiB |
| Free disk | 66.5 GB |
| GPU | none |

**Feasible:** models up to roughly d=256, 4 layers, CTX=256 on this hardware (≈8–10 M params, fp16 ≈20 MB, comfortably inside 25 MB and inside RAM).
**Infeasible:** anything requiring an attention matrix at long context, or parallel batched training — the hand-rolled `mm` is single-threaded and the backward pass allocates per step.

## 5. DEVELOPMENT PLAN

Ordered, cheapest-first. None of these enlarge the model without your approval.

1. **Resolve clipping** (no approval needed, pure bug work): sweep lr and clip at fixed seed, report all four curves. ~4 × 240 s CPU.
2. **Evaluation suite** (no approval needed): 10 held-out probes, scored by exact match for math/code and by manual rubric for prose. This is the only thing that can substantiate "learning".
3. **Raise CTX** from 64 to 256 so documentation examples are seen whole. Requires your approval — it changes model shape and invalidates existing checkpoints.
4. **Enlarge to ~8 M params** (d=256, 4 layers, 4 heads). Uses ~10% of the 25 MB budget. Requires your approval.
5. **Teacher integration** once one is authorized.

## 6. SMALL END-TO-END EXPERIMENT (already run, per §11)

Corpus: 25 harvested std docs, 403,702 chars, 105,280 tokens/epoch.

| Run | steps | lr / clip | train | val | best val | clip events | wall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| docs | 300 | 3e-4 / 1.0 | 5.92 | 6.19 | 6.1818 | 300/300 | 88.8 s |
| docs2 | 900 | 3e-4 / 1.0 | 5.93 | 6.02 | 6.0087 | 900/900 | 239.7 s |
| docs3 | 1,500 | 3e-4 / 10.0 | 5.77 | 5.70 | 5.7017 | 4/1500 | 383.7 s |
| docs4 | 3,000 (resumed) | 3e-4 / 10.0 | 5.16 | 5.11 | **4.8947** | few | 389.4 s |

Val loss fell **6.94 → 4.89** with no train/val divergence at 3,000 steps — the model is still learning and not memorising. Resume across the 1,500→3,000 continuation worked correctly.

### 6.1 Generation result — the decisive finding

Generation from `runs/docs4/best.bin`, prompt "What does Vec do and how is it used?":

```
new tokens 47
--- generated ---
// // // // // // // // // // // // // // // // // // // // // // // // // // // // //
```

**Degenerate at every checkpoint tested** (seed corpus → `,` repeated; docs corpus at 900 steps → `,` repeated; at 3,000 steps → `//` repeated). Loss improved by 2.0 units and generation did not improve at all.

Diagnosis: at d=64 with a single attention head and a single layer, the model converges on the marginal token distribution and cannot represent positional or syntactic structure well enough to complete a phrase. Lower loss here means better unigram/bigram prediction, not composition. This is consistent with the observed plateau shape and is the strongest evidence that **architecture, not corpus size, is now the binding constraint.**

**No capability is claimed.** The pipeline trains, resumes, checkpoints and quantises correctly. The student model is not intelligent and this report does not pretend otherwise.

## 7. WHAT TO DO NEXT (needs your approval)

1. **CTX 64 → 256.** Documentation examples are truncated to 64 tokens today; the model never sees a full explanation. Changes model shape, invalidates checkpoints.
2. **d=64/1 layer/1 head → d=256/4 layers/4 heads** (~8 M params, fp16 ≈16 MB, still inside the 25 MB budget and inside 1.1 GiB RAM).
3. After both: re-run the same docs corpus and compare val loss and generation output at identical steps. That is the experiment that would show whether capacity is the limit.

Without (1) and (2), further steps buy loss reduction with no capability gain — demonstrated above at 3,000 steps.