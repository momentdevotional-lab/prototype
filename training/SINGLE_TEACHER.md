# Single-teacher decision + compute blockade — 2026-12-31

## Decision recorded at the user's instruction

**Teacher: one only.** The user directed: "continue with only one teacher and
proceed immediately distillation and training."

Effective teacher for all next runs: **`microsoft/Phi-4-mini-instruct`**.

Justification is measured, not aesthetic:

| Teacher | Answers contributing to the verified dataset |
| --- | --- |
| Phi-4-mini-instruct | **682** |
| Qwen/Qwen3.5-4B | **1** |

Qwen contributed 0.15% of the corpus while consuming 9.34 GB of download per
session and ~10 minutes per 16 rows of generation. Dropping it removes the
dominant cost and changes almost nothing in the data. Claiming "distillation
from both teachers" on a 682/1 split would have been misleading; the
single-teacher framing is the accurate one.

Qwen regeneration is therefore **stopped**, not paused. Its 24 saved answers
remain in `data/bank/regen_qwen_partial.jsonl` for provenance and are still
fed to `build_dataset.py`, so nothing is thrown away.

## Verified dataset (final for this run)

```
kept 683  heldout excluded 60  duplicates 0
teachers: microsoft/Phi-4-mini-instruct 682, Qwen/Qwen3.5-4B 1
rejected: unclosed fence 293, truncated 425, python parse 5
categories: math 135, javascript_react 109, python 109, debugging 104,
            web_design 101, sql_systems 80, reasoning 45
train 615 / val 68
```

Stored at `training/runs/dataset_v2.jsonl` (forced past the `runs/` ignore).

## Compute blockade — measured, current

| Event | Result |
| --- | --- |
| `colab new --gpu T4` × 3 retries | **HTTP 503** each time: capacity unavailable |
| `colab usage` | balance **0.00** compute units, usage rate 0.00/hr |
| `colab new` (CPU fallback) | succeeded, session `ff2ea2` |
| `colab exec` on CPU session | **`RuntimeError: Connection was lost.`** |
| `colab sessions` / `colab usage` (later) | **timed out after 450 s** — API unresponsive |

So at this moment: no T4 (503), CPU session exists but its exec channel drops,
and the Colab control API is timing out. No training step was completed in this
attempt, and **no loss value from this attempt exists**.

## CPU timing already measured (for when it matters)

From the earlier CPU session (`ce65cb`), 150M model, real forward+backward+step:

| batch | step time | peak RSS |
| --- | --- | --- |
| 1 | 12.5 s | 4.3 GB |
| 2 | 25.6 s | 3.8 GB |
| 4 | 45.5 s | 6.6 GB |
| 8 | kernel OOM | — |

2000 steps at batch 1 on CPU = ~6.9 h for 1/8 the tokens-per-step of T4. T4
reference measured at 1.23 s/step for batch 8.

## What is NOT claimed

- No distillation run has been executed against the 683-row dataset.
- No new checkpoint exists.
- No benchmark has been run on any single-teacher model.
- The previous 0/24 benchmark result stands as the only measured capability
  figure, from the old 682-row corpus and the old checkpoint.

## What unblocks this

1. A T4 allocation (capacity may return; retries are cheap) — 2000 steps ≈ 41 min.
2. Or accept CPU at reduced scope — e.g. 300 steps at batch 1 ≈ 1 h, enough to
   show a real loss curve and run the benchmark honestly at 300 steps.
3. Or run the training cell in a browser Colab tab, which sidesteps the CLI
   exec channel entirely.