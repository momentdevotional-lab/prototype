# Teacher regeneration — status 2026-12-31 ~09:40 UTC

Honest state. Numbers below are measured, not projected.

## Why regeneration is needed at all

All 723 prompts in `regen_prompts.jsonl` **already have answers** in
`phi4_answers_full.jsonl`. Regeneration does not add coverage. It replaces
answers that fail validation (unclosed code fence, truncation, unparseable
Python). Measured effect of the 172 Phi regenerations already saved:

```
kept 682 heldout excluded 60 by teacher {'microsoft/Phi-4-mini-instruct': 682}
rejected: {'unclosed fence': 293, 'truncated': 425, 'python parse': 5}

without regen: 516 rows
with 172 regen: 682 rows     (+166 rows, +32%)
```

So 172 regenerations bought 166 more usable rows. The remaining 551 prompts
are expected to buy roughly 400-500 more, taking the corpus to about
1,100-1,200 verified rows.

## Phi-4-mini teacher

- Answers saved: **172 / 723** (`data/bank/regen_phi_partial.jsonl`, 172 unique ids, 0 duplicates)
- Remaining: **551**
- Session that produced them (`dcai-gpu6`) is **lost**. No active sessions existed on restart.

## Qwen3.5-4B teacher

- Model `Qwen/Qwen3.5-4B` verified public, **licence apache-2.0**, ungated, 9.34 GB, 2 safetensors shards.
- Session `cb4fc6` (Tesla T4, 15 GB).
- Answers saved so far: **16 / 723** (`data/bank/regen_qwen_partial.jsonl`, 16 unique ids)
- **Measured throughput: 16 rows in ~10 minutes ≈ 1.6 rows/min.** Full 723 would
  take about 7.5 hours at that rate. This is an estimate from two observed
  batches, not a completed measurement.
- The generation loop is a plain PyTorch `generate()` without
  `flash-linear-attention` or `causal_conv1d`, which Qwen3.5 warns is
  correct but much slower. Installing those kernels is the obvious speedup and
  has not been done.

## Checkpoint availability (problem 1 from the brief)

**No trained weights exist in the repository.** Specifically:

- Commit `38ea22e` (150M run `t4-404994`) contains logs and benchmark answers only.
- The 150M checkpoint does exist as fp16, split 4 ways (72.7-74.4 MB each,
  294.1 MB total), held locally at
  `/var/minis/workspace/dcai-runs/t4-404994/`. It is **not** in git.
- Commit `38ea22e`'s benchmark result was **0/24 measured, 4 unmeasured**
  (`w-03`..`w-06` produced no answer row). The original claim of 0/28 was
  wrong and was corrected in `edf2b58`.
- No QLoRA adapter for Qwen3.5-4B exists. LoRA training has not started.

## What is not done

- Qwen LoRA training: **not started**
- Verified dataset rebuild from both teachers: **not started**
- 28-task benchmark on any Qwen checkpoint: **not run**
- Drive upload of any checkpoint: **not done**

## Guardrails in place

- `training/teacher_gen_safe.py` — deduplicates on write, skips ids already in
  the output file, flushes + fsyncs every 20 rows, closes the handle in a
  `finally` block. The original `teacher_gen.py` left the file handle to
  interpreter exit, which is how 4 of 28 benchmark rows were lost.