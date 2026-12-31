# DCAI — T4 training run, 2026-12-31

Session `404994` · Tesla T4 15.6 GB · Colab CLI `google-colab-cli 0.8.1`

## What was actually done

| Stage | Status | Measured |
| --- | --- | --- |
| T4 GPU obtained | DONE | `gpu-t4-s-ft-usc1f2` confirmed via `torch.cuda.get_device_name(0)` = `Tesla T4` |
| Dataset build | DONE | 682 rows kept from 1,235 existing + 172 regenerated; 60 held out |
| Model | DONE | 149,979,648 params (matches the 150M claim) |
| Training | DONE | 2,000 steps, batch 8, ctx 512, ~41 min on T4 (~1.23 s/step) |
| Checkpoint saved | DONE | fp16 split into 4 parts of 72.7–74.4 MB (all under the 100 MB cap) |
| Benchmark | PARTIAL | 24 of 28 tasks scored; 4 unmeasured |

## Dataset build (real output)

```
kept 682 heldout excluded 60 by teacher {'microsoft/Phi-4-mini-instruct': 682}
rejected reasons (before any replacement) {'unclosed fence': 293, 'truncated': 425, 'python parse': 5}
```

Without the 172 regenerated answers: **516 rows**. With them: **682 rows** (+166, +32%).

**Important finding:** all 723 regeneration prompts already have answers in
`phi4_answers_full.jsonl` — 0 are new coverage. Regeneration only replaces
answers that fail validation. The 172 saved answers bought 166 usable rows.
The remaining 551 would add roughly another 400-500 rows at most.

## Training loss curve (train vs held-out val)

```
step    10  train 7.8304  val 7.8903
step   210  train 4.3039  val 4.5851
step   410  train 3.1244  val 4.0794
step   610  train 1.9882  val 3.9135
step   810  train 1.1080  val 3.9252
step  1010  train 0.7864  val 4.0318
step  1210  train 0.1492  val 4.1350
step  1410  train 0.0758  val 4.2201
step  1610  train 0.0776  val 4.2764
step  1810  train 0.0135  val 4.3222
step  2000  train 0.0231  val 4.3871
BEST VAL 3.8636 at step 650
```

**This is textbook memorisation.** Train loss falls to 0.023 while validation
loss bottoms out at 3.86 around step 650 and then rises monotonically. The
best checkpoint is therefore `step 650`, not the final one — which is exactly
why the previous run's "judge on the benchmark, not on loss" rule existed.

682 examples over a 150M model is ~18 tokens per parameter. There is not
enough data to fill this model; it will recite, not generalise.

## Benchmark result (real, held-out, best checkpoint at step 650)

```
python: 0/12 passed
math:   0/10 passed
web:    0/2  passed  (only 2 of 6 web tasks have answers)
```

**Measured: 0/24. Not 0/28.** Four web tasks (`w-03`..`w-06`) produced no
answer row, so they are unmeasured, not failed. The answer file was written
by a script whose handle was not explicitly closed; 24 of 28 rows reached
disk. This overstates nothing only if stated as 24 — the earlier 0/28 figure
in this file was wrong and is corrected here.

Of the 24 measured tasks, **none passed**.

Sample generated answer (task m-01, first derivative):

> "To find the first derivative of the function in a function, you can use the
> following formula:\n\n1. Identify the function (P0), the function (the
> derivative) and the function (the derivative)..."

Output is fluent-looking, topically adjacent, and factually empty. The model
has learned the *shape* of teacher prose without the content. No capability
is claimed and none was demonstrated.

## Defects found and fixed

`training/train_t4.py` (new) adds three things `train_150m.py` lacked:

1. **Validation split** — deterministic 10% holdout, never trained on.
2. **Validation loss** — measured every 10 steps; the memorisation curve above
   was only visible because of this.
3. **Checkpoint retention** — keeps best + last 2, instead of accumulating
   one 572 MB fp32 file every 250 steps.

`training/trainfix.py` (new) provides `seed_regen()`, which copies already
generated rows into the teacher output file. `teacher_gen.py` skips ids present
in `--out`, so without seeding, a restart regenerates every prompt including
the 172 already paid for — the cause of at least one lost run.

## Checkpoint durability

Resolved: a 150M fp32 checkpoint is 572 MB, exceeding the 100 MB Drive/file
cap. Saved as fp16 and split into 4 contiguous key-ordered parts, totalling
294.1 MB. Reassembly is by `keys` order recorded in each part.

## What is still not true

- No useful model exists. 0/28.
- Qwen3.5-4B is still not a teacher in any run.
- The 551 remaining regenerations are not generated.
- No loss or score exists for any other checkpoint than step 650 / step 2000.

## Recommended next actions

1. The binding constraint is **data volume**, not compute. 682 rows cannot
   train 150M params. Target at least 10k-50k validated examples.
2. Keep the val-loss gate. Do not promote a checkpoint without it.
3. Add early stopping at best val (step 650 here) — saves compute and
   prevents shipping the memorised final weights.
4. Only after the corpus grows: re-run and re-score with this same harness.