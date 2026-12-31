# Real distillation — what it actually takes

Written 2026-12-31. Every number below is computed from this repo, not estimated
from a blog post.

## The arithmetic that decides everything

```
dataset rows                683
total characters       1,159,261
approx tokens            289,815   (÷4 chars/token)
parameters           149,979,648

tokens per parameter        0.0019
```

For a 150M model to learn rather than memorise, the Chinchilla-style reference
is roughly **20 tokens per parameter** = **3.0 billion tokens**. We have 0.29
million. The corpus is short by a factor of about **10,000**.

Even a very aggressive small-data target — say 1 token per parameter — needs
150 million tokens, or **~350,000 examples** at the current average length
(1,698 chars). We have 683.

**This is why the last run memorised at step 650 and scored 0/24.** Not a bug.
The model has enough capacity to memorise 683 answers outright, and that is
exactly what it did.

## What "real distillation" needs, in dependency order

### 1. Fix the data ceiling — this is the whole game

| Path | Examples achievable | Licence | Cost |
| --- | --- | --- | --- |
| Regenerate all 723 prompts | ~700 validated | Apache-2.0 | 7.5 h GPU at measured 1.6 rows/min |
| Expand the question bank (gen_questions.py) to 20k prompts, teacher-answer them | ~18k validated | Apache-2.0 | ~9 days GPU at current rate |
| Use an existing permissive instruction corpus (e.g. OpenHermes-2.5, MIT) | 1M+ | MIT | download + validate only |
| Self-distil from teacher on the student's own errors | unbounded | teacher licence | iterative, GPU-bound |

The Qwen regeneration path cannot close a 10,000× gap. **Only an existing
permissively licensed corpus, or a different training objective, can.**

### 2. Pick an objective that fits the data size

Two honest options:

**A. Train the 150M at proportionally fewer parameters.** A 683-example
dataset can plausibly support ~1-3M parameters at 20 tokens/param. Training
150M on it is misallocation, not distillation.

**B. Keep 150M and change the task.** Instead of "know everything", train a
narrow skill (e.g. Python function writing from the 109 python + 104 debugging
examples). Narrow tasks tolerate small data because the output distribution is
constrained.

Everything else — more LoRA rank, longer schedules, better tokenizer — is noise
against a 10,000× data deficit.

### 3. Teacher choice (settled)

Single teacher: **`microsoft/Phi-4-mini-instruct`** (682 of 683 answers).
Qwen3.5-4B contributed 1 answer and cost 9.34 GB per session. Dropped.

### 4. Direct weight transfer is not an option — proven

`teacher audit` measures 14 mismatches across both teachers. `teacher transfer`
exits 1 by design. See `docs/TRANSFER_BLOCKED.md`. Any "weight import" added
later would be shape-matching with no function.

## What the implementation should be, concretely

1. **Data acquisition** — pick one of the four paths in §1 and commit to it.
   Without this, every other step is theatre.
2. **Validation gate** — `build_dataset.py` rules already work: closed fences,
   no truncation, Python parses. Keep them; they rejected 723 of 1,235 raw
   answers.
3. **Training with early stop on validation** — already implemented in
   `training/train_cell.py` and `train_t4.py`. Best-val checkpoint is saved; the
   final-step weights are not promoted.
4. **Benchmark on the best checkpoint, all 28 tasks, all rows present** — the
   scorer is verified (28/28 reference answers pass). The 24/28 gap from the
   last run must not recur: the answer writer closes its file and checks row
   count.
5. **Report per-task, not aggregate** — a single 0/N hides which categories are
   at floor.

## What I recommend, plainly

The 150M-on-683-rows path is exhausted. Two defensible next moves:

- **Scale the corpus with an existing MIT-licensed instruction set**, validate
  with the existing rules, and retrain. This is the only route to a model that
  answers rather than recites.
- **Or narrow the task** to Python functions and debug-fixing, where 213
  examples can genuinely teach something measurable, and report a per-category
  score.

Continuing to regenerate 723 prompts is real work but it moves 683 → ~1,100
rows: a 1.6× improvement against a 10,000× deficit. It is not the fix, and
presenting it as the fix would be dishonest.