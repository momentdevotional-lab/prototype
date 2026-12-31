# Handoff prompt — Don't Care AI, distillation and training

Copy everything below the line into the next agent.

---

Continue the Don't Care AI project. Read the repository before doing anything.
Never claim a result you did not measure. If a number is an estimate, say so.

**Repo:** https://github.com/momentdevotional-lab/prototype (branch `main`)
**Verified HEAD at handoff:** `17f3006`
**Goal:** real distillation and training that produces a model measurably better
than the current one, which scores **0 of 24 measured benchmark tasks**.

## Read these files first (in this order)

1. `training/DISTILLATION_REALITY.md` — **the decisive document.** Contains the
   arithmetic that governs every decision below.
2. `docs/TEACHER_AUDIT.md` — repository audit, both parameter counts, what works.
3. `docs/TRANSFER_BLOCKED.md` — why weight transfer is impossible (14 measured
   mismatches). Do not attempt tensor copying.
4. `training/PROGRESS.md` — the last measured run: loss curve, 0/24 score.
5. `training/SINGLE_TEACHER.md` — the teacher decision and the compute blockade.

## Verified state you inherit (do not re-derive)

| Item | Value | Where |
| --- | --- | --- |
| Rust student params | **150,004,736** | `arch.rs::TARGET_PARAMS`, 2 independent checks |
| PyTorch student params | **149,979,648** | measured on CPU and T4 |
| These are NOT checkpoint-compatible | separate implementations | `docs/TEACHER_AUDIT.md` |
| Verified dataset | **683 rows**, 0 duplicates, 60 held out | `training/runs/dataset_v2.jsonl` |
| Teacher mix | Phi-4-mini **682**, Qwen3.5-4B **1** | same file |
| Regenerated answers | Phi 172/723, Qwen 24/723 | `data/bank/regen_*_partial.jsonl` |
| Rust tests | **216 passed, 0 failed, 5 ignored** | `cargo test` |
| Benchmark scorer | **28/28** reference answers pass | `training/eval/selftest.py` |
| Last measured score | **0/24** (4 web tasks unmeasured) | `training/PROGRESS.md` |
| Validation loss | best **3.8636 @ step 650**, then rose to 4.3871 | memorisation |

## THE governing constraint — read this twice

```
683 rows ≈ 289,815 tokens  vs  149,979,648 parameters
= 0.0019 tokens per parameter

Chinchilla-style target: ~20 tokens/param = 3.0 billion tokens
Deficit factor: ~10,000×
```

**No amount of training-loop tuning, LoRA rank, learning-rate search or longer
schedules fixes this.** The model memorises 683 answers and that is what the
0/24 score reflects.

Therefore the **first and only priority is data acquisition**. Do not start a
training run until the corpus is at least an order of magnitude larger, unless
the user explicitly chooses the narrow-task option.

## Choose exactly one data path, then execute

### Path A — existing permissive corpus (RECOMMENDED)
- Fetch a permissively licensed instruction set. **MIT / Apache-2.0 / BSD only.
  Check each source individually.**
- Candidates to verify (licence first, do not assume):
  `teknium/OpenHermes-2.5` (MIT), `HuggingFaceH4/no_robots` (MIT),
  `databricks/databricks-dolly-15k` (CC-BY-SA — **NOT acceptable**, check),
  `allenai/tulu-3-sft-mixture` (mixed — must be filtered per source).
- Run every row through `training/build_dataset.py` validation rules: closed
  code fences, no truncation, Python blocks parse. That gate rejected 723 of
  1,235 raw teacher answers, so it is not cosmetic.
- Target: **≥ 50,000 validated rows** before training.
- Retokenise with the same 8192-vocab BPE so the student config is unchanged.

### Path B — narrow the task (if GPU budget is small)
- Restrict to `python` (109) + `debugging` (104) = **213 examples**.
- Shrink the model to ~1-3M parameters so the 20-tokens/param ratio is
  realistic. Keep the same architecture, change `dim`, `layers`, `ffn` only.
- Report per-category scores, never a single aggregate.

### Path C — full regeneration (only if the user insists)
- 723 prompts at measured **1.6 rows/min on T4** = ~7.5 h uninterrupted.
- This moves 683 → ~1,100 rows: **1.6× against a 10,000× deficit.**
- State that plainly when reporting. Do not present it as the fix.
- Use `training/teacher_gen_durable.py` (id-resume, fsync every 20 rows, gzip
  snapshot to `--snapshot-dir`).

## Compute reality at handoff — verify before assuming

- `colab new --gpu T4` returned **HTTP 503 (capacity)** on four consecutive
  attempts. `colab usage` showed **0.00** compute units.
- The CPU session's `exec` channel returned `Terminated` /
  `Connection was lost` on every call. `upload` and `download` still worked.
- **Nine T4 sessions were created and five lost.** `nohup` inside `colab exec`
  does **not** outlive the kernel — that is the root cause, documented in
  `docs/SESSION_DURABILITY.md`.
- **Google Drive mount fails headlessly**: `ValueError: mount failed`. It needs
  interactive consent from a browser tab. Do not claim Drive checkpoints work
  until you have mounted it in a browser and verified a file round-trips.

**First action: check whether a GPU is reachable at all.** If not, stop and
report, rather than starting a job that cannot finish.

## Training requirements (non-negotiable)

- Split: deterministic 10% validation holdout, never trained on.
- **Validation loss every 10 steps.** Never judge on training loss.
- **Save the best-validation checkpoint**, not the last one. The last run's
  best was step 650 while the final step was step 2000 and worse.
- Early stop on validation plateau.
- Loss masked to assistant tokens (`-100` on prompt tokens) — already
  implemented in `training/train_150m.py`.
- Checkpoint durability: fp16, split under **100 MB per file** if targeting
  Drive (`ckpt-best` split 4 ways = 294.1 MB total, already proven).
- Time the first 20 steps and report the ETA before committing to a long run.

## Benchmark requirements

- `training/eval/benchmark.jsonl` has **28 tasks**. The scorer is verified.
- **A task with no answer row is UNMEASURED, not failed.** The last run wrote
  24 of 28 and was misreported as 0/28; it was 0/24 measured. The answer writer
  must close its file and assert `len(rows) == 28` before scoring.
- Report per task and per category. State the measured count.

## Rust side (do not regress)

- `cargo test` currently: **216 pass, 0 fail**. Keep it that way.
- `dont-care-ai teacher audit | status | transfer | import | distill | run` are
  wired and execute. `transfer` and `import` **refuse by design** — that is
  correct, not a bug. Do not add a tensor-copy path that shape-matches with
  projections.
- One genuine warning exists: `src/train.rs:513` — `let mut c` needs no `mut`.
- Duplication to be aware of: `checkpoint.rs` vs `checkpoint_v4.rs`,
  `train.rs` vs `train_transformer.rs`, CLI `train` vs `train2`.

## Rules

- Push every milestone to `main` immediately. `training/runs/` is gitignored —
  use `git add -f` for logs and results.
- Never write a token to a file, commit, log or chat message.
- Do not modify `web_reader.py`.
- Report with these labels: **IMPLEMENTED AND TESTED**, **IMPLEMENTED BUT NOT
  EXECUTED**, **EXECUTED AND VERIFIED**, **BLOCKED**, **NOT IMPLEMENTED**.

## The single sentence that defines success

A model that answers a held-out task it has never seen, with a benchmark score
above zero, measured on all 28 tasks, reproducible from this repository.