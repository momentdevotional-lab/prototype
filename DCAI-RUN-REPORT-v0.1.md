# DCAI — v0.1 training restart: run report

Date: 2026-12-28 · Host: Alpine/PRoot aarch64 · rustc 1.83.0 · 8 cores · ~1.1 GB MemAvailable
Run: `cargo run -- train --out /var/minis/workspace/dcai-runs/pilot01 --steps 300 --lr 3e-4 --seed 42`

## 1. State found

The GitHub repo (`momentdevotional-lab/prototype` (this report was written when the repo was called `proof`)) contained only the scaffold:
`main.rs` + 8 module declarations, ~120 lines of executable logic, **no training
pipeline**. A second local working tree carried unwired training modules that had
never been compiled: `tensor.rs`, `bpe.rs`, `model/nn.rs`, `data.rs`,
`checkpoint.rs`, `train.rs`, `openrouter.rs`, `nn.rs` (superseded prototype).

`main.rs` declared none of them, so `cargo build` compiled a scaffold that could
not train anything. Nothing to "restart" existed in the published repo.

## 2. Changes made (all Rust-only, no dependency added)

| Change | File | Reason |
| --- | --- | --- |
| Wired `data`, `checkpoint`, `train`, `openrouter` into the crate; added `train` subcommand | `src/main.rs` | Pipeline was dead code; no entry point |
| `f32::from_le_bits` → `f32::from_bits` (2 sites) | `src/checkpoint.rs` | No such method; compile error |
| `expected_len` counted 11 matrices, the writer emits 33 (params + Adam m + v) | `src/checkpoint.rs` | `encode` aborted: "internal: encoded length mismatch" |
| Header fields read at fixed offsets 32/36/40 instead of restarting the reader at `HEADER_LEN` | `src/checkpoint.rs` | Reader consumed the first matrix record as header → garbage shapes |
| Version error message contains "incompatible version" | `src/checkpoint.rs` | Matched the test's contract |
| Manual `Debug for Loaded` | `src/checkpoint.rs` | `unwrap_err()` in tests needs the Ok type to be `Debug` |
| int8 estimate = n + rows·4 + mats·8 (f32 scales + r/c headers) | `src/checkpoint.rs` | Estimate disagreed with the real 4272-byte artifact (was 3712) |
| `mod serde_jsonish` → `pub mod` | `src/openrouter.rs` | `data.rs` needs `escape` |
| `use crate::openrouter::TEACHER_MODEL` in tests | `src/data.rs` | Undefined name in test module |
| `cfg` moved before use in `TrainReport` literal | `src/train.rs` | Borrow-after-move |
| `TMPDIR = { value = "/tmp", force = true }` | `.cargo/config.toml` | Cargo `[env]` does not override an already-set variable; the Android TMPDIR is unreadable inside PRoot, so builds failed |

`cargo test`: **26 passed, 0 failed** (was 9 passing, 7 checkpoint tests failing
plus 9 compile errors; the failing tests were real defects, not test noise).

## 3. Measured run (real numbers, no estimates)

```
seed 23 -> clean 23 (dropped 0)
split: train 17 (3373 chars, 9 categories) / val 3 / test 3
tokenizer: vocab 662, ctx 64
params            79,424
tokens seen       1,472
train loss        6.5024 -> 5.2422
val loss          6.5086 -> 5.9250
best val loss     5.7259 (step 230, promoted; previous best backed up)
checkpoint bytes  953,404  (weights + Adam m + v)
fp16 / int8 / q4  158,848 / 84,976 / 42,194 bytes
grad clip events  300 / 300
elapsed           241.0 s  (dev profile)
```

Pipeline verified end to end: BPE train/save/load → JSONL ingest → dedup/clean →
hash-grouped split → windowing → forward → causal CE → backward → grad clip →
AdamW → versioned checkpoint with CRC32 → reload + parity check → quantization
report → promotion gate. **No capability is claimed** and none was demonstrated:
79 k params on 1,472 tokens at 2.4 tokens/param is a plumbing test.

Checksum-verified reload reproduced the live model exactly (the `run` function
errors out if reconstruction differs by more than 1e-4 — it did not).

## 4. Findings that matter for the next run

1. **Gradient clipping fires on every step** (norms 70–350 against a 1.0 threshold),
   so the effective step size is reduced roughly 70–350×. The loss curve moves but
   is dominated by clipping, not by `lr`. Either the LR is an order of magnitude too
   large for this init, or `MAX_GRAD_NORM` is too aggressive. This must be resolved
   before any loss curve is interpreted as learning.
2. **One 953 KB checkpoint per 10 steps**, 36 files per 300-step run (~34 MB).
   Correct save policy, no retention policy. Add keep-best-N plus prune.
3. **Dev profile throughput ≈ 38 MFLOPS** — `--release` is required for any real run.
4. **Corpus is the binding constraint, far ahead of compute.** 23 hand-authored
   examples cannot support a useful model. Real data needs the teacher client
   (`openrouter.rs`, present) — which needs `OPENROUTER_API_KEY` and explicit
   spending approval, neither of which is in place.

## 5. Recommended next actions

1. Keep this seed run as the baseline; add checkpoint retention.
2. Diagnose the clipping: sweep `MAX_GRAD_NORM ∈ {1, 10}` and `lr ∈ {1e-4, 3e-4}` at
   fixed seed, report the real loss curves. Cheap, ~4 runs.
3. Once (2) is understood, authorize the teacher client for a small paid batch
   (a few hundred validated examples, cost recorded before the first call).
4. For a model that reaches the 25 MB target usefully, move training to a PC via
   nanoMuse Desktop — the phone can validate the pipeline, not train the model.

Nothing was pushed to `origin`. The zip artifact, `docs/ARCHITECTURE.md` and the
module boundaries are untouched.
