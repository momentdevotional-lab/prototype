# proof

Working repository for the **TRIGNO → DON'T CARE AI** project.

## Contents

| Path | Description |
| --- | --- |
| [`TRIGNO.md`](TRIGNO.md) | The TRIGNO master instruction — mission, teaching strategy, dataset engineering, distillation module and project rules. |
| [`dont-care-ai-rust-v0.1/`](dont-care-ai-rust-v0.1) | The Rust v0.1 scaffold for DON'T CARE AI (Cargo project, architecture docs, config, module skeletons). |

## Ground rules carried by this repo

- Rust only — no Python/JavaScript/Node in the model implementation or training pipeline.
- ~25 MB target for serialized student weights.
- Quality over quantity in datasets; provenance tracked per example.
- Never overwrite the last known-good checkpoint; never promote a regression.
- Success is measured by demonstrated capability, not file size or API call count.

TEACH CAREFULLY. TRAIN SYSTEMATICALLY. TEST RIGOROUSLY. IMPROVE CONTINUOUSLY.
