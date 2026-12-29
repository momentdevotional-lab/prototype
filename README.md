# Don't Care AI — Rust neural-network project

This repository contains the Rust implementation of **Don't Care AI**: a decoder-only Transformer, its tokenizer, training and checkpoint pipeline, inference path, and supporting tools.

## Contents

| Path | Description |
| --- | --- |
| [`dont-care-ai-rust-v0.1/`](dont-care-ai-rust-v0.1) | Rust application, neural-network implementation, model configuration, training, inference, evaluation, and tool integrations. |

## Ground rules

- Keep the model implementation and training pipeline in Rust.
- Preserve existing project files, working features, and checkpoint compatibility.
- Track dataset provenance and keep validation data separate from training data.
- Never overwrite the last known-good checkpoint or promote a regression.
- Measure capability with held-out evaluations; parameter count and falling training loss alone do not establish intelligence.

