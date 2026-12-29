# Don't Care AI — Rust Starter v0.1

**Don't Care AI** is your independent AI model/application project. **Trigno** is a separate teaching agent.

## Included
- Dependency-free Rust CLI and byte-level BPE tokenizer
- Decoder-only causal Transformer with RoPE, RMSNorm, SwiGLU, full backward propagation, AdamW, checkpoints, and incremental generation
- JSONL corpus cleaning, train/validation split, and corpus-based training commands
- Project/module boundaries for search, coding, and Trigno dataset import
- Default configuration and architecture documentation

The default decoder configuration has 150,004,736 trainable parameters. The
repository does not include pretrained model weights; the configured model
must be trained on a local corpus. Quantized weight-size targets are estimates
until an actual checkpoint is written and measured.

## Requirements and run
Install Rust (`rustc` and `cargo`), then:

```sh
cargo run
cargo run -- --help
cargo run -- --version
cargo test
```

No third-party crates are required by this initial scaffold.

## Structure
- `src/core`: request orchestration boundary
- `src/model`: future compact model configuration/inference
- `src/search`: future web search and source retrieval
- `src/reasoning`: evidence-based deep-answer composition
- `src/coding`: coding assistance boundary; sandbox required before execution
- `src/trigno`: reviewed dataset import boundary; Trigno remains separate
- `config/default.toml`: prototype settings
- `docs/ARCHITECTURE.md`: intended architecture
- `assets/dont-care-ai-architecture.png`: project artwork and architecture overview

## Safety and upgrade rules
1. Keep model/application implementation in Rust.
2. Never execute generated code directly on the host; implement an isolated sandbox first.
3. Keep API keys out of source control.
4. Preserve configs and compatible checkpoints when upgrading.
5. Validate datasets and evaluate checkpoints before promotion.

## Next milestones
1. Implement Rust HTTP search adapter with source URLs and retrieval metadata.
2. Implement tokenizer and a tiny trainable decoder-only model.
3. Add reviewed Trigno JSONL import, validation, training and checkpoints.
4. Add sandboxed coding tools and independent evaluation.
5. Benchmark and quantize a verified model against the 25 MB target.
