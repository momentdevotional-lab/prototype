# Don't Care AI — Rust Starter v0.1

**Don't Care AI** is your independent AI model/application project. **Trigno** is a separate teaching agent.

## Included in this starter
- Dependency-free Rust CLI scaffold
- Project/module boundaries for model, web search, deep answering, coding, and Trigno dataset import
- Default configuration and architecture documentation
- Architecture artwork in `assets/`

## Not implemented yet
This is a starting scaffold, not a trained AI. It does not yet contain neural-network layers, tokenizer, training/backpropagation, model weights, live web search, API clients, or a code-execution sandbox. The 25 MB figure is a target for future quantized weights, not the size of this ZIP or a guarantee of capability.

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
