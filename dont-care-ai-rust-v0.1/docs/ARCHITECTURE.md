# Don't Care AI — architecture target v0.1

```text
User
  |
  v
Rust application / orchestrator
  |-------------------|-------------------|
  v                   v                   v
Compact model       Web tools          Coding tools
(tokenize, infer,   (search, fetch,    (generate, explain;
 train)              extract, cite)     sandbox later)
  |                   |                   |
  +-------------------+-------------------+
                      v
             Evidence / response composer
                      v
                    Answer

Separate teaching agent:
Trigno -> reviewed JSONL datasets -> Rust validator -> model training
```

## Design principles
- Rust-only application and model implementation.
- Tool capabilities are separate from model weights.
- Web results retain source URLs and retrieval metadata.
- Deep answers distinguish sourced facts from analysis.
- Generated code must not run without an isolated sandbox.
- Trigno remains independent and supplies reviewed training data.

## 25 MB target
Treat 25 MB as a target for quantized weights only unless the product requirement is explicitly changed. Select the final architecture using exact parameter counting, serialized tensor-size calculations, and measured evaluation results. A model this small should be specialized; do not assume it matches a large general-purpose LLM.
