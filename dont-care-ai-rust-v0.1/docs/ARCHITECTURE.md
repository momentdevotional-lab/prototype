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

## Quantized weight budget

The previous 25 MB target does not cover the upgraded 150M model. The current
160 MB target leaves room for int8 row scales as well as the quantized weights.
Serialized sizes should be measured from a written checkpoint; a model this
small should be specialized and is not equivalent to a large general-purpose
LLM.

## 150M decoder configuration

`config/dcai23m.toml` and the Rust model defaults use the existing 8,192-token
byte-level BPE vocabulary with tied input/output embeddings, 1,024-token RoPE
context, RMSNorm, SwiGLU, 24 decoder layers, width 512, 8 query heads, and 4 KV
heads. Each query head shares a KV head with one other query head.

The exact count is 4,194,304 embedding parameters + 24 × 6,075,392 parameters
per layer + 1,024 final-normalization parameters = **150,004,736**. The layer
count includes 786,432 attention weights, 5,286,912 SwiGLU weights, and 2,048
normalization parameters. RoPE adds no learned position table.

At f32, model weights occupy 600,018,944 bytes. Training also needs a gradient
and two AdamW moment tensors, for a minimum of 2,400,075,776 bytes before
activations, logits, temporary matrices, or checkpoint buffers. These are
tensor-size calculations, not a measured peak-memory or throughput claim.
No pretrained 150M checkpoint is included.
