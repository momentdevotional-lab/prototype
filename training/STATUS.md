# Training status (updated, honest)

Done:
- Real BPE tokenizer (8192 target vocab) trained on teacher text by train_150m.py.
- 150M-parameter PyTorch model (model150m.py), 149,979,648 parameters, matching config/dcai23m.toml.
- Teacher answers for 62 repo-doc prompts from BOTH teachers (Phi-4-mini, Qwen3.5-4B).
  These 124 examples caused memorization, not a useful model. Recorded as a negative result.
- Question bank generator (gen_questions.py): Phi-4-mini writes ~1,300 unique questions
  across web design, JS/React, Python, debugging, SQL/systems, math, reasoning.
- Pipeline: gen_questions -> split (60 held out) -> teacher answers from both teachers -> train_150m.py.

Not done yet:
- Large teacher answer set and the 150M training run on it (in progress when this was written).
- Held-out scores for code, debugging, math. None reported yet.
- Checkpoints are NOT yet in Google Drive. A Colab session ending deletes files in /content.
- Model runtime tools (Linux sandbox, Chromium, web search) are not built.

Earlier note: the Rust crate in dont-care-ai-rust-v0.1 is unchanged and still has no trained weights.

## Repo fixes (this pass)
- Removed committed __pycache__ files; added training/.gitignore.
- Removed templated data (training/data/distill, make_prompts.py).
- Model init: normal(0, 0.02), scaled residual projections. Starting loss now ~9.1 (ln 8192 = 9.0).
- Tokenizer: trained once, reusable via --tokenizer.
- Removed unused imports. Rust crate: 0 warnings, 160 tests pass.
- Known limitation, unchanged: learn_from_mistakes.py checks Python syntax only, not behavior.
- web_reader.py left as-is by request (no private-address blocking yet).
