# Training status (honest)

Done:
- Data: 62 real prompts from the repo's docs (`data/real/`), with teacher answers from
  Phi-4-mini-instruct (`data/real/teacher_real.jsonl`) and converted to the Rust
  `train2` schema (`dont-care-ai-rust-v0.1/data/distilled_teacher_v1.jsonl`).
- Pipeline scripts: `teacher_gen.py`, `train_student.py` (QLoRA, Qwen3.5-4B),
  `learn_from_mistakes.py` (syntax-check loop), `web_reader.py` (page reader).
- Qwen3.5-4B QLoRA run was stopped before any checkpoint was written.

Not done:
- The Rust model has NOT been trained on these teacher answers. The aborted run
  left only a partial `runs/teacher-v1` folder.
- No 200M-parameter config yet. `config/dcai23m.toml` is 150M and was not trained.
- Learning from Qwen3.5-4B outputs as a second teacher is not done.
- No web search backend yet; `web_reader.py` only reads URLs.
- Speed targets are not measured.

Next: train the Rust model on the teacher data, measure held-out loss, then grow to 200M
only if memory and time allow (f32 Adam state for 200M params is about 3.2 GB).
