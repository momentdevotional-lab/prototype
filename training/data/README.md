# Training data (status)

- `bank/questions.jsonl`: 1,295 unique teacher-written questions (Phi-4-mini). COMPLETE. Not human-verified.
- `bank/phi4_answers_full.jsonl`: Phi-4-mini answers for all 1,235 training questions. COMPLETE. Answers are NOT checked for correctness.
- `real/train_prompts.jsonl`, `real/eval_prompts.jsonl`: 62 train / 9 eval prompts from the repo's docs.
- `real/teacher_real.jsonl`: Phi-4-mini answers for the 62 real prompts. COMPLETE.

Qwen3.5-4B answers: in progress on the GPU (112 of 1,235 at the last check); will be added as `bank/qwen35_answers_full.jsonl` when complete. Held-out evaluation: not yet run.
