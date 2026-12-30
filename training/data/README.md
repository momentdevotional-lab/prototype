# Training data (status)

- `bank/questions.jsonl`: 1,295 unique teacher-written questions (Phi-4-mini). COMPLETE. Not human-verified.
- `bank/phi4_answers_PARTIAL.jsonl`: Phi-4-mini answers for the first questions of the bank. PARTIAL snapshot; the full run continues on the GPU. Answers are NOT checked for correctness.
- `real/train_prompts.jsonl`, `real/eval_prompts.jsonl`: 62 train / 9 eval prompts from the repo's docs.
- `real/teacher_real.jsonl`: Phi-4-mini answers for the 62 real prompts. COMPLETE.

Qwen3.5-4B answers: not yet generated. Held-out evaluation: not yet run.
