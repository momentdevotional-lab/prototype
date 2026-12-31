# Handoff prompt for the next agent (copy everything below the line)

---

Continue the Don't Care AI training project. Keep the work honest. Do not claim results that were not measured.

**Repo:** https://github.com/momentdevotional-lab/prototype (branch `main`). Local path `/home/user/prototype`. Latest commit: `10c104a`.

**Goal:** Train a 150M-parameter model (PyTorch, Colab T4) by distilling from Phi-4-mini. Qwen3.5-4B is also planned as a teacher but is NOT in the current run. Rust is the reference for the web research module (`dont-care-ai-rust-v0.1/src/webresearch/`, 204 tests passing).

**Current state (paused by the user at about 02:05 UTC 2026-12-31):**
- The regeneration process was STOPPED on purpose. Session `dcai-gpu6` is still alive, but no process is running on it.
- Regenerated answers: 172 of 723 saved on the session, copied to `training/data/bank/regen_phi_partial.jsonl`.
- The 723 flagged prompts are in `training/data/bank/regen_prompts.jsonl`. The remaining prompts still need answers.
- Stages not started: dataset build (`build_dataset.py`) and 150M training (`train_150m.py`, 2000 steps, batch 8, ctx 512).
- No checkpoint, trained model, or benchmark score exists yet.

**Known problems:**
- Colab sessions have been lost three times (`dcai-gpu3`, `dcai-gpu4`, `dcai-gpu5`). Files under `/content` are not durable.
- Checkpoints are NOT saved to Google Drive. The Drive connector upload limit is 100 MB per file. A 150M checkpoint must be split or shrunk (for example fp16 in parts) before upload.
- Only Phi-4-mini is used as teacher. Qwen3.5-4B answers were lost and never regenerated.
- Earlier runs with about 124 examples memorized instead of learning. Judge the model on the 28-task benchmark (`training/eval/`), not on loss.
- `training/runs/` is in `.gitignore`. Use `git add -f` for logs.
- The chain script `training/distill_chain.sh` should use batch 8 for both `teacher_gen.py` and `train_150m.py`. Do not change the batch in a way that breaks the other stages.

**Rules from the user:**
- Do not stop the training unless the user says so. Report progress and time remaining.
- Provide sign-in links in copyable form (a saved text file or code block).
- Never write a GitHub token to any file or memory. The user has pasted tokens in chat; they should be revoked.
- Do not search online for free API keys. The user supplies their own key.
- Use only permissively licensed data (MIT, Apache-2.0, BSD). Check per source.
- Do not modify `web_reader.py`.
- Stop asking questions when intent is clear. Do the work.

**Next steps, in order:**
1. Ask the user whether to restart regeneration on `dcai-gpu6` or a new session. Resume with `teacher_gen.py --batch 8 --max-new 1024`. It skips rows already in the output file.
2. Remove duplicate ids in the regen output (a restart once wrote duplicates).
3. When all 723 are done, run `build_dataset.py`, then `train_150m.py`. Time the first 20 steps and report the time remaining.
4. Solve the Drive checkpoint size limit before training saves checkpoints.
5. Run the 28-task benchmark on the checkpoint and report the scores as they are.
6. Update `training/PROGRESS.md`, commit, and push to `main` with `git add -f` for logs.
