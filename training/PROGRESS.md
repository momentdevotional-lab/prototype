# Training progress (honest, updated by hand)

Last updated: 2026-12-31 02:00 UTC (partial progress, not a finished run)

## Session history
- `dcai-gpu3`: lost early on. Its Qwen answers and checkpoints were never saved.
- `dcai-gpu4`: lost at about 22:05 UTC, when the server reported no active sessions. Last saved progress: 224 of 723 in the log. Only the first 112 regenerated answers were downloaded (`/tmp/regen_partial.jsonl`, not in the repo).
- `dcai-gpu5`: also gone at the next check (about 22:12 UTC). The server reports no active sessions, so the resume run never produced saved progress and was lost too.
- Earlier plan (for reference): started to resume. Regenerates the remaining 611 prompts (`regen_remaining.jsonl`), then merges with the 112 saved answers and continues to dataset build and training. Its log is `/content/chain.log` on the session.

- `dcai-gpu6` (about 01:37 UTC 2026-12-31): new session after you chose "Colab again, saving to Drive". The first launch stopped during the 82% model download, so the chain was relaunched detached. It restarts from the full 723 prompts, because the 112 saved answers were lost when the sandbox /tmp was cleared.

## Current run
- Session: `dcai-gpu6` (Tesla T4, 15 GB). Regeneration restarted from 0 of 723.
- Chain script: `training/distill_chain.sh` (runs on the session as `/content/distill_chain.sh`).
- Log copy: `training/runs/dcai-gpu4/chain.log` (downloaded at the 22:00 UTC check).

## Stages
1. Download Phi-4-mini-instruct (7.2 GB): DONE.
2. Regenerate 723 flagged answers, max 1024 tokens: IN PROGRESS on dcai-gpu6, about 124 of 723 at 02:00 UTC (NOT FINISHED: stages 2 to 4 still running). Batch size raised back to 8 at 01:56 (about 10 to 11 per minute, up from about 8 at batch 4). Resumed from the saved rows. Training batch also restored to 8.
3. Build verified dataset (`build_dataset.py`): NOT STARTED. Runs after stage 2.
4. Train 150M model (`train_150m.py`, 2000 steps, checkpoint every 250): NOT STARTED.

## Known gaps
- Teacher: Phi-4-mini only. Qwen3.5-4B answers were lost with the old session and must be regenerated.
- Dataset size: small (about 1,200 usable answers at most). The earlier 124-example run memorized rather than learned.
- Checkpoints: stay on the Colab session. Google Drive mounting has not been fixed. Nothing has been saved to Drive yet.
- Benchmark: not yet run on any trained model.
- No loss curve or benchmark result exists yet.
