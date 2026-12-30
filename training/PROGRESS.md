# Training progress (honest, updated by hand)

Last updated: 2026-12-30 21:53 UTC (Colab time) / 03:23 IST 2026-12-31

## Current run
- Session: `dcai-gpu4` (Tesla T4, 15 GB). Earlier session `dcai-gpu3` was lost, along with its files and the partial Qwen answers.
- Chain script: `training/distill_chain.sh` (runs on the session as `/content/distill_chain.sh`).
- Log copy: `training/runs/dcai-gpu4/chain.log` (downloaded at 21:53 UTC).

## Stages
1. Download Phi-4-mini-instruct (7.2 GB): DONE.
2. Regenerate 723 flagged answers, max 1024 tokens: IN PROGRESS, 136 of 723 at 21:52 UTC, about 10 per minute. 108 of 112 checked answers pass the filters..
3. Build verified dataset (`build_dataset.py`): NOT STARTED. Runs after stage 2.
4. Train 150M model (`train_150m.py`, 2000 steps, checkpoint every 250): NOT STARTED.

## Known gaps
- Teacher: Phi-4-mini only. Qwen3.5-4B answers were lost with the old session and must be regenerated.
- Dataset size: small (about 1,200 usable answers at most). The earlier 124-example run memorized rather than learned.
- Checkpoints: stay on the Colab session. Google Drive mounting has not been fixed. Nothing has been saved to Drive yet.
- Benchmark: not yet run on any trained model.
- No loss curve or benchmark result exists yet.
