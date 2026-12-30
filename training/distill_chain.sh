#!/bin/sh
set -e
cd /content
echo "[1] download phi4-mini $(date)"
python -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/Phi-4-mini-instruct', local_dir='/content/models/phi4-mini', allow_patterns=['*.json','*.safetensors','*.model','*.txt','tokenizer*'])"
echo "[2] regenerate 723 flagged answers $(date)"
python teacher_gen.py --model /content/models/phi4-mini --prompts /content/regen_prompts.jsonl --out /content/regen_phi.jsonl --batch 8 --max-new 1024 --name microsoft/Phi-4-mini-instruct
echo "[3] build verified dataset $(date)"
python build_dataset.py --answers /content/phi4_answers_full.jsonl --regen /content/regen_phi.jsonl --questions /content/questions.jsonl --train-questions /content/q_train.jsonl --out /content/train_verified.jsonl
echo "[4] train 150M $(date)"
mkdir -p /content/ckpt150
python train_150m.py --data /content/train_verified.jsonl --out /content/ckpt150 --steps 2000 --batch 8 --ctx 512 --save-every 250
echo "[DONE] $(date)"
