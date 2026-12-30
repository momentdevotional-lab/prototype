"""QLoRA distillation of teacher responses into Qwen3.5-4B (student).

Loss is computed only on the assistant response tokens. Adapter checkpoints
are written every --save-steps to --out (LoRA weights are small, tens of MB).
"""
import argparse, json, os, torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          get_cosine_schedule_with_warmup)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/content/models/qwen35-4b")
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--grad-accum", type=int, default=4)
ap.add_argument("--max-len", type=int, default=1024)
ap.add_argument("--save-steps", type=int, default=25)
ap.add_argument("--rank", type=int, default=16)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

SYSTEM = ("You are an expert web developer and software engineer. Answer with complete, "
          "correct, runnable code and a concise explanation.")
tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def encode(r):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}]
    prompt_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if isinstance(prompt_ids, dict):
        prompt_ids = prompt_ids["input_ids"]
    full_text = tok.apply_chat_template(msgs + [{"role": "assistant", "content": r["response"]}],
                                        tokenize=False)
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"][: a.max_len]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels[: len(full_ids)]}

rows = [json.loads(l) for l in open(a.data) if l.strip()]
data = [encode(r) for r in rows]
print("train examples", len(data), flush=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb,
                                             device_map="cuda", torch_dtype=torch.float16)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules="all-linear")
model = get_peft_model(model, lcfg)
model.print_trainable_parameters()

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
steps_per_epoch = max(1, len(data) // (a.batch * a.grad_accum))
total = steps_per_epoch * a.epochs
sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)
scaler = torch.amp.GradScaler("cuda")

def collate(batch):
    m = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), m), tok.pad_token_id)
    lab = torch.full((len(batch), m), -100)
    att = torch.zeros((len(batch), m), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"]); lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return ids.cuda(), lab.cuda(), att.cuda()

model.train()
step, log = 0, []
import random
for ep in range(a.epochs):
    random.Random(ep).shuffle(data)
    batches = [data[i:i + a.batch] for i in range(0, len(data), a.batch)]
    for bi in range(0, len(batches) - a.grad_accum + 1, a.grad_accum):
        losses = []
        for mb in batches[bi:bi + a.grad_accum]:
            ids, lab, att = collate(mb)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / a.grad_accum
            scaler.scale(loss).backward()
            losses.append(loss.item() * a.grad_accum)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        step += 1
        mean = sum(losses) / len(losses)
        log.append({"step": step, "epoch": ep, "loss": mean})
        print(f"step {step}/{total} ep {ep} loss {mean:.4f}", flush=True)
        if step % a.save_steps == 0 or step == total:
            ck = os.path.join(a.out, f"step-{step:04d}")
            model.save_pretrained(ck)
            with open(os.path.join(a.out, "train_log.jsonl"), "w") as f:
                for r in log: f.write(json.dumps(r) + "\n")
            print("CHECKPOINT", ck, flush=True)
model.save_pretrained(os.path.join(a.out, "final"))
print("TRAIN_DONE", flush=True)
