#!/usr/bin/env python3
"""Generate teacher answers for the failing prompts with Qwen3.5-4B.

Writes every 20 rows, atomic append + close, so an interrupted run keeps
completed rows. Skips ids already present in --out. Dedupes on write.
"""
import argparse, json, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/content/models/qwen35-4b")
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--max-new", type=int, default=1024)
ap.add_argument("--name", default="Qwen/Qwen3.5-4B")
ap.add_argument("--flush-every", type=int, default=20)
a = ap.parse_args()

SYSTEM = ("You are an expert web developer and software engineer. Answer with complete, "
          "correct, runnable code and a concise explanation.")

done = set()
if os.path.exists(a.out):
    with open(a.out) as f:
        for line in f:
            if line.strip():
                done.add(json.loads(line)["id"])
rows = [json.loads(l) for l in open(a.prompts) if l.strip()]
todo = [r for r in rows if r["id"] not in done]
print(f"todo {len(todo)} already {len(done)}", flush=True)
if not todo:
    print("TEACHER_DONE_NOTHING_TO_DO", flush=True)
    sys.exit(0)

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, device_map="cuda")
model.eval()

written = 0
seen = set(done)
out = open(a.out, "a")
try:
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        texts = []
        for r in chunk:
            try:
                t = tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": r["prompt"]}],
                    tokenize=False, add_generation_prompt=True)
            except Exception:
                t = SYSTEM + "\n\n" + r["prompt"] + "\n\n"
            texts.append(t)
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for r, g in zip(chunk, gen):
            resp = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            if r["id"] in seen:
                continue
            rec = {"id": r["id"], "category": r["category"], "prompt": r["prompt"],
                   "response": resp, "teacher_model": a.name}
            out.write(json.dumps(rec) + "\n")
            seen.add(r["id"])
            written += 1
        if written and written % a.flush_every < a.batch:
            out.flush(); os.fsync(out.fileno())
            print(f"FLUSH total {len(seen)} written {written}", flush=True)
        print(f"done {min(i + a.batch, len(todo))}/{len(todo)}", flush=True)
finally:
    out.flush(); os.fsync(out.fileno()); out.close()
print(f"TEACHER_DONE written {written} file_rows {len(seen)}", flush=True)