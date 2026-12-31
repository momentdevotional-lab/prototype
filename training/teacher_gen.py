"""Generate teacher responses with Phi-4-mini (fp16 on T4) for distillation.

Input: JSONL rows with id, category, prompt. Output: JSONL rows with the
same fields plus response, teacher_model. Writes incrementally so an
interrupted run keeps completed rows and can resume.
"""
import argparse, json, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/content/models/phi4-mini")
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--max-new", type=int, default=640)
ap.add_argument("--name", default="microsoft/Phi-4-mini-instruct")
a = ap.parse_args()

done = set()
if os.path.exists(a.out):
    with open(a.out) as f:
        done = {json.loads(l)["id"] for l in f if l.strip()}
rows = [json.loads(l) for l in open(a.prompts) if l.strip()]
rows = [r for r in rows if r["id"] not in done]
print("todo", len(rows), "already", len(done), flush=True)

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, device_map="auto")
model.eval()

SYSTEM = ("You are an expert web developer and software engineer. Answer with complete, "
          "correct, runnable code and a concise explanation.")

with open(a.out, "a") as out:
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]
        texts = [tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for r, g in zip(chunk, gen):
            resp = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            rec = {"id": r["id"], "category": r["category"], "prompt": r["prompt"],
                   "response": resp, "teacher_model": a.name}
            out.write(json.dumps(rec) + "\n")
        out.flush()
        print("done", min(i + a.batch, len(rows)), "/", len(rows), flush=True)
print("TEACHER_DONE", flush=True)
