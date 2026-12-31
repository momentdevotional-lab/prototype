"""Train the 150M model on teacher answers (both teachers), with a real BPE tokenizer.

Trains a BPE tokenizer (8192 vocab) on the answer text, then next-token training on
prompt+answer sequences with loss on the answer only. Saves checkpoints to --out.
"""
import argparse, json, os, random, torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from model150m import DCAI150M, CFG

ap = argparse.ArgumentParser()
ap.add_argument('--resume', type=str, default=None)
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--ctx", type=int, default=512)
ap.add_argument("--save-every", type=int, default=250)
ap.add_argument("--tokenizer", default=None, help="existing tokenizer.json to reuse; trained once if missing")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(42); random.seed(42)

rows = []
for fn in a.data:
    rows += [json.loads(l) for l in open(fn) if l.strip()]
texts = [r["prompt"] + "\n" + r["response"] for r in rows]

tok_path = os.path.join(a.out, "tokenizer.json")
if a.tokenizer and os.path.exists(a.tokenizer):
    tok = Tokenizer.from_file(a.tokenizer)  # reuse a fixed tokenizer across runs
else:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=CFG["vocab"],
                            special_tokens=["<unk>", "<eos>", "<pad>"],
                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(tok_path)
EOS, PAD = tok.token_to_id("<eos>"), tok.token_to_id("<pad>")

seqs = []
for r in rows:
    p = tok.encode(r["prompt"] + "\n").ids
    q = tok.encode(r["response"]).ids + [EOS]
    ids = (p + q)[: a.ctx]
    lab = ([-100] * len(p) + q)[: a.ctx]
    seqs.append((ids, lab))
print("sequences", len(seqs), "vocab", tok.get_vocab_size(), flush=True)

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = DCAI150M().to(dev)
print("params", sum(p.numel() for p in model.parameters()), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.1, 1 - s / a.steps))
scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")

def batch():
    pick = random.sample(seqs, min(a.batch, len(seqs)))
    m = max(len(i) for i, _ in pick)
    X = torch.full((len(pick), m), PAD); Y = torch.full((len(pick), m), -100)
    for j, (i, l) in enumerate(pick):
        # next-token prediction: input at t predicts token t+1
        X[j, :len(i) - 1] = torch.tensor(i[:-1]); Y[j, :len(l) - 1] = torch.tensor(l[1:])
    return X.to(dev), Y.to(dev)

log = []
model.train()
for step in range(1, a.steps + 1):
    X, Y = batch()
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        _, loss = model(X, Y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); sched.step()
    log.append({"step": step, "loss": loss.item()})
    if step % 25 == 0: print(f"step {step} loss {loss.item():.4f}", flush=True)
    if step % a.save_every == 0 or step == a.steps:
        torch.save({"model": model.state_dict(), "cfg": CFG, "step": step}, os.path.join(a.out, f"ckpt-{step:05d}.pt"))
        with open(os.path.join(a.out, "train_log.jsonl"), "w") as f:
            for r in log: f.write(json.dumps(r) + "\n")
        print("CHECKPOINT", step, flush=True)
print("TRAIN_DONE", flush=True)
