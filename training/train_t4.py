"""T4 training run for DCAI150M. Adds val split, val loss, checkpoint retention.

Same model and tokenizer as train_150m.py. Reports real numbers only.
"""
import argparse, json, os, random, sys, time, glob, torch
sys.path.insert(0, '/content')
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from model150m import DCAI150M, CFG

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='/content/train_verified.jsonl')
ap.add_argument('--out', default='/content/ckpt150')
ap.add_argument('--steps', type=int, default=2000)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--ctx', type=int, default=512)
ap.add_argument('--save-every', type=int, default=250)
ap.add_argument('--val-frac', type=float, default=0.10)
ap.add_argument('--probe', type=int, default=0, help='stop after N steps (probe mode)')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(42); random.seed(42)

rows = [json.loads(l) for l in open(a.data) if l.strip()]
idx = list(range(len(rows))); random.Random(1234).shuffle(idx)
nval = max(1, int(len(rows) * a.val_frac)); val_idx = set(idx[:nval])
train_rows = [r for i, r in enumerate(rows) if i not in val_idx]
val_rows = [r for i, r in enumerate(rows) if i in val_idx]

tok_path = os.path.join(a.out, 'tokenizer.json')
if os.path.exists('/content/tokenizer.json'):
    tok = Tokenizer.from_file('/content/tokenizer.json')
elif os.path.exists(tok_path):
    tok = Tokenizer.from_file(tok_path)
else:
    tok = Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator([r['prompt'] + '\n' + r['response'] for r in train_rows],
        trainers.BpeTrainer(vocab_size=CFG['vocab'], special_tokens=['<unk>', '<eos>', '<pad>'],
                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save('/content/tokenizer.json')
EOS, PAD = tok.token_to_id('<eos>'), tok.token_to_id('<pad>')

def enc(rs):
    out = []
    for r in rs:
        p = tok.encode(r['prompt'] + '\n').ids
        q = tok.encode(r['response']).ids + [EOS]
        out.append(((p + q)[:a.ctx], ([-100] * len(p) + q)[:a.ctx]))
    return out

train_seqs, val_seqs = enc(train_rows), enc(val_rows)
print(f'train {len(train_seqs)} val {len(val_seqs)} vocab {tok.get_vocab_size()}', flush=True)

dev = 'cuda'
model = DCAI150M().to(dev)
print('params', f'{sum(p.numel() for p in model.parameters()):,}', flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
total = a.probe or a.steps
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.1, 1 - s / total))
scaler = torch.amp.GradScaler(dev, enabled=True)

def mk(seqs):
    pick = random.sample(seqs, min(a.batch, len(seqs)))
    m = max(len(i) for i, _ in pick)
    X = torch.full((len(pick), m), PAD); Y = torch.full((len(pick), m), -100)
    for j, (i, l) in enumerate(pick):
        X[j, :len(i)-1] = torch.tensor(i[:-1]); Y[j, :len(l)-1] = torch.tensor(l[1:])
    return X.to(dev), Y.to(dev)

@torch.no_grad()
def val_loss():
    model.eval(); tot = 0.0; n = 0
    for (i, l) in val_seqs:
        X = torch.tensor([i[:-1]], device=dev); Y = torch.tensor([l[1:]], device=dev)
        with torch.autocast(dev, dtype=torch.float16):
            _, ls = model(X, Y)
        tot += ls.item(); n += 1
    model.train()
    return tot / max(n, 1)

log = []; best = None; t0 = time.time(); sniper = []
for step in range(1, total + 1):
    X, Y = mk(train_seqs)
    with torch.autocast(dev, dtype=torch.float16):
        _, loss = model(X, Y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); sched.step()
    rec = {'step': step, 'loss': round(loss.item(), 4)}
    if step % 10 == 0:
        vl = val_loss(); rec['val'] = round(vl, 4)
        if best is None or vl < best:
            best = vl
            torch.save({'model': model.state_dict(), 'cfg': CFG, 'step': step, 'val': vl},
                       os.path.join(a.out, 'ckpt-best.pt'))
    log.append(rec)
    if step % 10 == 0:
        el = time.time() - t0
        print(f'step {step}/{total} loss {loss.item():.4f} val {rec.get("val", "-")} '
              f'elapsed {el:.0f}s eta {(el/step)*(total-step):.0f}s', flush=True)
    if step % a.save_every == 0 or step == total:
        torch.save({'model': model.state_dict(), 'cfg': CFG, 'step': step}, os.path.join(a.out, f'ckpt-{step:05d}.pt'))
        with open(os.path.join(a.out, 'train_log.jsonl'), 'w') as f:
            for r in log: f.write(json.dumps(r) + '\n')
        files = sorted(glob.glob(os.path.join(a.out, 'ckpt-[0-9]*.pt')))
        for old in files[:-2]:
            os.remove(old)
        print('CHECKPOINT', step, 'kept', [os.path.basename(x) for x in files[-2:]], flush=True)

print('TRAIN_DONE best_val', round(best, 4) if best else None, 'elapsed_s', round(time.time()-t0))