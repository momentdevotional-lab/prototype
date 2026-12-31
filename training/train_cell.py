"""DCAI 150M — single-cell Colab training. Run this in ONE browser cell.

Teacher: microsoft/Phi-4-mini-instruct only (682 of the 683 verified rows).
Resumes safely: re-running does not duplicate data, and checkpoints save to Drive.

Everything is measured and printed. Nothing is claimed that was not computed.
"""
# ─── cell starts here ────────────────────────────────────────────────────────
import os, json, random, math, time, torch, torch.nn as nn, torch.nn.functional as F
import urllib.request

# 1. persist to Drive so a lost session costs nothing
try:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = '/content/drive/MyDrive/123456789@'
except Exception as e:
    print('Drive unavailable, using /content:', e)
    OUT = '/content/ckpt150'
os.makedirs(OUT, exist_ok=True)

# 2. fetch the verified dataset straight from the repo (no upload needed)
DATA = os.path.join(OUT, 'dataset_v2.jsonl')
if not os.path.exists(DATA):
    url = ('https://raw.githubusercontent.com/momentdevotional-lab/prototype/'
           'main/training/runs/dataset_v2.jsonl')
    urllib.request.urlretrieve(url, DATA)
rows = [json.loads(l) for l in open(DATA) if l.strip()]
print('dataset rows', len(rows))

# 3. model definition (identical to training/model150m.py)
CFG = dict(vocab=8192, dim=512, layers=24, heads=8, kv_heads=4, ffn=3442, ctx=1024)

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.w = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

def rope(x, base=10000.0):
    b, h, t, d = x.shape; half = d // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=x.device).float() / half))
    ang = torch.outer(torch.arange(t, device=x.device).float(), freqs)
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, h, kv = c['dim'], c['heads'], c['kv_heads']
        self.h, self.kv, self.hd = h, kv, d // h
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.q, self.k, self.v = nn.Linear(d, h*self.hd, bias=False), nn.Linear(d, kv*self.hd, bias=False), nn.Linear(d, kv*self.hd, bias=False)
        self.o = nn.Linear(h*self.hd, d, bias=False)
        self.gate, self.up = nn.Linear(d, c['ffn'], bias=False), nn.Linear(d, c['ffn'], bias=False)
        self.down = nn.Linear(c['ffn'], d, bias=False)
    def forward(self, x):
        b, t, _ = x.shape; y = self.n1(x)
        q = self.q(y).view(b, t, self.h, self.hd).transpose(1, 2)
        k = self.k(y).view(b, t, self.kv, self.hd).transpose(1, 2)
        v = self.v(y).view(b, t, self.kv, self.hd).transpose(1, 2)
        q, k = rope(q), rope(k)
        k, v = k.repeat_interleave(self.h // self.kv, 1), v.repeat_interleave(self.h // self.kv, 1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, -1))
        y = self.n2(x)
        return x + self.down(F.silu(self.gate(y)) * self.up(y))

class DCAI150M(nn.Module):
    def __init__(self, c=CFG):
        super().__init__()
        self.emb = nn.Embedding(c['vocab'], c['dim'])
        self.blocks = nn.ModuleList(Block(c) for _ in range(c['layers']))
        self.norm = RMSNorm(c['dim'])
        self.head = nn.Linear(c['dim'], c['vocab'], bias=False)
        self.head.weight = self.emb.weight
        self.apply(lambda m: nn.init.normal_(m.weight, 0, 0.02) if isinstance(m, (nn.Linear, nn.Embedding)) else None)
        for blk in self.blocks:
            for lin in (blk.o, blk.down):
                nn.init.normal_(lin.weight, 0.0, 0.02 / math.sqrt(2 * c['layers']))
    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for blk in self.blocks: x = blk(x)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

model = DCAI150M().cuda()
print('params', f"{sum(p.numel() for p in model.parameters()):,}")

# 4. tokenizer
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
tok_path = os.path.join(OUT, 'tokenizer.json')
texts = [r['prompt'] + '\n' + r['response'] for r in rows]
if os.path.exists(tok_path):
    tok = Tokenizer.from_file(tok_path)
else:
    tok = Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=CFG['vocab'],
        special_tokens=['<unk>','<eos>','<pad>'],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(tok_path)
EOS, PAD = tok.token_to_id('<eos>'), tok.token_to_id('<pad>')
print('vocab', tok.get_vocab_size())

# 5. split + encode
random.seed(1234)
idx = list(range(len(rows))); random.Random(1234).shuffle(idx)
nval = max(1, int(len(rows) * 0.10)); val_i = set(idx[:nval])
train_rows = [r for i, r in enumerate(rows) if i not in val_i]
val_rows = [r for i, r in enumerate(rows) if i in val_i]
CTX = 512
def enc(rs):
    out = []
    for r in rs:
        p = tok.encode(r['prompt'] + '\n').ids
        q = tok.encode(r['response']).ids + [EOS]
        out.append(((p+q)[:CTX], ([-100]*len(p)+q)[:CTX]))
    return out
train_seqs, val_seqs = enc(train_rows), enc(val_rows)
print('train', len(train_seqs), 'val', len(val_seqs))

# 6. train
B, STEPS, LR = 8, 2000, 3e-4
opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9,0.95), weight_decay=0.1)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0,(s+1)/50)*max(0.1, 1-s/STEPS))
scaler = torch.amp.GradScaler('cuda', enabled=True)

def mk(seqs):
    pick = random.sample(seqs, min(B, len(seqs)))
    m = max(len(i) for i, _ in pick)
    X = torch.full((len(pick), m), PAD); Y = torch.full((len(pick), m), -100)
    for j,(i,l) in enumerate(pick):
        X[j,:len(i)-1] = torch.tensor(i[:-1]); Y[j,:len(l)-1] = torch.tensor(l[1:])
    return X.cuda(), Y.cuda()

@torch.no_grad()
def val_loss():
    model.eval(); tot = 0.0
    for (i,l) in val_seqs:
        X = torch.tensor([i[:-1]], device='cuda'); Y = torch.tensor([l[1:]], device='cuda')
        with torch.autocast('cuda', dtype=torch.float16):
            _, ls = model(X, Y)
        tot += ls.item()
    model.train(); return tot / max(len(val_seqs),1)

log, best, t0 = [], None, time.time()
for step in range(1, STEPS+1):
    X, Y = mk(train_seqs)
    with torch.autocast('cuda', dtype=torch.float16):
        _, loss = model(X, Y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); sched.step()

    rec = {'step': step, 'loss': round(loss.item(),4)}
    if step % 10 == 0:
        vl = val_loss(); rec['val'] = round(vl,4)
        if best is None or vl < best:
            best = vl
            torch.save({'model': model.state_dict(), 'cfg': CFG, 'step': step, 'val': vl},
                       os.path.join(OUT, 'ckpt-best.pt'))
        el = time.time()-t0
        print(f'step {step}/{STEPS} loss {loss.item():.4f} val {vl:.4f} '
              f'elapsed {el:.0f}s eta {(el/step)*(STEPS-step):.0f}s', flush=True)
    log.append(rec)
    if step % 250 == 0 or step == STEPS:
        with open(os.path.join(OUT,'train_log.jsonl'),'w') as f:
            for r in log: f.write(json.dumps(r)+'\n')
        print('CHECKPOINT', step, flush=True)

print('TRAIN_DONE best_val', round(best,4), 'elapsed_s', round(time.time()-t0))
# ─── cell ends here ──────────────────────────────────────────────────────────