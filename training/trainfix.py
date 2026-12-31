"""Fix pass for train_150m.py defects found on reading:
   1. no validation split  -> add deterministic val holdout, report val loss
   2. no held-out loss     -> never compute loss reported on train only
   3. no checkpoint retention -> delete old checkpoints, keep best + last
Also: seed the regen output so an interrupted run resumes instead of redoing.

This module is imported by the training run; it does not change the model.
"""
import json, os, random, glob


def split_rows(rows, val_frac=0.10, seed=42):
    """Deterministic split. Returns (train, val)."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    nval = max(1, int(len(rows) * val_frac))
    val_idx = set(idx[:nval])
    train = [r for i, r in enumerate(rows) if i not in val_idx]
    val = [r for i, r in enumerate(rows) if i in val_idx]
    return train, val


def encode(rows, tok, ctx):
    EOS = tok.token_to_id('<eos>')
    seqs = []
    for r in rows:
        p = tok.encode(r['prompt'] + '\n').ids
        q = tok.encode(r['response']).ids + [EOS]
        seqs.append(((p + q)[:ctx], ([-100] * len(p) + q)[:ctx]))
    return seqs


def prune_checkpoints(out_dir, keep_best=None, keep_last=2):
    """Delete checkpoints except the best and the newest N. Returns list kept."""
    files = sorted(glob.glob(os.path.join(out_dir, 'ckpt-*.pt')))
    if len(files) <= keep_last:
        return files
    keep = set(files[-keep_last:])
    if keep_best and os.path.exists(keep_best):
        keep.add(keep_best)
    removed = []
    for f in files:
        if f not in keep:
            os.remove(f)
            removed.append(os.path.basename(f))
    return sorted(keep), removed


def seed_regen(out_path, partial_path):
    """Copy already-generated rows into the output file so teacher_gen skips them.

    teacher_gen.py skips ids present in --out. Without this, a restart
    regenerates every prompt including the ones already paid for.
    """
    if not os.path.exists(partial_path):
        return 0
    existing = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = {json.loads(l)['id'] for l in f if l.strip()}
    added = 0
    with open(out_path, 'a') as out:
        for line in open(partial_path):
            if not line.strip():
                continue
            rid = json.loads(line)['id']
            if rid not in existing:
                out.write(line if line.endswith('\n') else line + '\n')
                existing.add(rid)
                added += 1
    return added