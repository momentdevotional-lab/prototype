"""Build the verified fine-tuning set from teacher answers.

Rules (applied to every answer):
- non-empty, at least 40 characters
- ends at a sentence or code boundary, not mid-word (not truncated)
- every ``` fence is closed
- every Python block parses
- held-out evaluation questions are excluded (they never reach training)

A regenerated answer replaces its original only if it passes the same rules.
Output: JSONL rows {id, category, prompt, response, teacher_model}.
"""
import argparse
import ast
import json
import re
from collections import Counter

FENCE = re.compile(r"```(\w*)\n(.*?)```", re.S)
END_OK = set(".!?)`\"'*:>|]}")


def ok_answer(text):
    t = text.strip()
    if len(t) < 40:
        return False, "short"
    if t.count("```") % 2 == 1:
        return False, "unclosed fence"
    if t[-1] not in END_OK:
        return False, "truncated"
    for lang, code in FENCE.findall(t):
        if lang.lower() in ("python", "py"):
            try:
                ast.parse(code)
            except SyntaxError:
                return False, "python parse"
    return True, "ok"


def read(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", nargs="+", required=True, help="teacher answer files, in priority order")
    ap.add_argument("--regen", nargs="*", default=[], help="regenerated answers that replace failed originals")
    ap.add_argument("--questions", required=True, help="all questions (used to find held-out ones)")
    ap.add_argument("--train-questions", required=True, help="questions used for training answers")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    train_ids = {r["id"] for r in read(a.train_questions)}
    heldout = {r["id"] for r in read(a.questions)} - train_ids

    regen = {}
    for path in a.regen:
        for r in read(path):
            regen.setdefault(r["id"], []).append(r)

    kept, reasons, source = {}, Counter(), Counter()
    for path in a.answers:
        for r in read(path):
            rid = r["id"]
            if rid in heldout or rid in kept:
                continue
            candidates = [r] + regen.get(rid, [])
            for cand in candidates:
                good, why = ok_answer(cand["response"])
                if good:
                    kept[rid] = cand
                    source[cand.get("teacher_model", "?")] += 1
                    break
                reasons[why] += 1

    with open(a.out, "w") as f:
        for rid, r in kept.items():
            f.write(json.dumps({"id": rid, "category": r.get("category", ""), "prompt": r["prompt"],
                                "response": r["response"], "teacher_model": r.get("teacher_model", "")}) + "\n")
    print("kept", len(kept), "heldout excluded", len(heldout), "by teacher", dict(source))
    print("rejected reasons (before any replacement)", dict(reasons))


if __name__ == "__main__":
    main()
