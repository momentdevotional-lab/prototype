"""Error-driven data loop: check student answers, keep failures, get corrections.

1. verify(): extract fenced code blocks and check Python blocks parse (ast).
2. Failures are written with the student's answer and the reason.
3. Corrections come from the teacher and are appended to the next training set.
This is a first-pass checker (syntax only). Add tests per task for a stronger signal.
"""
import ast, json, re, sys

FENCE = re.compile(r"```(\w*)\n(.*?)```", re.S)

def verify(answer: str):
    """Return (ok, reason). Checks every fenced Python block parses."""
    blocks = FENCE.findall(answer)
    if not blocks:
        return False, "no fenced code block"
    for lang, code in blocks:
        if lang.lower() in ("python", "py"):
            try:
                ast.parse(code)
            except SyntaxError as e:
                return False, f"python syntax error: {e.msg} line {e.lineno}"
    return True, "ok"

def collect_failures(rows):
    bad = []
    for r in rows:
        ok, why = verify(r["response"])
        if not ok:
            bad.append({**r, "failure_reason": why})
    return bad

if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    bad = collect_failures(rows)
    out = sys.argv[2]
    with open(out, "w") as f:
        for r in bad: f.write(json.dumps(r) + "\n")
    print(f"checked {len(rows)}  failures {len(bad)}  -> {out}")
