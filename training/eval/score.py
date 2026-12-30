"""Automatic scorer for the benchmark.

Usage: python score.py answers.jsonl
where each line is {"id": "...", "response": "..."}.
Python answers run in a separate process with a timeout, in a temp directory.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

FENCE = re.compile(r"```(\w*)\n(.*?)```", re.S)
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def first_python(text):
    for lang, code in FENCE.findall(text):
        if lang.lower() in ("python", "py"):
            return code
    return None


def check_python(response, tests, timeout=5):
    code = first_python(response)
    if code is None or "def fn" not in code:
        return False, "no python block defining fn"
    program = code + "\n\n" + tests + "\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "answer.py")
        with open(path, "w") as f:
            f.write(program)
        try:
            r = subprocess.run([sys.executable, path], cwd=d, capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return (r.returncode == 0), ("ok" if r.returncode == 0 else r.stderr.strip().splitlines()[-1][:200])


def check_math(response, answer):
    nums = NUM.findall(response.replace(",", ""))
    if not nums:
        return False, "no number"
    return abs(float(nums[-1]) - float(answer)) < 1e-6, f"last number {nums[-1]}"


def check_web(response, must_contain):
    missing = [s for s in must_contain if s not in response]
    return (not missing), ("ok" if not missing else f"missing {missing}")


def score(task, response):
    if task["kind"] == "python":
        return check_python(response, task["tests"])
    if task["kind"] == "math":
        return check_math(response, task["answer"])
    return check_web(response, task["must_contain"])


def load_tasks(path=os.path.join(os.path.dirname(__file__), "benchmark.jsonl")):
    with open(path) as f:
        return {t["id"]: t for t in map(json.loads, f)}


if __name__ == "__main__":
    tasks = load_tasks()
    answers = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    results = {}
    for a in answers:
        ok, why = score(tasks[a["id"]], a["response"])
        results.setdefault(tasks[a["id"]]["kind"], []).append(ok)
        if not ok:
            print("FAIL", a["id"], why)
    for kind, oks in results.items():
        print(f"{kind}: {sum(oks)}/{len(oks)} passed")
