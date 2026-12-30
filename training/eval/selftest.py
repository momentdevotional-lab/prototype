"""Checks the scorer itself: known-correct answers must pass, known-wrong ones must fail."""
import json
import os
from score import score, load_tasks

REF = {
    "py-01": "```python\ndef fn(xs):\n    return sum(x for x in xs if x % 2 == 0)\n```",
    "py-02": "```python\ndef fn(s):\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    return t == t[::-1]\n```",
    "py-03": "```python\ndef fn(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```",
    "py-04": "```python\ndef fn(words):\n    d = {}\n    for w in words:\n        d[w] = d.get(w, 0) + 1\n    return d\n```",
    "py-05": "```python\ndef fn(nums):\n    if not nums:\n        return None\n    best = nums[0]\n    for n in nums:\n        if n > best:\n            best = n\n    return best\n```",
    "py-06": "```python\ndef fn(text):\n    return ' '.join(text.split(' ')[::-1])\n```",
    "py-07": "```python\ndef fn(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True\n```",
    "py-08": "```python\ndef fn(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)\n```",
    "py-09": "```python\ndef fn(xs):\n    seen = []\n    for x in xs:\n        if x not in seen:\n            seen.append(x)\n    return seen\n```",
    "py-10": "```python\ndef fn(d, prefix=''):\n    out = {}\n    for k, v in d.items():\n        key = f'{prefix}{k}'\n        if isinstance(v, dict):\n            out.update(fn(v, key + '.'))\n        else:\n            out[key] = v\n    return out\n```",
    "py-11": "```python\ndef fn(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')\n```",
    "py-12": "```python\ndef fn(xs):\n    a = list(xs)\n    for i in range(len(a)):\n        for j in range(len(a) - i - 1):\n            if a[j] > a[j + 1]:\n                a[j], a[j + 1] = a[j + 1], a[j]\n    return a\n```",
    "m-01": "The speed is 180 / 2.5 = 72. Final answer: 72",
    "m-02": "15% of 240 is 36.",
    "m-03": "3x = 15, so x = 5.",
    "m-04": "3! = 6.",
    "m-05": "d/dx x^3 = 3x^2 = 12.",
    "m-06": "x + y = 50, x - y = 14, so x = 32.",
    "m-07": "2(12 + w) = 36 gives w = 6, so the area is 12 * 6 = 72.",
    "m-08": "2^10 = 1024.",
    "m-09": "40 is 80% of the price, so price = 50.",
    "m-10": "(4+8+15+16+23+42)/6 = 108/6 = 18.",
    "w-01": "<nav><ul><li><a href='#'>A</a></li><li><a href='#'>B</a></li><li><a href='#'>C</a></li></ul></nav><main></main>",
    "w-02": "<form><input type=\"email\"><input type=\"password\"><button type=\"submit\">Go</button></form>",
    "w-03": ".grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }",
    "w-04": "<img src='a.png' alt=\"Logo\"><a href='#' target=\"_blank\" rel=\"noopener\">x</a>",
    "w-05": "@media (max-width: 600px) { .layout { grid-template-columns: 1fr; } }",
    "w-06": "document.getElementById('save').addEventListener('click', () => {});",
}

WRONG = {"py-01": "```python\ndef fn(xs):\n    return sum(xs)\n```", "m-01": "Final answer: 70", "w-01": "<nav></nav>"}

if __name__ == "__main__":
    tasks = load_tasks()
    bad_ref = [i for i, r in REF.items() if not score(tasks[i], r)[0]]
    bad_wrong = [i for i, r in WRONG.items() if score(tasks[i], r)[0]]
    print("reference answers failing:", bad_ref or "none")
    print("wrong answers wrongly passing:", bad_wrong or "none")
    with open(os.path.join(os.path.dirname(__file__), "reference_answers.jsonl"), "w") as f:
        for i, r in REF.items():
            f.write(json.dumps({"id": i, "response": r}) + "\n")
