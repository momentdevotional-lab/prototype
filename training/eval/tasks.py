"""Held-out benchmark for Don't Care AI. Never train on these tasks.

Each task has an automatic check:
- python: the answer's first ```python block must define `fn`, and the tests must pass.
- math: the answer's last number must equal `answer` (within 1e-6).
- web: the answer's HTML/CSS/JS must contain every required substring.
"""
import json

PY = [
    ("py-01", "Write a Python function `fn(xs)` that returns the sum of the even numbers in a list.",
     "assert fn([1,2,3,4]) == 6\nassert fn([]) == 0\nassert fn([7,9]) == 0"),
    ("py-02", "Write a Python function `fn(s)` that returns True if the string is a palindrome, ignoring case and spaces.",
     "assert fn('Never odd or even') is True\nassert fn('abc') is False"),
    ("py-03", "Write a Python function `fn(n)` that returns the nth Fibonacci number, with fib(0)=0 and fib(1)=1.",
     "assert fn(0) == 0\nassert fn(1) == 1\nassert fn(10) == 55"),
    ("py-04", "Write a Python function `fn(words)` that returns a dict counting how many times each word appears.",
     "assert fn(['a','b','a']) == {'a':2,'b':1}\nassert fn([]) == {}"),
    ("py-05", "Write a Python function `fn(nums)` that returns the largest value, or None for an empty list. Do not use max().",
     "assert fn([3,9,2]) == 9\nassert fn([]) is None\nassert fn([-5,-1]) == -1"),
    ("py-06", "Write a Python function `fn(text)` that returns the words reversed in order: 'ab cd' gives 'cd ab'.",
     "assert fn('ab cd') == 'cd ab'\nassert fn('one') == 'one'"),
    ("py-07", "Write a Python function `fn(n)` that returns True if n is prime.",
     "assert fn(2) is True\nassert fn(1) is False\nassert fn(97) is True\nassert fn(91) is False"),
    ("py-08", "Write a Python function `fn(a, b)` that returns the greatest common divisor of two integers, without importing libraries.",
     "assert fn(12, 18) == 6\nassert fn(7, 5) == 1"),
    ("py-09", "Write a Python function `fn(xs)` that removes duplicates from a list, keeping the first occurrence order.",
     "assert fn([1,2,1,3,2]) == [1,2,3]\nassert fn([]) == []"),
    ("py-10", "Write a Python function `fn(d)` that flattens a nested dict with dotted keys: {'a': {'b': 1}} becomes {'a.b': 1}.",
     "assert fn({'a': {'b': 1}, 'c': 2}) == {'a.b': 1, 'c': 2}\nassert fn({}) == {}"),
    ("py-11", "Write a Python function `fn(s)` that returns the number of vowels (a, e, i, o, u) in a string, case-insensitive.",
     "assert fn('Hello World') == 3\nassert fn('xyz') == 0"),
    ("py-12", "Write a Python function `fn(xs)` that sorts a list of integers ascending using bubble sort, returning a new list.",
     "assert fn([3,1,2]) == [1,2,3]\nassert fn([]) == []\nassert fn([5,5,-1]) == [-1,5,5]"),
]

MATH = [
    ("m-01", "A train travels 180 km in 2.5 hours. What is its average speed in km/h? Give the final number.", 72),
    ("m-02", "What is 15% of 240? Give the final number.", 36),
    ("m-03", "Solve for x: 3x + 7 = 22. Give the final number.", 5),
    ("m-04", "How many distinct ways can 3 books be arranged on a shelf? Give the final number.", 6),
    ("m-05", "What is the derivative of x^3 at x = 2? Give the final number.", 12),
    ("m-06", "The sum of two numbers is 50 and their difference is 14. What is the larger number? Give the final number.", 32),
    ("m-07", "A rectangle has perimeter 36 and length 12. What is its area? Give the final number.", 72),
    ("m-08", "What is 2 to the power of 10? Give the final number.", 1024),
    ("m-09", "If a shirt costs 40 dollars after a 20% discount, what was the original price in dollars? Give the final number.", 50),
    ("m-10", "What is the mean of 4, 8, 15, 16, 23, 42? Give the final number.", 18),
]

WEB = [
    ("w-01", "Write an HTML page with a <nav> element containing a <ul> of three <li> links, and a <main> element.",
     ["<nav", "<ul", "<main"]),
    ("w-02", "Write an HTML form with an email input of type 'email', a password input, and a submit button.",
     ['type="email"', 'type="password"', 'type="submit"']),
    ("w-03", "Write a CSS rule that makes a .grid element a three-column CSS grid with a 16px gap.",
     ["display: grid", "grid-template-columns", "gap: 16px"]),
    ("w-04", "Write HTML for an image with alt text 'Logo' and a link that opens in a new tab with rel='noopener'.",
     ['alt="Logo"', 'target="_blank"', 'rel="noopener"']),
    ("w-05", "Write a responsive CSS media query that applies a single-column layout below 600px.",
     ["@media", "600px"]),
    ("w-06", "Write a JavaScript snippet that adds a click listener to a button with id 'save' using addEventListener.",
     ["getElementById('save')", "addEventListener('click'"]),
]

ALL = ([{"id": i, "kind": "python", "prompt": p, "tests": t} for i, p, t in PY]
       + [{"id": i, "kind": "math", "prompt": p, "answer": a} for i, p, a in MATH]
       + [{"id": i, "kind": "web", "prompt": p, "must_contain": m} for i, p, m in WEB])

if __name__ == "__main__":
    with open("benchmark.jsonl", "w") as f:
        for t in ALL:
            f.write(json.dumps(t) + "\n")
    counts = {k: sum(1 for t in ALL if t["kind"] == k) for k in ("python", "math", "web")}
    print("tasks", len(ALL), counts)
