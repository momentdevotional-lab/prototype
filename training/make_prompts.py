"""Build web-design + coding prompts for teacher distillation.

Writes train/eval prompt files. Eval prompts are held out by hash so they never
appear in training. Run: python make_prompts.py --out-dir data/distill
"""
import argparse, hashlib, json, os, random

TASKS = [
    "a responsive landing page for a coffee shop with a hero section, menu grid and contact form",
    "a pricing table with three tiers, a monthly/yearly toggle and a highlighted recommended plan",
    "a portfolio grid with filterable categories and a lightbox for images",
    "a dark-mode toggle that persists the choice in localStorage",
    "a navigation bar that collapses into a hamburger menu on mobile",
    "a card component with image, title, description and call-to-action button, styled with CSS grid",
    "a sign-up form with client-side validation for email, password strength and confirm password",
    "an accessible modal dialog with focus trapping and Escape-to-close",
    "a to-do list app in vanilla JavaScript with add, complete, delete and local storage",
    "a countdown timer component for a product launch page",
    "a testimonial carousel with autoplay, pause on hover and keyboard controls",
    "a FAQ accordion using semantic HTML details and summary with smooth animation",
    "a responsive footer with three link columns, social icons and a newsletter input",
    "a CSS-only animated loading spinner and skeleton placeholder",
    "a React component for infinite scrolling a list of items fetched from an API",
    "a React hook that debounces a search input and cancels stale fetch requests",
    "a Next.js API route that validates a JSON body and returns typed errors",
    "a Tailwind CSS layout for a SaaS dashboard with sidebar, top bar and stats cards",
    "a light and dark theme implemented with CSS custom properties",
    "a sticky header that changes background color after scrolling 100px",
    "a parallax hero section that respects prefers-reduced-motion",
    "a drag-and-drop file upload area with a preview and progress bar",
    "a multi-step form wizard with progress indicator and back/next buttons",
    "a search autocomplete dropdown with keyboard navigation and ARIA attributes",
    "an image gallery with lazy loading and responsive srcset",
    "a Canvas-based particle background animation that scales to the window",
    "a SVG icon button with hover and focus styles that meet WCAG contrast",
    "a blog post page layout with table of contents generated from h2 headings",
    "a resume / CV single-page site with print-friendly CSS",
    "a restaurant reservation form with date picker and time slot selection",
    "a Vue 3 composable that fetches and caches data with loading and error states",
    "a Svelte store for a shopping cart with totals and quantity updates",
    "a Python Flask REST endpoint for creating and listing notes with SQLite",
    "a FastAPI endpoint with Pydantic models, pagination and a 404 for missing items",
    "a Python function that parses a CSV file and reports the top five values by count",
    "a Python script that renames files in a folder by their creation date",
    "a Python class implementing an LRU cache with O(1) get and put",
    "a Python async function that fetches many URLs concurrently with a concurrency limit",
    "a JavaScript function that deep clones an object, handling dates and arrays",
    "a JavaScript implementation of debounce and throttle with cancel support",
    "a Node.js Express middleware that rate limits requests per IP",
    "a TypeScript generic function that groups an array of objects by a key",
    "a TypeScript type for a discriminated union representing API responses",
    "a SQL query that finds the second highest salary per department",
    "a SQL schema for a blog with users, posts, comments and proper foreign keys",
    "a Rust function that reads lines from a file and counts word frequencies",
    "a Rust struct implementing Display and Error for a custom parse error",
    "a Rust iterator adapter that yields overlapping windows of size n",
    "a Bash script that backs up a directory into a dated tar.gz and prunes backups older than 7 days",
    "a Dockerfile for a Node.js app with a multi-stage build and non-root user",
    "a GitHub Actions workflow that runs tests on push and caches npm dependencies",
    "a unit test suite in pytest for a function that validates email addresses",
    "a regex that matches ISO 8601 dates and explain its parts",
    "a binary search implementation in C with edge-case handling",
    "a recursive function to flatten a nested list in Python, with a non-recursive alternative",
    "an explanation and fix for a React useEffect that causes an infinite render loop",
    "a debugging walkthrough for a CORS error in a browser fetch request to a local API",
    "a code review of a JavaScript snippet that leaks memory from an unremoved event listener",
    "a refactor of nested if statements into guard clauses in Python",
    "an explanation of the difference between flex and grid, with a small example of each",
    "a step-by-step guide to making a web page responsive using media queries and fluid units",
    "a website SEO checklist with the meta tags and structured data a landing page needs",
    "an accessible color palette generator function that checks WCAG AA contrast",
    "a JSON Schema for a product catalog and a validation example in JavaScript",
    "a service worker that caches static assets for offline use",
    "a webpage that displays live weather data from a public API with error handling",
]

FRAMINGS = [
    "Write {t}. Include complete, runnable code and a short explanation.",
    "I need {t}. Show the full code and explain the key decisions briefly.",
    "Build {t}. Keep it clean, commented where it matters, and ready to copy-paste.",
    "Can you create {t}? Provide the code and mention how to run or test it.",
    "Help me with {t}. Give a working solution and point out common pitfalls.",
]


def make(seed: int = 7):
    rng = random.Random(seed)
    items = []
    for i, task in enumerate(TASKS):
        for j, fr in enumerate(FRAMINGS):
            prompt = fr.format(t=task)
            h = hashlib.sha256(prompt.encode()).hexdigest()[:12]
            items.append({"id": f"wc-{i:03d}-{j}-{h}", "category": "web_coding", "prompt": prompt, "hash": h})
    rng.shuffle(items)
    # Hold out ~10% by the first hash nibble bucket so the split is deterministic.
    train, evalset = [], []
    for it in items:
        (evalset if int(it["hash"][0], 16) < 2 else train).append(it)  # ~12.5% eval
    return train, evalset


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/distill")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tr, ev = make()
    for name, rows in [("train_prompts.jsonl", tr), ("eval_prompts.jsonl", ev)]:
        with open(os.path.join(a.out_dir, name), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print("train", len(tr), "eval", len(ev))
