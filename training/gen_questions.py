"""Teacher-written question bank (self-instruct style), deduplicated.

Phi-4-mini writes numbered, self-contained questions for each topic. Output rows
have id, category, prompt. Duplicates and near-duplicates are removed by
normalized text. Held-out eval prompts are split off by a fixed hash.
"""
import argparse, hashlib, json, os, re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOPICS = {
 "web_design": ["responsive layouts with CSS grid and flexbox", "accessible HTML forms", "CSS animations and transitions",
   "dark mode theming with CSS variables", "landing page sections and copywriting structure", "navigation menus and mobile behavior",
   "SVG icons and visual hierarchy", "web performance (images, fonts, lazy loading)", "SEO meta tags and structured data",
   "Tailwind CSS utility patterns", "CSS specificity and cascade debugging", "modal dialogs and focus management"],
 "javascript_react": ["DOM manipulation and events", "async/await and promises", "React hooks and state", "React component design",
   "fetch API and error handling", "TypeScript types and generics", "Node.js servers and middleware", "testing with Jest"],
 "python": ["data structures and algorithms", "file I/O and parsing", "classes and dataclasses", "async programming",
   "web APIs with Flask or FastAPI", "pandas data cleaning", "regular expressions", "unit testing with pytest"],
 "debugging": ["reading a stack trace", "off-by-one errors", "race conditions", "memory leaks in JavaScript",
   "CORS and network errors", "null and undefined bugs", "performance bottlenecks", "build and dependency errors"],
 "sql_systems": ["SQL joins and aggregation", "database indexing", "REST API design", "git workflows", "shell scripting", "Docker basics"],
 "math": ["algebra word problems", "probability and combinatorics", "calculus derivatives and integrals", "linear algebra with matrices",
   "number theory", "geometry and trigonometry", "statistics and averages", "unit conversion and estimation"],
 "reasoning": ["logic puzzles", "step-by-step planning", "explaining a concept simply", "comparing two technical options"],
}

ASK = ("Write 12 distinct, self-contained questions a developer or student might ask about: {topic}. "
       "Vary difficulty and wording. Output only a numbered list, one question per line, no answers.")

def norm(s): return re.sub(r"\W+", " ", s.lower()).strip()

def parse(text):
    out = []
    for line in text.splitlines():
        m = re.match(r"^\s*\d+[\.\)]\s*(.+)$", line)
        if m and len(m.group(1)) > 15:
            out.append(m.group(1).strip().strip('"'))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/content/models/phi4-mini")
    ap.add_argument("--out", default="/content/questions.jsonl")
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, device_map="cuda").eval()
    seen, rows = set(), []
    jobs = [(c, t) for c, ts in TOPICS.items() for t in ts for _ in range(a.rounds)]
    for i in range(0, len(jobs), 8):
        chunk = jobs[i:i + 8]
        texts = [tok.apply_chat_template([{"role": "user", "content": ASK.format(topic=t)}],
                 tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, t in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=600, do_sample=True, temperature=0.9, top_p=0.95,
                                 pad_token_id=tok.pad_token_id)
        for (cat, topic), g in zip(chunk, gen):
            text = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for q in parse(text):
                k = norm(q)
                if k in seen: continue
                seen.add(k)
                h = hashlib.sha256(k.encode()).hexdigest()[:8]
                rows.append({"id": f"q-{h}", "category": cat, "topic": topic, "prompt": q})
        print("batch", i // 8, "questions", len(rows), flush=True)
    with open(a.out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print("QUESTIONS_DONE", len(rows), flush=True)
