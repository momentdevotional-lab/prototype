"""Fetch a web page and return readable text, for grounding answers.

Only http/https. Caps the body size and text length. Uses the standard library.
The search step is a separate backend; this module only reads pages found by it.
"""
import html, re, urllib.request

MAX_BYTES = 2_000_000
MAX_CHARS = 8_000

def read_page(url: str) -> str:
    if not re.match(r"^https?://", url):
        raise ValueError("only http/https URLs")
    req = urllib.request.Request(url, headers={"User-Agent": "dcai-reader/0.1"})
    with urllib.request.urlopen(req, timeout=15) as r:
        raw = r.read(MAX_BYTES).decode("utf-8", errors="replace")
    raw = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
    text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_CHARS]

if __name__ == "__main__":
    import sys
    print(read_page(sys.argv[1]))
