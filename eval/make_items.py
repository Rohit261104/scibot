"""
Build eval/items.json from your own documents and a list of questions.

    python eval/make_items.py --docs eval/docs --questions eval/questions.txt

- eval/docs/       : .txt or .md files (copy text out of your PDF / Wikipedia page / paper).
- eval/questions.txt : one question per line. Put "[unanswerable]" at the start of a line for
                       questions the documents do NOT answer (the Checker should not let the
                       model invent answers to these).

For each question it picks the 4 best-matching chunks by simple keyword overlap
(no extra libraries), so the passages look like what search_storage would return.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

STOP = set(
    "a an the of to in on for and or is are was were be by with as at from that this it its what which who how why does do "
    "did can could should would about between into than then their there these those".split()
)


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


def chunk(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    out, i = [], 0
    while i < len(text):
        out.append(text[i : i + size])
        i += size - overlap
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="eval/docs")
    ap.add_argument("--questions", default="eval/questions.txt")
    ap.add_argument("--out", default="eval/items.json")
    ap.add_argument("--top", type=int, default=4)
    args = ap.parse_args()

    chunks = []  # (title, text, token Counter)
    for p in sorted(Path(args.docs).glob("*")):
        if p.suffix.lower() not in {".txt", ".md"}:
            continue
        for c in chunk(p.read_text(encoding="utf-8", errors="ignore")):
            chunks.append((p.stem, c, Counter(tokens(c))))
    if not chunks:
        raise SystemExit(f"No .txt/.md files found in {args.docs}")

    # inverse document frequency
    df = Counter()
    for _, _, cnt in chunks:
        df.update(cnt.keys())
    idf = {t: math.log(1 + len(chunks) / d) for t, d in df.items()}

    items = []
    lines = [l.strip() for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    for n, line in enumerate(lines, start=1):
        answerable = not line.lower().startswith("[unanswerable]")
        q = re.sub(r"^\[unanswerable\]\s*", "", line, flags=re.I)
        qt = tokens(q)
        scored = sorted(
            ((sum(idf.get(t, 0) * cnt[t] / (1 + cnt[t]) for t in set(qt)), title, text) for title, text, cnt in chunks),
            reverse=True,
        )[: args.top]
        items.append(
            {
                "id": n,
                "answerable": answerable,
                "question": q,
                "passages": [{"title": t, "url": t, "text": x} for _, t, x in scored],
            }
        )
    Path(args.out).write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(items)} items to {args.out} ({sum(not i['answerable'] for i in items)} unanswerable)")


if __name__ == "__main__":
    main()
