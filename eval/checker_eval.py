"""
Checker on/off evaluation for SciBot.

For every item in items.json this script:
  1. Generates a DRAFT answer from the retrieved passages (Checker OFF result).
  2. Runs SciBot's real CheckerAgent prompt on that draft (Checker ON result).
  3. Optionally asks an LLM judge to count unsupported claims in both answers.
  4. Writes results.csv (for hand scoring) and results.json.

Run from the scibot repo root:
    uv run python eval/checker_eval.py --items eval/items.json --judge

Needs a Gemini key in GOOGLE_API_KEY (or pass --provider / --model for another LLM).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

# Make `import app...` work when run as `python eval/checker_eval.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.agent.checker import CHECKER_HUMAN, CHECKER_SYSTEM, CheckerAgent, _build_excerpts, _parse_result
from app.agent.state import SourceRecord
from app.config.llm_model import get_llm

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

GENERATOR_SYSTEM = """\
You are SciBot, a research assistant. Answer the user's question using the
numbered sources below. Cite sources inline as [N]. Be informative and
complete. If the sources do not contain the answer, say what you can.
"""

GENERATOR_HUMAN = """\
## Question
{query}

## Sources
{sources}
"""

JUDGE_SYSTEM = """\
You are a strict evaluator. Break the ANSWER into its individual factual
claims. For each claim decide whether the SOURCES directly support it.
Judge only from the sources, never from your own knowledge.

Return ONLY a JSON object, no markdown fences:
{{
  "claims": [{{"claim": "<text>", "supported": <true|false>}}, ...]
}}
"""

JUDGE_HUMAN = """\
## Sources
{sources}

## ANSWER
{answer}
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_records(passages: list[dict], snippet_chars: int) -> list[SourceRecord]:
    """Turn items.json passages into SourceRecords, as the app's extract_sources does."""
    records = []
    for i, p in enumerate(passages, start=1):
        records.append(
            SourceRecord(
                ref_id=i,
                title=p.get("title", f"Source {i}"),
                url=p.get("url", ""),
                source_type="vector_store",
                tool_name="search_storage",
                snippet=p["text"][:snippet_chars],
            )
        )
    return records


def manifest(records: list[SourceRecord]) -> str:
    lines = ["## Available Sources"]
    for r in records:
        lines.append(f"[{r.ref_id}] {r.title} ({r.source_type}) — {r.url}")
    return "\n".join(lines)


def full_text_sources(passages: list[dict]) -> str:
    """Full passage text, used by the generator and the judge (not truncated)."""
    return "\n\n".join(f"[{i}] {p.get('title', '')}\n{p['text']}" for i, p in enumerate(passages, start=1))


def build_llm(args):
    cfg = {"provider": args.provider, "model": args.model, "temperature": 0}
    if args.api_key:
        cfg["api_key"] = args.api_key
    return get_llm(cfg)


def build_checker(llm) -> CheckerAgent:
    """Build a CheckerAgent that uses the real prompt/parser but skips the user DB config."""
    checker = object.__new__(CheckerAgent)
    prompt = ChatPromptTemplate.from_messages([("system", CHECKER_SYSTEM), ("human", CHECKER_HUMAN)])
    checker._chain = prompt | llm | JsonOutputParser()
    return checker


async def call_with_retry(fn, *a, retries: int = 4, delay: float = 15.0, **kw):
    """Retry on rate limits, which are common on the Gemini free tier."""
    for attempt in range(retries + 1):
        try:
            return await fn(*a, **kw)
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            if attempt < retries and ("429" in msg or "quota" in msg or "rate" in msg or "resource" in msg):
                wait = delay * (attempt + 1)
                print(f"    rate limited, waiting {wait:.0f}s ...")
                await asyncio.sleep(wait)
                continue
            raise


def cited_ids(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", text)}


async def judge(judge_chain, passages, answer) -> dict:
    out = await call_with_retry(
        judge_chain.ainvoke, {"sources": full_text_sources(passages), "answer": answer}
    )
    claims = out.get("claims", []) if isinstance(out, dict) else []
    unsupported = [c["claim"] for c in claims if not c.get("supported", True)]
    return {"n_claims": len(claims), "n_unsupported": len(unsupported), "unsupported": unsupported}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main_async(args) -> None:
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]

    llm = build_llm(args)
    checker = build_checker(llm)
    gen_chain = (
        ChatPromptTemplate.from_messages([("system", GENERATOR_SYSTEM), ("human", GENERATOR_HUMAN)])
        | llm
        | StrOutputParser()
    )
    judge_chain = (
        ChatPromptTemplate.from_messages([("system", JUDGE_SYSTEM), ("human", JUDGE_HUMAN)])
        | llm
        | JsonOutputParser()
    )

    rows: list[dict] = []
    for n, item in enumerate(items, start=1):
        q = item["question"]
        print(f"[{n}/{len(items)}] {q[:70]}")
        passages = item["passages"]
        records = make_records(passages, args.snippet_chars)

        # 1) Checker OFF: the generator's draft goes straight out
        draft = await call_with_retry(
            gen_chain.ainvoke, {"query": q, "sources": full_text_sources(passages)}
        )
        time.sleep(args.delay)

        # 2) Checker ON: the real Checker reviews the draft
        result = await call_with_retry(
            checker.arun, query=q, draft_answer=draft, sources_manifest=manifest(records), source_records=records
        )
        time.sleep(args.delay)
        final = result.corrected_answer

        row = {
            "id": item.get("id", n),
            "answerable": item.get("answerable", True),
            "question": q,
            "draft_answer": draft,
            "checked_answer": final,
            "checker_verified": result.verified,
            "checker_changed_answer": final.strip() != draft.strip(),
            "checker_flags": " | ".join(result.flags),
            "checker_ungrounded": " | ".join(result.ungrounded_citations),
            "checker_missing": " | ".join(result.missing_citations),
            "invalid_citations_off": sorted(cited_ids(draft) - set(range(1, len(passages) + 1))),
            "invalid_citations_on": sorted(cited_ids(final) - set(range(1, len(passages) + 1))),
        }

        # 3) Optional LLM judge (first-pass scoring; spot-check by hand)
        if args.judge:
            j_off = await judge(judge_chain, passages, draft)
            time.sleep(args.delay)
            j_on = await judge(judge_chain, passages, final) if row["checker_changed_answer"] else j_off
            time.sleep(args.delay)
            row.update(
                claims_off=j_off["n_claims"],
                unsupported_off=j_off["n_unsupported"],
                claims_on=j_on["n_claims"],
                unsupported_on=j_on["n_unsupported"],
                unsupported_claims_off=" | ".join(j_off["unsupported"]),
                unsupported_claims_on=" | ".join(j_on["unsupported"]),
            )
        # Columns for the hand-scored version
        row.update(hand_unsupported_off="", hand_unsupported_on="", notes="")
        rows.append(row)

        # Save after every item so a quota error does not lose progress
        _save(rows, args.out)

    _summary(rows, args)


def _save(rows, out_prefix: str) -> None:
    Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out_prefix}.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    keys = list(rows[0].keys())
    with open(f"{out_prefix}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _summary(rows, args) -> None:
    n = len(rows)
    changed = sum(r["checker_changed_answer"] for r in rows)
    print("\n" + "=" * 60)
    print(f"Items: {n}   snippet_chars: {args.snippet_chars}")
    print(f"Checker changed the answer: {changed}/{n}")
    print(f"Invalid [N] citations   OFF: {sum(bool(r['invalid_citations_off']) for r in rows)}   "
          f"ON: {sum(bool(r['invalid_citations_on']) for r in rows)}")
    if args.judge and "unsupported_off" in rows[0]:
        off = sum(r["unsupported_off"] for r in rows)
        on = sum(r["unsupported_on"] for r in rows)
        tot = sum(r["claims_off"] for r in rows)
        print(f"Unsupported claims (LLM judge)   OFF: {off}/{tot}   ON: {on}")
        un = [r for r in rows if not r["answerable"]]
        if un:
            print(f"  on unanswerable questions ({len(un)}): "
                  f"OFF {sum(r['unsupported_off'] for r in un)}  ON {sum(r['unsupported_on'] for r in un)}")
        ans = [r for r in rows if r["answerable"]]
        harmed = [r["id"] for r in ans if r["unsupported_on"] > r["unsupported_off"]]
        print(f"  items where Checker made it worse: {harmed or 'none'}")
    print(f"Saved: {args.out}.csv and {args.out}.json")
    print("Spot-check ~10 rows by hand before quoting the judge's numbers.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="eval/items.json")
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--provider", default="google_genai")
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--api-key", default=os.environ.get("GOOGLE_API_KEY", ""))
    ap.add_argument("--snippet-chars", type=int, default=300,
                    help="Chars of each source the Checker sees. 300 matches the app; try 1500 as a second run.")
    ap.add_argument("--judge", action="store_true", help="Also count unsupported claims with an LLM judge.")
    ap.add_argument("--delay", type=float, default=4.0, help="Seconds between calls (free-tier rate limits).")
    ap.add_argument("--limit", type=int, default=0, help="Only run the first N items (use 2 to test).")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
