# Checker on/off evaluation

Question answered: **does SciBot's Checker agent reduce unsupported claims?**

How it works: the same draft answer is scored two ways. "Checker OFF" is the draft as the
Generator wrote it. "Checker ON" is what comes out after SciBot's real CheckerAgent prompt
reviews that draft. Same draft, same sources, so the only difference is the Checker.

## Steps (about 30 minutes)

1. Copy this `eval` folder into the root of your scibot repo (next to `app`).
2. Put the text of your sources in `eval/docs/` as `.txt` or `.md` files
   (one PDF/paper, one Wikipedia page, one web page: 3 files is enough).
3. Write `eval/questions.txt`: 20 lines, one question each. 15 questions the documents
   answer, and 5 they do NOT answer, each starting with `[unanswerable]`.
4. Build the items file:
   ```
   uv run python eval/make_items.py
   ```
5. Test with 2 items first, so a mistake costs 2 calls, not 80:
   ```
   uv run python eval/checker_eval.py --limit 2 --judge
   ```
6. Full run, which prints a summary and writes `eval/results.csv`:
   ```
   uv run python eval/checker_eval.py --judge
   ```
7. Second run with the Checker seeing more of each source (see "Known weakness" below):
   ```
   uv run python eval/checker_eval.py --judge --snippet-chars 1500 --out eval/results_1500
   ```

Set `GOOGLE_API_KEY` first (PowerShell: `$env:GOOGLE_API_KEY="..."`).

## Scoring by hand (do this for at least 10 rows)

The LLM judge gives a fast first count, but it is the same kind of model as the Checker, so
check it. In `results.csv`, for each row read `draft_answer` and `checked_answer` against the
passages in `results.json`. Count claims the passages do not support and write the counts in
`hand_unsupported_off` and `hand_unsupported_on`. Report the hand counts on slides; use the judge
numbers as a cross-check.

## What to put on the slide

| | Checker OFF | Checker ON |
|---|---|---|
| Unsupported claims (20 questions) | X | Y |
| Answers with an invalid [N] citation | A | B |
| Unanswerable questions answered anyway | C / 5 | D / 5 |

Also say how many answers the Checker changed, and whether it ever made an answer worse
(the summary prints these).

## Known weakness to be ready for

In the app, the Checker only sees the first 300 characters of each source
(`rec.snippet[:300]` in `checker.py`, `_build_excerpts`). A claim that is true but sits further
into a chunk can look "unsupported" to it. Run 7 shows the effect of this: if results improve a
lot at 1500 characters, say so as a limitation and a one-line fix (pass longer excerpts).

## Honest limits

20 questions on 3 sources is a small test. Say "in a small test of 20 questions", not "the
Checker is X% effective". One LLM generates, checks and judges, so errors can be correlated.
