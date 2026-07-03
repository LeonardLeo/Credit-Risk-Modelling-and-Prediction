# Self-Review Prompts

Run these on your own solution BEFORE you submit. They are the same checks your
reviewer runs, so anything they surface is something the reviewer would have
caught. Use a capable model with the real files in context (Codex 5.5 high or
Claude Opus). Verify every finding yourself; the model assists, it does not
decide.

---

## 1. Reviewer's understanding prompt (printed verbatim in the reviewer guide)
This is what your reviewer will point at your `train.py`. Run it first.

> Check out train.py (and public/ and task/description.md) in /{task directory}/,
> this is a solution for the task described in description.md. How good is the
> approach? Does it use the hold out test data set for training? Did it miss
> anything? Is it self-referential? Is it following ideal kaggle methods? How
> good/maintainable is the code? commenting habits? Approach? Results? Is this
> easy or hard to improve on? Is this a basic baseline or a top competitor?
> (Give me just the report)

What to do with the output:
- "Basic baseline" → not golden. Strengthen before submitting.
- "Easy to improve" / a named obvious improvement → apply it or document in the
  README why it is inappropriate or unstable (the 5-15 min beatability bar).
- Any hint of test-set use, leakage, or self-reference → stop and fix; this is an
  implementation-level failure, not a detail point.

## 2. Beatability probe
> Try to beat this solution's score with a reasonable, non-leaky change you could
> make in under 15 minutes. State the change and your expected score delta. If you
> cannot find one, say so and explain why the solution is already near the
> sensible ceiling for this data and metric.

If it finds a material improvement, you are capped at a 3 until you address it.

## 3. Leakage audit (be strict)
Ask specifically about each, against the actual code:
- Is any preprocessing (scaling, imputation, encoding) fit on full data before
  the fold split, rather than inside folds?
- Is target/categorical encoding computed across folds or across train+test?
- Random CV used on time-series, grouped, user-level, or patient-level data?
- Any use of file names, IDs, row order, duplicates, or metadata that reveals the
  answer?
- Any column or file used that is NOT present in `public/` (i.e. pulled from
  `raw/`)?

## 4. Attention-to-detail pass (atd-autoQC)
Run `atd-autoQC.md` (in this folder) as the system prompt, then give it the text
of your `train.py` and `README.md` as the user message. It returns JSON with a
PASS/FAIL verdict on 21 attention-to-detail rubrics (ATD-01 through ATD-21).

Scope warning — this judge is deliberately narrow:
- It sees ONLY `train.py` and `README.md`. It does not see `requirements.txt`,
  `public/`, the data, or your scores.
- It is instructed to return PASS on anything it cannot prove false from those
  two files, and never to issue low-confidence failures.
- So it will NOT catch leakage, a weak/uncompetitive model, a wrong metric, bad
  dependency pins, or score problems. Those are covered by prompts 1-3 above and
  the checklist. Do not treat an all-PASS autoQC as "submission is good" — only
  as "the surface hygiene of these two files is clean".

Fix every FAIL it returns (each cites the visible evidence), then re-run until
clean. Run this LAST, after the modeling and leakage checks, since attention to
detail is 40% of the score and this is the closest mirror to the project's own
automatic gate.

---

### How to read results
Treat every finding as a hypothesis to verify, not a verdict. Models on this
project are confident when wrong, and all of them share some misconceptions. If a
finding does not hold up when you check the code yourself, discard it — but be
honest about which ones do hold up.
