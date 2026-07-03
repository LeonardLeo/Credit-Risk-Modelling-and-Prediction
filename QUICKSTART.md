# QUICKSTART — setup, per-task loop, and full workflow

The single entry document. Top is the fast path; the Detailed Workflow section at
the bottom is the full claim-to-submit reference.

## First-time setup (once)
1. Unzip `TASK_TEMPLATE.zip` somewhere you keep your work.
2. Keep this `TASK_TEMPLATE` folder as your master copy. Do not work inside it.

## Per task (every time)
1. Copy the whole `TASK_TEMPLATE` folder, rename the copy to your task name.
2. Drop the prepared data into it so `public/` (and `private/` for local grading)
   sit alongside the existing files.
3. In Cursor: File > Open Folder > select the task folder (the one containing
   `.cursor/`, not its parent). The rules load automatically.
4. Confirm rules loaded: Cursor Settings > Rules should list the rules. Or ask in
   chat "where must train.py write its output?" — a correct answer cites
   `submission/submission.csv` only.

## The per-task loop
1. Run `eda_probe.py` to dump the data inventory, then run
   `baseline_ceiling_probe.py` to get the baseline, ceiling, and spread.
2. Open `TASK_NOTES.md`. Work PART 1 of `PLAYBOOK.md` (universal checklist), then
   the matching modality section in PART 2. Tell Cursor: "Interview me to fill
   TASK_NOTES from description.md and the probe outputs, one section at a time. Do
   not guess." If the spread is tiny, consider flagging rather than building.
3. Build `train.py` with Cursor as assistant, following `05-modeling-process.mdc`:
   identify task + metric objective, use the baseline/ceiling, reach past the
   obvious default only where the data justifies it, iterate on the out-of-fold
   metric. It asks before modeling (strict mode). You own every call.
4. Write to `submission/submission.csv` only. Read from `public/` only.
5. Before submitting, run the gate in this order:
   - `@SELF_REVIEW_PROMPTS.md` prompts 1-3 (your 60%: leakage, competitiveness,
     does it solve the task)
   - `atd-autoQC.md` as a system prompt over your `train.py` + `README.md`
     (your 40%: surface hygiene). Fix every FAIL.
   - `@PRE_SUBMISSION_CHECKLIST.md` top to bottom.
6. Set the threshold in Studio (higher-better metric -> min; lower-better -> max).
   Grade Golden passes; Qwen fails 3+ of 5 valid runs.
7. Upload INDIVIDUAL files (train.py, requirements.txt, README.md, helpers) — not a
   zip. Submit for review.

## Pulling reference docs into a Cursor chat
Type `@` then the filename: `@TASK_NOTES.md`, `@PLAYBOOK.md`,
`@PRE_SUBMISSION_CHECKLIST.md`, `@DEPENDENCY_REFERENCE.md`,
`@SELF_REVIEW_PROMPTS.md`.
The `.cursor/rules/*.mdc` files load on their own — no need to @-mention them.

## Two reminders
- autoQC passing all green does NOT mean the solution is good. It only sees
  train.py + README.md and passes anything it cannot disprove. Leakage and weak
  models are caught by the self-review prompts, not autoQC.
- When leadership posts a rule change in Slack, edit the matching `.mdc` or
  reference file so Cursor never works from a stale rule.

---

# Detailed Workflow — claim to submit

The full reference path for a single task. The current flow runs inside Studio
(mlebench_aide world). Your first/calibration task is the exception: run it
locally, and pathing is not counted against you on that one.

## 1. Claim (one task at a time)
- Claim only an Unclaimed task; mark it Claimed by your name.
- Never hoard. One task at a time unless an EPM/TL gave explicit permission.

## 2. Prepare the data yourself
- In Studio: click Prepare Dataset, wait for Prepared: Yes, then Download
  Filesystem and confirm the public bundle has `train.csv`, `test.csv`,
  `sample_submission.csv`, `description.md`, and task files.
- Locally: run `prepare.py` via a runner from the task package root so it writes
  `public/` and `private/`. `prepare.py` exposes `prepare(raw, public, private)`
  and imports from `mlebench`; either `pip install -e .` the MLE-bench repo or
  stub the import with a minimal `run_prepare.py`.
- If the public bundle is empty or prepare fails/disabled: do NOT invent files.
  Use "Flag Underlying Task" / "Request check if task is valid" and move on.

## 3. Read before modeling
- Read `description.md`, the metadata, and `grade.py`.
- Identify: target definition, metric + direction, submission schema, available
  files, validation behaviour.
- Treat the shipped `leaderboard.csv` as stale. Check the real Kaggle leaderboard
  for the true competitive bar.

## 4. Analyze the data (PLAYBOOK PART 1 -> TASK_NOTES.md)
- Run `eda_probe.py` and `baseline_ceiling_probe.py` first.
- Target + metric direction; train/test + submission schema; missing values;
  categorical/numeric behaviour; leakage risks (duplicates, grouped entities,
  time/order); distribution shift; optional/auxiliary files; baseline/ceiling/
  spread.

## 5. Build correct first, then competitive
- Get a correct, reproducible pipeline that writes a valid
  `submission/submission.csv`.
- Use `grade.py` locally to catch invalid submissions and regressions.
- Then make it strong per `05-modeling-process` and PLAYBOOK PART 2: proper CV,
  in-fold encoding, tuning, calibration, retrain-on-all-data, ensembling — only
  what fits the data, metric, and compute. Iterate past your first score.

## 6. Compute tier
- Runs on a single A10 GPU (24 GB VRAM) with a 3.5-hour wall-clock limit; output
  is not streamed, so the run must finish unattended. Validate locally first.
- Early tabular tasks are CPU-friendly.
- If a GPU materially helps and CPU runtime would exceed ~10 min, rent a RunPod
  (~$0.60-$1/hr) rather than ship a pointlessly slow CPU run. Passive training
  wait is not counted as active work time.

## 7. Threshold (Studio)
- Higher-is-better (ROC AUC, accuracy, F1) -> set MINIMUM, leave max blank.
- Lower-is-better (RMSE, MAE, log loss) -> set MAXIMUM, leave min blank.
- At least one bound is required before eval/grading will run.
- Pick the boundary between "good" and "very good" from your own testing, and keep
  it robust to split variance (do not set it so tight a small shift flips it).

## 8. Grade Golden + Qwen eval
- Grade Golden: must complete, create the submission, and pass the threshold. If it
  fails, open Logs and check, in order: did `train.py` error? did it create
  `submission/submission.csv`? right columns/row count? threshold direction
  correct? did the script fail or just miss the threshold?
- Run Qwen 3.6 Plus (5 runs). Only completed, scored runs count. Blue failures
  (no submission / timeout / API issue) are not valid passes-or-fails.
- Ready when: Golden passes, submission is correct, and Qwen does not pass on >=3
  of 5 valid scored runs (and Golden is not beaten by Qwen).
- If Golden and Qwen converge (tiny separation), the task may be capped/
  uncalibratable — flag it rather than force a thin threshold.

## 9. Pre-submission
- Run every item in PRE_SUBMISSION_CHECKLIST.md.
- Run the reviewer's understanding prompt on yourself (SELF_REVIEW_PROMPTS.md).
- Run the atd-autoQC prompt over `train.py` + `README.md`.
- Record exact active-work minutes.

## 10. Submit
- Upload as INDIVIDUAL files, not a zip: `train.py`, `requirements.txt`,
  `README.md` (required), and any helper file required to run.
- Then Submit for Review. There is no send-back loop — submit work that does not
  need a second pass.
