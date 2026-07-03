# Pre-Submission Checklist — Imperium | MLE-Bench

Run every item before you upload. Each one maps to a documented rejection cause
or detail-point loss. Do not submit until every box is checked or consciously
N/A. Attention to detail is 40% of your score and the thing that off-boards
repeat offenders.

---

## 1. Submission output (highest-frequency rejection)
- [ ] `train.py` writes to `submission/submission.csv` — and ONLY there.
- [ ] Nothing is written to the folder root.
- [ ] You are not writing to both root and `submission/`.
- [ ] `submission/` is created by the script if missing.
- [ ] Row count, IDs, and column names match `sample_submission.csv` exactly.
- [ ] Prediction values are in the metric's expected range (e.g. probabilities in
      [0,1] for ROC AUC / log loss).
- [ ] Rows and IDs are derived from `public/test*` or `public/sample_submission*`,
      not hardcoded counts or ID ranges.
- [ ] `train.py` produces no other output files (no model pickle, no plots, no
      intermediate CSVs).

## 2. Entry point
- [ ] `python train.py` runs start to finish with no arguments.
- [ ] No `argparse` / `click` / `typer` / `sys.argv` parsing.
- [ ] No `input()` or interactive prompts.
- [ ] No reading the private holdout or `grade.py` path anywhere in `train.py`.
- [ ] No scoring/grading code left inside `train.py`.

## 3. Paths
- [ ] Inputs read from `public/` (matches local + Studio layout).
- [ ] No absolute or machine-specific paths.
- [ ] No pathing-candidate spam (no list of fallback Path() guesses).
- [ ] Uses ONLY files in `public/` + `description.md`. No reads from `raw/`, no
      column/file that did not survive into `public/`. (Using raw base files is an
      automatic rejection.)

## 4. Reproducibility & seeds
- [ ] Python `random` seeded.
- [ ] NumPy seeded.
- [ ] Model library seeded (LightGBM/XGBoost/CatBoost `random_state`, torch
      manual seed, etc.).
- [ ] Fold splits and any sampling seeded.
- [ ] Re-running reproduces the same `submission.csv` and score (CPU: exactly;
      GPU: small acceptable variance, kept well inside your threshold margin).

## 5. requirements.txt
- [ ] Every third-party package `train.py` imports is listed.
- [ ] No package listed that the script does not import.
- [ ] Every dependency pinned with `==` to a REAL version that exists on PyPI.
- [ ] No ranges (`>=`, `<`), no bare names, no "latest".
- [ ] Versions read from the environment that produced the submission
      (`pip freeze` / `python -c "import x; print(x.__version__)"`), not guessed.
- [ ] Installs clean on Python 3.11: `pip install -r requirements.txt` then
      `pip check` passes with no conflicts.
- [ ] If stdlib-only, a one-line comment in `requirements.txt` says so instead of
      leaving it empty.

## 6. Dependency anchors (see DEPENDENCY_REFERENCE.md)
- [ ] numpy stays `<2` (1.26.x).
- [ ] If torch used: 2.2.0 (torchvision 0.17.0 / torchaudio 2.2.0 / torchtext
      0.17.0).
- [ ] If TF used: 2.17.0 (tf-keras / keras 3.5.0).
- [ ] Nothing requires numpy>=2, torch>=2.3, or TF>=2.18.

## 7. No hidden failures
- [ ] No `warnings.filterwarnings("ignore")` / `simplefilter("ignore")`.
- [ ] No blanket `try/except: pass`, no swallowed exceptions.
- [ ] No stderr redirected to null.

## 8. Comments & docstrings
- [ ] One concise module docstring stating the approach.
- [ ] No comment references past iterations, reviewer feedback, or other files.
- [ ] No duplicated comments; no narration of obvious code.
- [ ] No commented-out executable blocks, no obsolete/old/unused branches.
- [ ] No placeholder markers (TODO, FIXME, TBD, placeholder, not implemented,
      quick hack, hardcoded for now, will update).
- [ ] No poorly named variables in the final version.
- [ ] No meta-commentary about the editing/LLM process anywhere.
- [ ] No AI-tell prose: no filler/hedging boilerplate, no fake certainty, no
      marketing adjectives (powerful/robust/seamless/leverage/utilize/delve), no
      "not only X but also Y" padding.
- [ ] No em-dashes (—) or curly quotes/apostrophes (use straight ' "); no emoji
      or decorative banners in comments/docstring/README.
- [ ] No literal provenance words in train.py or README (Claude, Codex, ChatGPT,
      LLM, "AI generated", "as requested", "per reviewer feedback", "previous
      iteration"). [autoQC ATD-16]
- [ ] No comment/docstring points the reader to README, Kaggle, or another file
      as the source of understanding. [autoQC ATD-19]

## 9. README.md (now REQUIRED)
- [ ] Present. (Required going forward; tasks before June 26th may get a revision
      reminder instead.)
- [ ] Explains modeling choices and solution development: baseline, validation
      scheme, tuning/ensembling/threshold work and results, the reported
      validation + final score.
- [ ] Notes any deliberate divergence from a top solution and any real limitation.
- [ ] If your score is far from the real Kaggle leaderboard, explains what you
      tried.
- [ ] If `train.py` makes any runtime network call / weight download, names the
      service/model/artifact.
- [ ] Concise and auditable. Not a research paper. No LLM slop, not verbose.

## 10. Clean folder
- [ ] No `__pycache__`, `.pyc`, `.DS_Store`, logs, notebooks, env folders.
- [ ] No scratch files or convenience grading/training scripts.
- [ ] Only the files needed to run and review the solution are present.

## 11. Modeling quality (is it actually golden?)
- [ ] Followed the process (05-modeling-process): identified the task + metric
      objective, found baseline and ceiling, reached past the obvious default only
      where the data justified it, iterated on the out-of-fold metric.
- [ ] Baseline-to-ceiling spread computed. If the spread is tiny (a weak solution
      already near the ceiling), you recognized the task is capped, documented it,
      and raised whether to FLAG rather than forcing a solution/threshold.
- [ ] Meets or exceeds the domain minimum bar (see 02-train-py-constraints / the
      "what good looks like" table).
- [ ] Proper CV for the domain (>=5 folds tabular; time-ordered for time series).
- [ ] Encoding/scaling fit inside folds — no leakage.
- [ ] At least one round of real hyperparameter tuning, documented if not in code.
- [ ] Every added technique moves the metric out-of-fold (no cleverness that does
      not help; no leftover over-engineering).
- [ ] Checked against the REAL Kaggle leaderboard, not the stale `leaderboard.csv`.
- [ ] A reviewer cannot meaningfully beat it with an obvious 5-minute change.
- [ ] Specifically: a reviewer could NOT beat your score by a material margin in
      5-15 min with a reasonable non-leaky change (if they could, it caps at a 3
      unless you documented why the stronger approach was inappropriate).
- [ ] Fits the runtime envelope: single A10 GPU, 24 GB VRAM, completes within the
      3.5-hour wall-clock limit unattended (no streamed output to watch).
- [ ] Objective is the top score on the STATED METRIC. "Beats Qwen" is a byproduct,
      not the target. (On some tasks Qwen loses to all-ones or sits at the ceiling;
      clearing it proves nothing.)
- [ ] You iterated past your first score.
- [ ] Remember local CV only estimates the graded score; you did not tune to a
      local decimal or set a threshold tight enough for split variance to flip.
- [ ] If a GPU would make this materially better/faster and CPU runtime exceeds
      ~10 min, you used a GPU (e.g. rented RunPod) rather than shipping a slow CPU
      run.

## 12. Threshold (set in Studio)
- [ ] Direction correct: higher-is-better metric (ROC AUC, accuracy, F1) → set
      MINIMUM, leave max blank. Lower-is-better (RMSE, MAE, log loss) → set
      MAXIMUM, leave min blank.
- [ ] Threshold separates "good" from "very good", based on YOUR testing.
- [ ] Golden solution passes the threshold.

## 13. Eval / calibration run
- [ ] Grade Golden completes, creates the submission, and passes.
- [ ] Qwen run done; only COMPLETED, actually-scored runs counted (blue failures =
      no submission/timeout/API issue do NOT count as valid).
- [ ] Qwen does not pass the threshold on at least 3 of 5 valid runs.
- [ ] Golden score is not beaten by Qwen.

## 14. Final sanity
- [ ] Fresh-environment rebuild from `requirements.txt` + rerun reproduces the
      submission and score.
- [ ] Active work time recorded in exact minutes.
- [ ] You can defend every modeling decision without citing an LLM.
- [ ] Ran `atd-autoQC.md` over `train.py` + `README.md`; every FAIL addressed and
      re-run clean. (Narrow gate: surface hygiene only, not leakage/score.)
- [ ] (Recommended) Ran the reviewer's understanding prompt on yourself (see
      SELF_REVIEW_PROMPTS.md) and resolved anything it surfaced.
- [ ] Uploading individual files (`train.py`, `requirements.txt`, `README.md`,
      helpers) — NOT a zip. A zip forces the reviewer to unpack and re-upload.

---

### The four questions a reviewer must answer fast
1. What does the solution do?
2. How do I run it?
3. Why is the modeling approach reasonable?
4. Does the score meet a defensible threshold?

If any answer is unclear from the submission, clean it up before uploading.
