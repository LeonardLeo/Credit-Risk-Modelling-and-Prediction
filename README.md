# Credit Default Prediction

Binary classification on anonymized loan applicant profiles. The task metric is positive-class F1; the submission is hard labels in `Credit Default`.

## Solution

`train.py` drops two constant columns, ordinal-encodes all 14 usable profile bins (worst-to-best order, including `Home Ownership Profile` as Home Mortgage then Rent), and fits a balanced logistic regression. A decision threshold is tuned on out-of-fold probabilities, then the model is refit on all training rows to label the test set.

## Baseline and ceiling

Before modeling, EDA in the script prints class balance (28% default rate), the two constant features, and 88 distinct profile combinations across 6,750 rows. Predicting all defaults gives F1 0.440. Grouping on all 14 usable features and using each group's default rate as a score reaches about 0.462-0.464 out of fold; that is effectively the ceiling for these columns. Joint feature variance explains roughly 5% of the target.

## Validation

Five-fold stratified cross-validation with `random_state=42`. The ordinal encoder is refit inside each fold. Out-of-fold probabilities are pooled and scanned for the F1-maximizing threshold on `[0.05, 0.95)` in steps of 0.005. Reported validation score: **OOF F1 0.464** at threshold **0.400**. No private holdout score is available locally.

Threshold tuning on pooled OOF is mildly optimistic. The test set has 750 rows, so the graded F1 can move by more than the gap between candidates here.

## Model selection

Selection rule: among honest per-applicant out-of-fold scores (5-fold stratified CV, `random_state=42`, encoder refit inside each fold), keep the approach with the highest OOF F1. Ties go to the simpler, faster model.

| Candidate | OOF F1 | Notes |
|-----------|--------|-------|
| All-ones baseline | 0.440 | Predict default for every row |
| Qwen Studio LightGBM | 0.459 | Ordinal maps + label encoding |
| LightGBM / XGBoost (tuned variants) | 0.460-0.461 | Early-stop at ~5 trees |
| Full-profile group-mean lookup | 0.462 | OOF default rate per 14-feature combination |
| TDA bridge B (PCA + local barcodes) | 0.463 | Did not beat logistic |
| **Ordinal logistic (shipped)** | **0.464** | `class_weight="balanced"`, threshold 0.400 |

A separate screening pass over 60 configurations (5 models x 4 scalers x 3 selectors, with ADASYN) also topped out near 0.465 OOF; the best screened row was logistic regression, within noise of the final pipeline. Tree models and the profile lookup do not beat logistic on this metric. Logistic is at the feature ceiling, runs in seconds on CPU, and needs only the three packages in `requirements.txt`.

## Modeling choices

All features are ordinal-encoded; `Home Ownership Profile` was initially one-hot but moved to ordinal (Home Mortgage before Rent by default rate) with no change in OOF F1.

`class_weight="balanced"` handles the 72/28 class split. The tuned threshold is well below 0.5, which is normal when optimizing F1 on a minority positive class with weak features.

## Other work (not in `train.py`)

A multi-model screening pipeline (ADASYN, scalers, selectors, randomized LightGBM) produced no gain above ~0.46 and was dropped.

A persistent-homology barcode pipeline was reproduced faithfully (ordinal encode, MinMax, PCA, balanced landmark subsamples at 60%, `ripser` H0/H1 barcodes, shuffled combined dataset). Classifying those barcode rows reached F1 0.90-0.98, but that task labels which class a large same-class subsample came from, not individual applicants. Three per-row bridges (local barcode classifier, PCA plus barcodes, prototype distance) scored 0.440-0.463 OOF and did not beat the logistic model.

## Limitations

The feature set is capped: 88 recurring profiles, weak separation within each profile, and no `Id` leakage (checked). Leaderboard scores on 750 rows span roughly 0.46-0.54; values above the ~0.47 in-sample lookup ceiling are likely test-set variance, not a stronger model.

## Run

Python 3.11. From a clean environment:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pip check
python train.py
```

On Linux/macOS, activate with `source .venv/bin/activate`.

Output: `submission/submission.csv` only. Verified in a local Python 3.11 venv with `pip check` passing.
