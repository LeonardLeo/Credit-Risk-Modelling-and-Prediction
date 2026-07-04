# Credit Default Prediction

Binary classification on anonymized loan applicant profiles. The task metric is positive-class F1; the submission is hard labels in `Credit Default`.

## Solution

`train.py` drops two constant columns, hybrid-encodes the remaining categoricals (ordinal for 13 ordered bins, one-hot for `Home Ownership Profile`), and fits a balanced logistic regression. A decision threshold is tuned on out-of-fold probabilities, then the model is refit on all training rows to label the test set.

## Baseline and ceiling

Before modeling, EDA in the script prints class balance (28% default rate), the two constant features, and 88 distinct profile combinations across 6,750 rows. Predicting all defaults gives F1 0.440. Grouping on all 14 usable features and using each group's default rate as a score reaches about 0.462-0.464 out of fold; that is effectively the ceiling for these columns. Joint feature variance explains roughly 5% of the target.

## Validation

Five-fold stratified cross-validation with `random_state=42`. The hybrid encoder is refit inside each fold. Out-of-fold probabilities are pooled and scanned for the F1-maximizing threshold on `[0.05, 0.95)` in steps of 0.005. Reported validation score: **OOF F1 0.464** at threshold **0.400**. No private holdout score is available locally.

Threshold tuning on pooled OOF is mildly optimistic. The test set has 750 rows, so the graded F1 can move by more than the gap between candidates here.

## Modeling choices

LightGBM (including the Studio benchmark at OOF 0.459) and other tree models early-stop after a handful of trees and sit near 0.46. A full-profile lookup and pure one-hot logistic tie the hybrid model at ~0.464. Logistic regression on hybrid encoding is kept: it is at the ceiling, fast, and the ordinal maps match the feature semantics.

`class_weight="balanced"` handles the 72/28 class split. The tuned threshold is well below 0.5, which is normal when optimizing F1 on a minority positive class with weak features.

## Other work (not in `train.py`)

A multi-model screening pipeline (ADASYN, scalers, selectors, randomized LightGBM) produced no gain above ~0.46 and was dropped.

A persistent-homology barcode pipeline was reproduced faithfully (hybrid encode, MinMax, PCA, balanced landmark subsamples at 60%, `ripser` H0/H1 barcodes, shuffled combined dataset). Classifying those barcode rows reached F1 0.90-0.98, but that task labels which class a large same-class subsample came from, not individual applicants. Three per-row bridges (local barcode classifier, PCA plus barcodes, prototype distance) scored 0.440-0.463 OOF and did not beat the logistic model.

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
