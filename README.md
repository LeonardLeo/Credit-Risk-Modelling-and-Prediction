# Credit Default Prediction

Predict whether each anonymized loan applicant profile in `public/test.csv` will default. The task is binary classification scored on positive-class F1; submissions are hard labels in `Credit Default`.

## Approach

The final model is a balanced logistic regression on hybrid-encoded categorical features:

- **Ordinal encoding** for 13 ordered profile bins (worst-to-best category lists preserve ranking).
- **One-hot encoding** (`drop="first"`) for `Home Ownership Profile`, the only unordered feature.
- **Constant columns dropped:** `Purpose Profile` and `Credit Issue Level` (single value in train).

The decision threshold is tuned on out-of-fold probabilities from 5-fold stratified CV, with the encoder refit inside each fold. The model is then refit on all training rows before predicting test labels.

## Validation and scores

| Method | OOF F1 | Notes |
|--------|--------|-------|
| All-ones baseline | 0.440 | Predict default for every row |
| Qwen Studio LightGBM | 0.459 | Ordinal maps + label encoding, 5-fold CV |
| Full-profile group-mean lookup | 0.462 | OOF default rate per 14-feature combination |
| **Final: hybrid logistic** | **0.464** | This submission |
| LightGBM variants (native cat, target-encoded) | 0.460–0.461 | Early-stop at ~5 trees |
| TDA per-row bridges (A/B/C) | 0.440–0.463 | See below |

Reported OOF F1 is from 5-fold stratified CV with `random_state=42`. Threshold selection on pooled OOF is mildly optimistic; expect some test-set wobble on 750 rows.

## Why this model

**Ceiling analysis.** After dropping two constant columns, the 14 usable features form only **88 distinct profile combinations** covering all 6,750 train and 750 test rows. Grouping on all features jointly explains about **5%** of target variance. In-sample full-profile lookup peaks near F1 0.473; honest OOF sits around 0.462–0.464. Gradient boosting (LightGBM, XGBoost) early-stops after a handful of trees because the signal is already captured by main effects.

**Encoding choice.** Pure one-hot logistic reached the same OOF F1 (0.464). Hybrid encoding is kept because it is the principled representation of ordered bins and matches the exploratory workflow.

**F1 threshold.** The tuned threshold (~0.35–0.40) is far below 0.5, which is expected when optimizing recall on a 28% positive class under a weak feature set.

## Experiments not shipped

Work was done in separate scripts; only `train.py` is the graded entry point.

**Heavy screening pipeline** (`train_2.py`, retired): 60 configurations (scalers × selectors × models), ADASYN, randomized LightGBM search. All candidates tied near 0.46 OOF; none beat the logistic model. ADASYN on encoded categoricals and double imbalance correction were methodologically flawed.

**Topological data analysis** (`train_tda.py`, `test_tda_bridges.py`): Faithful reproduction of a persistent-homology barcode pipeline (hybrid encode → MinMax → PCA → class balancing → 60% landmark sets → `ripser` H0/H1 barcodes → shuffle → train). On combined barcode statistics, bag-level F1 reached 0.90–0.98. That task classifies which **class distribution** a large same-class subsample came from, not individual applicants.

Per-applicant bridges tested with honest 5-fold OOF:

| Bridge | OOF F1 |
|--------|--------|
| A: local neighborhood barcodes → classifier | 0.440 |
| B: PCA + local barcode features | 0.463 |
| C: distance to class barcode prototypes | 0.000 |

Option C failed because row-level neighborhood prototypes are nearly identical across classes (distance scores ~10⁻⁹). TDA validates class-shape separation at subsample scale but does not improve per-row F1 on this capped dataset.

**Profile lookup** (earlier `train.py`): OOF group-mean default rate over the full feature tuple. Slightly below hybrid logistic; retained as a ceiling reference.

## Limitations

- Visible features explain little variance; leaderboard spread (roughly 0.46–0.54 on 750 test rows) is largely sampling noise around a ~0.46 expectation.
- No private holdout score is available locally.
- `Id` was checked for leakage (zero train/test overlap, flat target rate across Id blocks); it carries no signal.

## Run

```bash
pip install -r requirements.txt
python train.py
```

Output: `submission/submission.csv` only.

## Requirements

Python 3.11. Dependencies: `numpy`, `pandas`, `scikit-learn` (pinned in `requirements.txt`).
