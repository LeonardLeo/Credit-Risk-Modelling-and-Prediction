# Playbook — EDA, data pipeline, and modality techniques

The single reference for understanding a task and choosing an approach. Two parts:
a universal checklist every task gets, and per-modality sections that carry the
data pipeline, leakage traps, the minimum competitive bar, and the stronger
techniques to reach past the obvious first attempt. Scale effort to the task. The
discipline is constant, the depth is not.

Two scripts do the mechanical work so you spend your time on judgment:
- `eda_probe.py` dumps the schema/missing/duplicate/cardinality/correlation
  inventory to files you can read and hand to an LLM.
- `baseline_ceiling_probe.py` computes the naive baseline, the ceiling proxy, and
  the spread that decides how hard to work (or whether to flag).

Golden rule for this project: the benchmarked LLM sees ONLY `public/` and
`description.md`. Your EDA uses the same. Never inspect `raw/`, `task/`, `private/`,
or `grade.py` to inform the solution (you may read `grade.py` once to learn the
submission contract, but never use it as a feature or oracle).

---

## PART 1 — Universal checklist (every task)

Run `eda_probe.py` first, then answer each of these in TASK_NOTES.md before
modeling. If you cannot answer one from the visible files, that itself is a finding.

### A. Target & metric
- What exactly is predicted? One value per what unit (row, image, sequence)?
- What is the metric, and which direction is better? (Sets threshold direction.)
- What loss does the metric imply you should optimize? This is decisive:
  - R2 / MSE / RMSE  -> predict the conditional MEAN (L2).
  - MAE              -> predict the conditional MEDIAN (L1).
  - LogLoss / AUC    -> predict calibrated PROBABILITIES (not hard labels).
  - A log-scaled metric (RMSLE) -> model log-target; otherwise usually do NOT.
- Does the metric reward calibration, ranking, or point accuracy? They differ.

### B. Submission contract (read grade.py once)
- Exact column names and order, row count, one-row-per-what.
- ID type and matching rule (sorted? set-equal?). Are non-finite values rejected?
- Any range/clipping enforced, or is it on you to keep predictions sane?
- Build the submission shape from `public/test*` or `public/sample_submission*`,
  never from a hardcoded count or id list.

### C. Schema & shape
- Rows/cols in train vs test. Column dtypes. Which columns exist in train but not
  test (the target, and anything else — anything else is a red flag).
- Cardinality of every categorical / discrete column.
- Range, mean, spread, skew of every numeric column.

### D. Missingness
- Per-column missing rate, train vs test. Is missingness itself informative
  (correlated with target)? Is a column missing in test but not train (or vice
  versa)? That changes whether you can use it.

### E. Feature usefulness & dead features
- Does any feature have (near-)zero variance, or a value distribution in test that
  makes it useless? (A feature that is constant across the entire test set can do
  nothing, even if it varies in train.)
- How many DISTINCT input patterns actually exist? Few patterns => a hard ceiling;
  the task reduces to estimating a value per pattern. Check this early; it can
  collapse an apparently complex task into a simple one (and vice versa).
- Marginal signal of each feature toward the target (group-mean R2, correlation,
  simple univariate check).

### F. Distribution shift (train vs test)
- Compare each feature's distribution between train and test. New categories in
  test? Shifted numeric ranges? A feature whose test distribution differs hard
  limits how much it can help and may need robust handling.

### G. Structure that breaks naive CV (the leakage section — be strict)
- Duplicates: exact and near-duplicate rows. Expected for binned data; dangerous
  if they cross the train/val split as the SAME entity.
- Grouped entities: multiple rows per user/patient/item/group. If so, random CV
  leaks — you need GroupKFold on the entity.
- Temporal/order effects: any date/sequence/index implying time. If so, random CV
  leaks the future — use time-ordered splits.
- ID semantics: is the id random (no signal) or does it encode order/group? Using a
  meaningful id as a feature is usually leakage. A random/opaque id is never a
  feature.
- Target leakage: any feature computed using the target, or only knowable
  post-outcome.

### H. Ceiling & baseline (do this before building) — run baseline_ceiling_probe.py
- Establish a naive baseline (global mean/median/majority) and its score.
- Establish an honest ceiling proxy with a simple conditional estimator under
  proper CV (group-mean encoding for tabular; a quick cheap version of the real
  approach for other modalities).
- Compute the SPREAD between the weak baseline and the ceiling. This frames every
  later decision and the threshold.
- Capped-task check: if a weak or one-feature solution already lands near the
  ceiling (the spread is tiny), the task cannot separate a strong solution from a
  weak one. Estimate cleanly, document the ceiling, and raise it as a possible
  FLAG rather than grind. Confirm a suspected cap with a variance decomposition:
  between-group variance is the achievable R2 share; within-group is irreducible
  from the visible features.
- Local vs graded score: CV on public data only ESTIMATES the private grade. The
  real score can move by more than a typical winning margin when the split changes.
  Never treat a local decimal as the final score, and never set a threshold so
  tight that normal split variance would flip it.

### I. Auxiliary / optional files
- Are there extra CSVs, metadata, sidecar files in `public/`? Ignoring useful
  optional data is a documented quality failure. Using files NOT in `public/` is a
  rejection. Confirm what is actually present.

---

## PART 2 — Modality sections

Each section: modality-specific EDA, the pipeline shape, leakage traps, the minimum
competitive bar, the over-engineering trap, and stronger techniques to reach past
the obvious first attempt. The technique lists are a menu, not a checklist — adopt
only what the data and metric justify, measured out-of-fold.

### Tabular

EDA focus
- Per-column type/cardinality/missingness/range. Target distribution and the loss
  it implies (mean vs median vs probability).
- Count distinct input patterns; estimate the ceiling with group-mean encoding.
- Categorical vs numeric handling; high-cardinality categoricals need target
  encoding (out-of-fold) not naive one-hot.

Pipeline
- Impute (fit on train folds only). Encode categoricals INSIDE folds. Scale only if
  the model needs it (trees do not).
- Model: gradient-boosted trees (LightGBM/XGBoost/CatBoost) as the workhorse;
  linear/regularized models as a baseline and sometimes the right answer for tiny
  feature sets.
- CV: StratifiedKFold for classification / binned target for regression; >=5 folds.
- Tuning: a focused sweep of learning rate, depth/leaves, regularization, min child
  samples. Document it.

Leakage traps
- Target/category encoding computed across all of train (must be OOF).
- Scaler/imputer fit on full data before the split.
- Duplicate rows or grouped entities leaking across folds.

Minimum bar / over-engineering trap
- Bar: GBDT or well-chosen linear, correct in-fold encoding, >=5-fold CV, one round
  of tuning.
- Trap: reaching for tuned GBDT + Optuna when the feature set is tiny and a smoothed
  conditional mean is optimal. Match the estimator to the loss; prove the fancy
  option does not beat it rather than assuming it does.

Stronger techniques (beyond the first-try default)
- Out-of-fold target encoding with smoothing for high-cardinality categoricals
  (check cell counts first: large cells make smoothing a no-op).
- Metric-matched objective: quantile/pinball loss for MAE, tweedie for skewed
  non-negative targets, a custom eval matching the exact metric.
- Feature engineering: interactions, ratios, count/frequency encodings, per-group
  aggregate stats, valid target-lagged features.
- Monotonic constraints where the domain says a feature is monotone.
- Ensemble GBDT families and blend with a linear model; stack only when it
  demonstrably beats a single strong model.
- Probability calibration (isotonic/Platt) when the metric rewards calibration.
- Post-hoc threshold tuning for F1/balanced accuracy on OOF predictions.
- Retrain on all data with the CV-chosen settings for the final fit.

### NLP / Text

EDA focus
- Text length distribution (tokens, not just chars) -> sets max_length / truncation.
- Class balance for classification; label noise; duplicate or near-duplicate texts.
- Language(s), domain, presence of structure (HTML, code, emoji). Train/test domain
  shift.

Pipeline
- Tokenize with the model's own tokenizer; set padding and truncation to the length
  distribution (do not truncate away the signal).
- Backbone: a pretrained transformer (BERT-class or better) fine-tuned on the task.
  TF-IDF + linear is a baseline/sanity check, not a golden solution on its own.
- Train >=3 epochs with a learning-rate schedule (warmup + decay); monitor a held-out
  fold; use the metric, not just loss.

Leakage traps
- Deduplicate BEFORE splitting, or the same text lands in train and val.
- Group leakage when multiple rows share an author/source/thread -> group split.
- Fitting any vectorizer/encoder on train+test together.

Minimum bar / over-engineering trap
- Bar: fine-tuned pretrained transformer, correct tokenization/padding/truncation,
  LR schedule, >=3 epochs.
- Trap: a frozen encoder + linear head with no fine-tuning, or claiming a CPU TF-IDF
  pipeline is enough "to run anywhere" — the benchmarked LLM has GPU + pretrained
  models, so should you.

Stronger techniques (beyond the first-try default)
- Choose the backbone to the task (domain-pretrained models beat vanilla BERT on
  domain text; longformer/bigbird for long inputs).
- Discriminative fine-tuning: layer-wise LR decay, warmup + cosine schedule.
- Pooling beyond CLS (mean/max/attention pooling) when it helps.
- Multi-sample dropout, SWA/EMA of weights, adversarial (FGM/PGD) fine-tuning.
- Pseudo-labeling / back-translation augmentation where label-preserving.
- Ensemble across seeds/folds; average logits, not hard labels.
- Class imbalance: focal or class-weighted loss, not just resampling.

### Vision

EDA focus
- Image count, resolution distribution, aspect ratios, channel layout (RGB/gray).
- Class balance; mislabeled/corrupt images; duplicates.
- Whether resize/crop convention must match the pretrained backbone's expectation.

Pipeline
- Resize/normalize to the backbone's convention (e.g. ImageNet mean/std). Match the
  expected input size.
- Backbone: pretrained CNN/ViT (EfficientNet-B4-class or better) fine-tuned
  end-to-end. Not training from scratch on a small set.
- Augmentation pipeline on TRAIN ONLY (flips/crops/color as appropriate to the
  domain — some augmentations destroy label-relevant info, e.g. flips on
  text/medical laterality).
- Mixed precision and sensible batch size for the 24GB A10; fits the 3.5h budget.

Leakage traps
- Applying training augmentations to validation/test.
- Duplicate or same-patient/same-scene images across the split -> group split.
- Normalizing with statistics computed over train+test.

Minimum bar / over-engineering trap
- Bar: pretrained backbone fine-tuned end-to-end, correct resize/normalize,
  train-only augmentation.
- Trap: from-scratch CNN on small data; or a classic CPU feature + SVM justified by
  "accessibility." Same rebuttal as NLP.

Stronger techniques (beyond the first-try default)
- Stronger backbone than the baseline (EfficientNet/ConvNeXt/ViT) fine-tuned
  end-to-end; test-time augmentation for the final predictions.
- Progressive resizing, mixup/cutmix where label-preserving, RandAugment tuned to
  the domain.
- EMA of weights, cosine schedule with warmup, label smoothing for classification.
- Fold ensembling and TTA; multi-crop inference.

### Time series / Forecasting

EDA focus
- The time index: frequency, gaps, ordering, multiple series (per store/item/sensor).
- Trend, seasonality (daily/weekly/yearly), level shifts, stationarity.
- Train/test split point in time; forecast horizon; whether test is strictly future.
- Target distribution and metric (often RMSE/MAE/RMSLE — set transform accordingly).

Pipeline
- Features: lags, rolling stats (mean/std/min/max), calendar features (dow, month,
  holidays), and per-series identifiers. Compute lags PER SERIES.
- CV: time-ordered only — expanding or rolling-origin (TimeSeriesSplit / purged
  folds). Never random KFold.
- Model: temporal-aware GBDT with lag features, or a sequence model (LSTM/TFT) with a
  proper look-back window. Often the GBDT-with-lags is the strong, simple answer.

Leakage traps (the worst-offending modality)
- Lags/rolling features computed across the train/test boundary or across series.
- Random CV on ordered data (leaks the future).
- Scaling/encoding fit using future rows.
- Target leakage from features only known after the prediction time.

Minimum bar / over-engineering trap
- Bar: temporal features, time-respecting CV, lag-based GBDT or proper sequence model.
- Trap: a heavy deep model when lag-GBDT matches it; or any random-shuffle CV, which
  is an automatic implementation failure here.

Stronger techniques (beyond the first-try default)
- Metric-matched loss; choose direct multi-horizon vs recursive forecasting.
- Fourier terms for seasonality; holiday/event features.
- Target transforms (log/Box-Cox) when variance scales with level.
- Hierarchical reconciliation for grouped series; per-series vs global model.
- Sequence models (TFT, N-BEATS, DeepAR) when lag-GBDT plateaus and data supports.

### Multimodal

EDA focus
- Inventory every modality present (text, image, tabular, audio) and confirm each is
  actually populated for most rows. Per-modality missingness.
- Alignment key: how modalities join per example. Class balance overall.
- Whether one modality dominates (a unimodal model may already be near-ceiling — test
  this; it changes how much fusion effort is justified).

Pipeline
- Process each modality with an appropriate backbone (text transformer, vision CNN/
  ViT, tabular encoder). Produce per-modality representations or scores.
- Fuse: late fusion (combine per-modality scores/embeddings) at minimum; joint
  fusion if justified. Confirm the final model actually USES every modality —
  ablate each and show it contributes.
- Per-modality preprocessing as in the single-modality sections above.

Leakage traps
- Any single modality leaking the target (e.g. an id-like field in the tabular part).
- Fold splits that separate modalities of the same entity inconsistently.
- Per-modality encoders fit on full data.

Minimum bar / over-engineering trap
- Bar: each modality processed by a suitable backbone, at least late fusion, every
  modality demonstrably used.
- Trap: dropping a modality, or flat-concatenating raw features with no
  modality-specific preprocessing. Also: heavy joint-fusion architecture when a
  unimodal model is already at the ceiling — prove fusion helps before shipping it.

Stronger techniques (beyond the first-try default)
- Modality dropout during training for robustness.
- Attention-based fusion when it beats late fusion on the metric.
- Per-modality backbones tuned as in their single-modality sections.

---

## How to use this with the rest of the template
- Run `eda_probe.py`, then work PART 1 into TASK_NOTES.md for every task.
- Run `baseline_ceiling_probe.py` to get the spread before building (section H).
- Open the matching PART 2 section once you know the modality; let it shape the
  pipeline, the leakage checks, and which stronger techniques are worth trying.
- The process rule (05-modeling-process) governs the order of operations; this
  playbook is its per-modality detail.
- Cross-check the final solution against SELF_REVIEW_PROMPTS.md (leakage,
  competitiveness) and atd-autoQC.md (surface hygiene) before submitting.
