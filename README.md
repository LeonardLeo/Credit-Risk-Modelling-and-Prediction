# Credit Risk Modelling and Prediction

An applied credit risk study using anonymised borrower profiles. The project examines how much information is retained when detailed financial records are reduced to broad categories, and whether the remaining information can support meaningful default prediction.

The work combines exploratory analysis, interpretable classification and an investigation of topological features. It also examines what happens when a model encounters a borrower profile that was not present during training.

## Data at a glance

| Measure | Value |
| --- | ---: |
| Labelled records | 6,750 |
| Unlabelled records | 750 |
| Recorded profile characteristics | 16 |
| Characteristics used for modelling | 14 |
| Distinct labelled profiles | 88 |
| Default events | 1,902 (28.18%) |

The records represent aggregated, anonymised profiles rather than original individual financial measurements. Many borrowers have identical features but different outcomes. This limits the granularity of any prediction.

![Observed default rates across all 88 profiles](docs/assets/profile-distribution.svg)

All 88 profiles have both defaulting and non-defaulting records. Observed profile default rates range from 4.35% to 59.09%, even though the underlying features cannot distinguish borrowers within a profile. Regenerate this figure with `python -m credit_risk.figures`.

See [data provenance and field definitions](data/README.md) before interpreting the results.

## What the project does

1. Validates the data schema, identifiers, labels and category values.
2. Summarises missingness, repeated profiles, feature distributions and observed default rates.
3. Fits a balanced logistic regression with explicit ordinal encoding. A categorical encoding option tests sensitivity to the ordering assumptions.
4. Uses nested stratified cross-validation to select classification thresholds without using the outer validation labels. A separate profile-group evaluation tests transfer to unseen profiles.
5. Fits a sigmoid probability calibrator using inner-fold predictions, evaluates probability accuracy and exports both raw scores and probability estimates.
6. Fits the final model on the labelled data and generates scores for the unlabelled records, alongside an interactive HTML analytical report.
7. Optionally investigates persistent homology in local neighbourhoods of the feature space using the same evaluation procedure.

## Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python train.py
python -m unittest discover -s tests -v
```

Open `outputs/report.html` in a browser. The report is generated from the run and does not require a web server.

For matched-fold feature removal and category-level analysis of the ordinal model:

```bash
python -m credit_risk.interpretation
```

Open `outputs/interpretation.html` to inspect feature sensitivity, variation across the five folds, and observed versus estimated default rates by category.

To examine the encoding assumptions or topological features separately:

```bash
python train.py --model categorical --output outputs/categorical
python -m pip install -r requirements-research.txt
python train.py --model topology --output outputs/topology
python -m credit_risk.compare outputs
```

Open `outputs/comparison.html` for a single comparison of all three modelling approaches.

To investigate the role of reporting information and assemble the complete research workspace:

```bash
python -m credit_risk.robustness
python -m credit_risk.workspace outputs
```

Open `outputs/index.html`. It links all six analytical reports and summarises the main findings. Generate the ordinal interpretation and all three model runs first.

## Research workspace preview

Actual Chromium captures from the successful research and browser verification run.

![Research workspace and report navigation](docs/assets/screenshots/workspace.png)

<details>
<summary>Data, model diagnostics, feature interpretation and reporting sensitivity</summary>

![Ordinal model and profile distribution](docs/assets/screenshots/ordinal.png)

![Held-out model diagnostic charts](docs/assets/screenshots/diagnostics.png)

![Feature sensitivity report](docs/assets/screenshots/interpretation.png)

![Reporting sensitivity and model comparison](docs/assets/screenshots/robustness.png)

</details>

Reproduce all captures by following the run instructions above and running the browser checks. See [verification history](https://github.com/LeonardLeo/credit-default-prediction-ai-big-data/actions) for the associated results.

## Output files

| File | Contents |
| --- | --- |
| report.html | Data quality, ROC and precision-recall curves, score distributions, reliability plots, threshold explorer and limitations |
| metrics.json | Pooled and fold-level validation metrics, thresholds and training configuration |
| profile_summary.csv | Observed default counts and rates for each labelled profile |
| feature_summary.csv | Counts, missing values and cardinality by feature |
| feature_effects.csv | Logistic coefficients on the fitted feature scale |
| interpretation.html | Ordinal-model feature removal and category diagnostics |
| feature_ablation_summary.csv / feature_ablation_folds.csv | Matched-fold AUC changes and fold variation |
| category_diagnostics.csv | Observed and estimated rates, sample counts and flagged shares |
| robustness.html | Matched comparison of financial and reporting feature groups |
| reporting_sensitivity.csv / reporting_resampling.csv | Paired model results and conditional profile-resampling ranges |
| index.html | Unified research workspace |
| validation_predictions.csv | Out-of-fold scores and decisions for both validation schemes |
| predictions.csv | Identifier, weighted model score, estimated probability and predicted default indicator |
| model.joblib | Fitted pipeline, probability calibrator, feature schema and chosen threshold |

The weighted model score and sigmoid-adjusted probability estimate are separate outputs. The latter is evaluated on outer-fold predictions against a training-prevalence reference. Neither establishes an externally validated probability of default. The classification threshold is a research setting, not a lending policy.

## Interpretation

The first verified nested evaluation found modest separation between the two outcome classes:

| Model | Row F1 | Row ROC AUC | Unseen-profile F1 | Unseen-profile ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| Ordinal logistic | 0.464 | 0.604 | 0.459 | 0.596 |
| Categorical logistic | 0.464 | 0.599 | 0.456 | 0.590 |
| Topological features | 0.459 | 0.605 | 0.456 | 0.591 |

These results are from the [verified run](https://github.com/LeonardLeo/credit-default-prediction-ai-big-data/actions/runs/48101576584), before the separate calibration diagnostics were introduced. They describe the raw scores and fold-specific decisions. The simpler ordinal representation remains the default; topological features did not consistently improve individual prediction. Fresh results are generated when the project is run.

A subsequent [verified probability evaluation](https://github.com/LeonardLeo/credit-default-prediction-ai-big-data/actions/runs/48103364401) returned the following Brier scores (lower is better):

| Model | Row, calibrated | Unseen profile, calibrated |
| --- | ---: | ---: |
| Ordinal logistic | 0.1963 | 0.1973 |
| Categorical logistic | 0.1967 | 0.1983 |
| Topological features | 0.1963 | 0.1979 |
| Training prevalence reference | 0.2024 | 0.2024 |

The ordinal model's unadjusted row Brier score was 0.2406. Calibration improved the score, but the advantage over the prevalence reference was small. These are internal validation results, not external lending performance.

The profile-group analysis is particularly important because random row splits can put identical profile descriptions in both training and validation. Even group-based validation cannot establish performance on a new lender, geography or time period.

Read [methodology and limitations](docs/methodology.md) for the full evaluation design and [topological research](docs/topology.md) for the scope of that investigation.

## Project structure

```text
data/              Input data and provenance
credit_risk/       Data checks, modelling and reporting
research/          Optional topological feature extraction
docs/              Methodology and research notes
tests/             Automated verification
train.py           Command-line entry point
```

The project is intended for research and education. It does not provide automated lending decisions or establish the suitability of any borrower for credit. The MIT licence covers the project code and documentation; dataset permissions must be checked separately.
