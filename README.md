# Credit Default Prediction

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
5. Fits the final model on the labelled data and generates scores for the unlabelled records, alongside an HTML analytical report.
6. Optionally investigates persistent homology in local neighbourhoods of the feature space using the same evaluation procedure.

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

To examine the encoding assumptions or topological features separately:

```bash
python train.py --model categorical --output outputs/categorical
python -m pip install -r requirements-research.txt
python train.py --model topology --output outputs/topology
```

## Output files

| File | Contents |
| --- | --- |
| report.html | Data quality, profile structure, model diagnostics and limitations |
| metrics.json | Pooled and fold-level validation metrics, thresholds and training configuration |
| profile_summary.csv | Observed default counts and rates for each labelled profile |
| feature_summary.csv | Counts, missing values and cardinality by feature |
| feature_effects.csv | Logistic coefficients on the fitted feature scale |
| validation_predictions.csv | Out-of-fold scores and decisions for both validation schemes |
| predictions.csv | Identifier, model score and predicted default indicator |
| model.joblib | Fitted pipeline, feature schema and chosen threshold |

The model score comes from a class-weighted classifier. It is not a calibrated probability of default. The classification threshold is a research setting, not a lending policy.

## Interpretation

Earlier exploration of this dataset found limited separation between the two outcome classes. The original ordinal model reported an F1 of about 0.464 after choosing its threshold on the same pooled cross-validation predictions. That figure is historical and should not be confused with the new nested evaluation. Fresh results are generated when the project is run.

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
