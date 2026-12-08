# Methodology

## Research question

Can aggregated financial profile characteristics distinguish default events, and how sensitive is that distinction to the way profiles are represented and validation is constructed?

## Data preparation and exploration

The model consumes the derived categorical profile tables described in the data documentation. It validates all required columns, uniqueness and non-overlap of identifiers, binary labels, and known feature levels. The two constant fields and identifiers are excluded. The report includes profile frequency, observed default rate, mixed-outcome profiles, and feature distributions.

## Model

The main model is a regularised logistic regression with balanced class weights. The ordinal representation retains the category mapping used in the earlier project. The ordering is an encoding choice, not a demonstrated monotonic risk relationship. For example, Unknown is a reporting state rather than the lowest income, and housing tenure is nominal. A separate one-hot encoding option permits a sensitivity analysis without assuming equal spacing or category order.

A weighted classifier's raw scores are not probabilities of default. A separate sigmoid adjustment is fitted to the logits of the inner-fold scores using unweighted logistic regression. Each outer fold applies only the adjustment fitted from its outer training set. This estimates probabilities within the studied data and does not establish external calibration. Coefficients describe associations on the encoded scale, not causal effects.

## Validation and threshold choice

Each evaluation uses five outer folds and four inner folds, with fixed random seeds. In each outer fold, a new pipeline is fitted on the outer training rows. The threshold is selected from predictions produced by inner cross-validation on those training rows only. The outer fold is then scored without using its labels to choose that threshold. The candidate grid is 0.05 to 0.945 in increments of 0.005, with the higher threshold retained for exact F1 ties.

Two validation schemes answer different questions:

- Stratified row validation estimates discrimination on records drawn from the same profile population.
- Stratified group validation keeps every identical 14-feature profile together, in both the inner and outer splits. This is a stress test for unseen profiles, not an external validation study.

Report F1, precision, recall, specificity, balanced accuracy, ROC AUC, average precision and confusion counts. Score-based metrics use the continuous scores, while classification metrics use each outer fold's independently chosen threshold. Pooled results describe the cross-validation procedure; no independent holdout performance is claimed. Report fold variation as descriptive, not a confidence interval.

Probability diagnostics include Brier score and log loss for raw scores, calibrated estimates and the outer training prevalence reference. Reliability uses ten fixed probability intervals and reports counts. The threshold explorer is descriptive only and must not be used to select a new threshold while claiming the same validation performance.

The final threshold and probability calibrator are fitted from cross-validation predictions over all labelled data, and the final classifier is fitted on all those rows. Scores on the 750 unlabelled rows cannot be evaluated without independently supplied outcomes.

## Limitations

The original profile construction used source covariates before the labelled/unlabelled split. This cannot be undone from the available derived tables. Group-level features hide variation within profiles. There is no verified time ordering, population coverage, outcome horizon, external validation, external calibration, or reliable protected-characteristic analysis. These gaps prevent operational lending use. F1 is a classification diagnostic, not a measure of financial loss, profitability or fairness. An eventual lending model would need a defined outcome horizon, representative data, calibration, cost-sensitive evaluation, fairness checks and human governance.

The project has no evidence of distributed processing or a large-scale deployment. The dataset size does not warrant a big-data infrastructure claim.

## Feature sensitivity

The ordinal-model interpretation workflow reconstructs each full model using the saved outer fold membership and checks its held-out scores against the original predictions. It then refits the same classifier with one characteristic omitted at a time. The reported difference is full-model ROC AUC minus reduced-model ROC AUC on the same held-out fold. Positive values indicate that the full model ranked outcomes better. Mean differences weight folds equally; fold ranges are descriptive, not confidence intervals. Correlation between characteristics can mask or redistribute their contributions. Category diagnostics pool held-out probability estimates and compare them with the observed rate, showing sample counts and classification rates. Neither procedure establishes causal effects or fairness. The analysis is restricted to the ordinal model and does not use the unlabelled records to measure performance.

## Reporting-related feature sensitivity

Four reporting characteristics (income reporting, delinquency reporting, loan reporting and score anomalies) are separated from the ten remaining financial and borrower characteristics. Both reduced ordinal models are refitted on the saved full-model outer folds, preserving full-profile group definitions even when features are removed. Sigmoid adjustments are fitted on new inner-fold predictions for each reduced model. Pooled ROC AUC, average precision and Brier scores are compared with the original full model and training-prevalence probability reference. A fixed-seed paired resampling procedure samples 88 complete full-feature profiles with replacement, holding all outer predictions fixed, and computes percentile ranges for full-minus-reduced AUC and reduced-minus-full Brier score over 1,000 draws. The ranges describe sensitivity to sample composition conditional on the existing fitted models, not training uncertainty or external confidence intervals. Reporting variables may reflect measurement, processing or outcome timing; their pre-decision availability has not been established. The remaining variables are also aggregated, so this experiment cannot establish real-world lending suitability.
