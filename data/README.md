# Dataset

The two CSV files in this directory are the existing anonymised profile tables, consolidated without changing their contents.

The repository's earlier source metadata identifies the [Loan Default Prediction dataset](https://www.kaggle.com/competitions/credit-default-prediction-ai-big-data) hosted by Sergei Shirkin (Geekbrains AI/BigData, 2019). The original records contained financial measurements such as annual income, credit history and loan amount. The derived tables contain binned, aggregated profiles instead. They are not a new independently collected dataset.

The earlier transformation grouped source records by the first two principal components of processed financial and categorical covariates, using groups of about 75 records. Group modes, medians and reporting rates were converted to broad categories. The derived records were then split into 6,750 labelled and 750 unlabelled rows with stratification, and identifiers were replaced. Importantly, profile construction used the full source covariate table before splitting. This is a limitation of the existing data preparation, even though the target was not used to build the profiles.

The underlying detailed records are not needed to run this project and are not included in its active structure. The derived data must not be used to reconstruct original identities or recover missing labels. The source's redistribution terms have not been independently established. The project's software licence does not grant rights to third-party data.

## Files

- `train.csv`: 6,750 labelled rows, with the binary outcome.
- `unlabelled.csv`: 750 rows with the same features and no outcome.

## Field definitions

| Field | Meaning |
| --- | --- |
| Id | Anonymised record identifier, excluded from all models |
| Home Ownership Profile | Most frequent housing tenure in the source profile |
| Employment Profile | Most frequent employment duration category |
| Purpose Profile | Most frequent loan purpose category |
| Term Profile | Most frequent loan term category |
| Income Level | Relative income category |
| Credit Score Level | Relative credit score category |
| Loan Size Level | Relative loan amount category |
| Debt Burden Level | Relative annual debt-to-income category |
| Credit History Level | Relative credit history duration |
| Credit Utilization Level | Relative credit balance to available credit |
| Open Accounts Level | Relative number of open accounts |
| Credit Issue Level | Aggregated credit-problem category |
| Income Reporting Profile | Income reporting completeness |
| Delinquency Reporting Profile | Delinquency reporting completeness |
| Loan Reporting Profile | Frequency of capped loan amounts |
| Score Anomaly Profile | Frequency of unusually scaled credit scores |
| Credit Default | Outcome: 1 for default, 0 otherwise |

The loan purpose and credit issue fields are constant in the existing labelled data. The model excludes these two fields by design. Unknown income, score and debt burden categories are retained as explicit information, rather than silently imputed.
