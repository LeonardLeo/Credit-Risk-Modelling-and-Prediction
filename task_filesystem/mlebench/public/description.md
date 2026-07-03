# Task
Predict whether each anonymized loan applicant profile in `test.csv` will default on credit.

# Metric
Submissions are scored with binary F1 score for the positive default class, and higher is better. Submit one hard class label in `Credit Default` for each `Id`; valid prediction values are exactly `0` and `1`. Scores are on the range `[0, 1]`; submit hard labels, not probabilities.

# Submission Format
Submit a CSV file with exactly this header and one row for every `Id` in `sample_submission.csv`:

```csv
Id,Credit Default
103539,0
103111,0
103121,0
101837,0
100100,0
```

# Dataset
The public dataset contains three CSV files.

`train.csv` has 6,750 rows and these columns:

- `Id`: integer row identifier.
- `Home Ownership Profile`: most common home ownership category for the anonymized applicant profile.
- `Employment Profile`: most common employment-tenure bucket for the profile.
- `Purpose Profile`: most common loan-purpose group for the profile.
- `Term Profile`: most common loan term for the profile.
- `Income Level`: binned income level for the profile.
- `Credit Score Level`: binned credit score level for the profile.
- `Loan Size Level`: binned loan-size level for the profile.
- `Debt Burden Level`: binned debt-burden level for the profile.
- `Credit History Level`: binned credit-history length for the profile.
- `Credit Utilization Level`: binned credit-utilization level for the profile.
- `Open Accounts Level`: binned open-account count for the profile.
- `Credit Issue Level`: binned credit-problem level for the profile.
- `Income Reporting Profile`: income-reporting completeness category for the profile.
- `Delinquency Reporting Profile`: delinquency-reporting completeness category for the profile.
- `Loan Reporting Profile`: loan-amount reporting category for the profile.
- `Score Anomaly Profile`: credit-score reporting anomaly category for the profile.
- `Credit Default`: binary target label, where `1` means the borrower defaulted.

`test.csv` has 750 rows and the same columns as `train.csv` except `Credit Default`.

`sample_submission.csv` has 750 rows and these columns:

- `Id`: integer row identifier matching `test.csv`.
- `Credit Default`: placeholder binary prediction column.
