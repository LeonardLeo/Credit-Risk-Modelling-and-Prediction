# Task Notes — <TASK_NAME>

Fill this in BEFORE writing any modeling code. Cursor reads it for context, and
filling it in is how you make sure you understand the task before optimizing it.
Delete the prompts as you answer; keep the answers tight.

---

## Identity
- Competition / task id:
- Difficulty tier + expected active time:
- Kaggle competition URL (for the real leaderboard):

## Target & metric
- Target definition (exactly what is predicted):
- Metric:
- Metric direction (higher-better or lower-better):
- Threshold direction implied (min vs max):

## Data
- Files available (public/):
- Train schema (key columns, types):
- Test schema:
- Submission schema (from sample_submission.csv):
- Row count expected in submission:
- Missing values (where, how much):
- Categorical features (and cardinality):
- Numeric features (scale, skew, outliers):

## Risks
- Leakage risks (preprocessing / target encoding / duplicate / group / temporal):
- Grouped entities or IDs that must stay within a fold:
- Time/order effects:
- Train vs test distribution shift:
- Auxiliary/optional files worth using:

## Real competitive bar
- Real Kaggle leaderboard top score:
- Typical strong-solution score:
- Note: shipped leaderboard.csv is stale; do not target it.

## Plan
- Validation scheme (folds, stratification, time order):
- Model(s) considered:
- Chosen approach + one-line why:
- Alternatives rejected + why (candidate README content):
- Hyperparameter tuning plan:
- Compute tier (CPU / GPU, and why):

## Results log
- v1 approach → local score → held-out/grade score:
- v2 ... :
- Final chosen + threshold set:

## Defensibility check
- Can I justify every choice above without saying "the LLM suggested it"? (Y/N)
