# Baseline + ceiling probe. Throwaway script, run BEFORE writing train.py.
# Tabular-regression example; adapt the metric + estimator to the task.
import pandas as pd, numpy as np
from sklearn.model_selection import KFold

# EDIT THESE TWO for the task before running.
tr = pd.read_csv("public/train.csv")
target = "TARGET_COLUMN"                 # name of the target column
feature_cols = ["FEATURE_1", "FEATURE_2"]   # the usable feature columns

y = tr[target].to_numpy()

# ---- BASELINE: dumbest valid prediction (constant) ----
# For R2, predicting the mean scores exactly 0 by definition.
# For MAE you'd use the median; for classification, the base rate.
baseline_pred = np.full(len(y), y.mean())
ss_res = ((y - baseline_pred)**2).sum(); ss_tot = ((y - y.mean())**2).sum()
print(f"Baseline (predict mean)     R2 = {1 - ss_res/ss_tot:.4f}")

# ---- CEILING PROXY: per-group conditional mean, scored out-of-fold ----
kf = KFold(5, shuffle=True, random_state=42)
oof = np.zeros(len(y)); gm = y.mean()
for tri, vai in kf.split(tr):
    a, b = tr.iloc[tri], tr.iloc[vai]
    grp_mean = a.groupby(feature_cols)[target].mean()          # learn on train folds only
    pred = b.set_index(feature_cols).index.map(grp_mean).to_numpy()
    oof[vai] = np.where(pd.isna(pred), gm, pred)               # unseen group -> global mean
ss_res = ((y - oof)**2).sum()
ceiling = 1 - ss_res/ss_tot
print(f"Ceiling proxy (group mean)  R2 = {ceiling:.4f}")

# ---- SPREAD: the decision number ----
print(f"Spread (headroom)              = {ceiling - 0.0:.4f}")
print("Wide spread  -> real modeling headroom, build a strong model.")
print("Tiny spread  -> task is capped, document the ceiling and consider flagging.")
