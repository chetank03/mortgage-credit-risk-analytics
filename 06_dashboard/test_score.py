"""Check score.py reproduces train_local.py predictions for real rows.

python test_score.py <features.parquet> <results_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "05_model"))
from score import derive, load_models, score  # noqa: E402
from train_local import CAT, NUM, load  # noqa: E402

feat, res = sys.argv[1], sys.argv[2]
df, _ = load(feat)
preds = pd.read_parquet(f"{res}/preds_pre2020.parquet")
models = load_models(res, "pre2020")
full = df[[f"h{k}_dq" for k in range(12)]].notna().all(axis=1)
rows = df[full].merge(preds[preds.model == "XGBoost"][["loan_id", "obs_period", "p"]], on=["loan_id", "obs_period"])
rows = rows.merge(preds[preds.model == "GRU"][["loan_id", "obs_period", "p"]], on=["loan_id", "obs_period"],
                  suffixes=("_xgb", "_gru"))
assert len(rows) > 20, len(rows)
for _, r in rows.head(50).iterrows():
    loan = {c: r[c] for c in NUM}
    loan.update({c: str(r[c]) for c in CAT})
    dq = [r[f"h{k}_dq"] for k in range(12)]
    chg = [0 if pd.isna(r[f"h{k}_upbchg"]) else r[f"h{k}_upbchg"] for k in range(12)]
    px, pg = score(loan, dq, chg, models)
    assert abs(px - r.p_xgb) < 1e-4, (px, r.p_xgb)
    assert abs(pg - r.p_gru) < 1e-3, (pg, r.p_gru)
# derive() matches the Spark features when the loan's whole history is in the window.
young = df[full & (df.loan_age <= 12)].head(50)
for _, r in young.iterrows():
    d = derive([r[f"h{k}_dq"] for k in range(12)])
    assert d["n_dq_12m"] == r.n_dq_12m and d["ever30"] == r.ever30, (d, r[["n_dq_12m", "ever30"]])
print("ok", len(rows), "rows checked")
