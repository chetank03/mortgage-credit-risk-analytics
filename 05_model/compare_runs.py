"""Compare results dirs: AUC / PR-AUC / mean predicted per slice, and state-level
observed vs predicted correlation (states with n >= 500).

    python compare_runs.py results results_macro results_dq
"""
import sys

import pandas as pd

keys = ["experiment", "model", "test"]
dirs = sys.argv[1:]
m = None
for d in dirs:
    x = pd.read_csv(f"{d}/metrics.csv")[keys + ["default_rate", "mean_pred", "roc_auc", "pr_auc"]]
    x = x.rename(columns={c: f"{c}:{d}" for c in ["mean_pred", "roc_auc", "pr_auc"]})
    m = x if m is None else m.merge(x.drop(columns="default_rate"), on=keys)
pd.set_option("display.width", 250)
for metric in ["roc_auc", "pr_auc", "mean_pred"]:
    print(f"\n{metric}")
    print(m[keys + ["default_rate"] + [f"{metric}:{d}" for d in dirs]].round(4).to_string(index=False))

print("\nstate corr (observed vs predicted, n >= 500)")
rows = []
for d in dirs:
    s = pd.read_csv(f"{d}/state_preds.csv")
    s = s[s.n >= 500]
    for (model, test), g in s.groupby(["model", "test"]):
        top = ",".join(g.nlargest(4, "predicted").state)
        rows.append({"dir": d, "model": model, "test": test, "corr": round(g.observed.corr(g.predicted), 3), "top_pred": top})
print(pd.DataFrame(rows).pivot_table(index=["test", "model"], columns="dir", values="corr", aggfunc="first").to_string())
print(pd.DataFrame(rows).query("test.str.contains('2007')").to_string(index=False))
