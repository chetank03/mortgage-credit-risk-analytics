"""Train and compare XGBoost vs a GRU on the features export, on your PC.

Usage:
    python train_local.py <features_sample.parquet> [--model xgb|gru|both]

Input: the Parquet export from export_sample.py (loan-year panel).
Runs the two out-of-time experiments in splits.py (proposal Figure 1):
    pre2007: train on outcomes known by Dec 2006, test 2007 vintage onward
    pre2020: train on outcomes known by Dec 2019, test pandemic and 2022-23
10% of training loans are held out for early stopping (by loan, not row).
Metrics per test slice: ROC-AUC, PR-AUC, Brier, top-decile capture, and
lift by decile. Never accuracy.
Writes <out>/metrics.csv, lift.csv, importance_*.csv, preds_*.parquet, figures.

Needs: pandas pyarrow scikit-learn xgboost torch matplotlib
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from splits import EXPERIMENTS

HIST = 12
NUM = ["fico", "ltv", "cltv", "dti", "orig_upb", "orig_rate", "orig_term", "mi_pct",
       "num_units", "num_borrowers", "loan_age", "current_upb", "current_rate", "eltv",
       "ever30", "ever60", "ever_mod", "defer_12m", "n_dq_12m", "mo_since_dq", "upb_ratio"]
CAT = ["first_time_buyer", "occupancy", "channel", "purpose", "property_type", "state",
       "borrower_assistance"]
SEED = 6513


def load(path):
    df = pd.read_parquet(path)
    df["vintage"] = df["vintage"].astype(int)
    df["obs_m"] = df.obs_period // 100 * 12 + df.obs_period % 100
    # Never delinquent -> no months-since value; large sentinel, not "recent".
    df["mo_since_dq"] = df.mo_since_dq.fillna(999)
    for c in CAT:
        # Blank -> explicit "NA" level (e.g. borrower_assistance is empty before 2014).
        df[c] = df[c].astype("string").fillna("NA").astype("category")
    # Sequence (rows, 12, 3), oldest month first: delinquency (RA=99 capped at 12),
    # balance change clipped to [-1, 1], and a mask for months before the loan began.
    dq = np.stack([df[f"h{k}_dq"] for k in range(HIST - 1, -1, -1)], 1).astype("float32")
    chg = np.stack([df[f"h{k}_upbchg"] for k in range(HIST - 1, -1, -1)], 1).astype("float32")
    mask = ~np.isnan(dq)
    seq = np.nan_to_num(np.stack([np.minimum(dq, 12) / 12, np.clip(chg, -1, 1),
                                  mask.astype("float32")], 2))
    return df, seq


def split(df, exp):
    """Boolean masks: train, early-stop holdout, and one per test slice."""
    tr = (df.obs_m + 12 <= exp["train_end"]).to_numpy(copy=True)
    # The export keeps every pre-2007 training row but only a 10% loan sample of
    # the rest (s10); everything else uses the s10 rows so each set stays uniform.
    if "s10" in df and not exp["train_full"]:
        tr &= df.s10.values.astype(bool)
    hold = pd.util.hash_pandas_object(df.loan_id, index=False).values % 10 == 0
    tests = {}
    for name, cond in exp["tests"].items():
        m = np.ones(len(df), bool)
        for col, vals in cond.items():
            m &= df[col].isin(vals).values
        m &= df.obs_m.values + 12 > exp["train_end"]   # strictly after the cutoff
        if "s10" in df:
            m &= df.s10.values.astype(bool)
        tests[name] = m
    return tr & ~hold, tr & hold, tests


def metrics(y, p):
    # Exactly the top 10% by score (rank, not a threshold, so ties can't inflate it).
    top = np.zeros(len(p), bool)
    top[np.argsort(-p, kind="stable")[:int(np.ceil(0.1 * len(p)))]] = True
    return {"n": len(y), "defaults": int(y.sum()), "default_rate": y.mean(),
            "mean_pred": p.mean(), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "top_decile_capture": y[top].sum() / max(y.sum(), 1)}


def lift(y, p):
    d = pd.DataFrame({"y": y, "p": p})
    d["decile"] = 10 - pd.qcut(d.p.rank(method="first"), 10, labels=False)
    g = d.groupby("decile").agg(n=("y", "size"), defaults=("y", "sum"),
                                rate=("y", "mean"), mean_pred=("p", "mean"))
    g["lift"] = g.rate / d.y.mean()
    g["cum_capture"] = g.defaults.cumsum() / d.y.sum()
    return g.reset_index()


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def run_xgb(df, tr, hold, save=None):
    import xgboost as xgb
    X, y = df[NUM + CAT], df.default12.values
    model = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=7,
                              subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                              device="cuda" if _cuda() else "cpu", enable_categorical=True,
                              eval_metric="aucpr", early_stopping_rounds=50, random_state=SEED)
    model.fit(X[tr], y[tr], eval_set=[(X[hold], y[hold])], verbose=200)
    if save:
        model.save_model(save)
    imp = pd.Series(model.feature_importances_, index=NUM + CAT).sort_values(ascending=False)
    return (lambda m: model.predict_proba(X[m])[:, 1]), imp


def run_gru(df, seq, tr, hold, epochs=8, save=None):
    import torch
    from torch import nn
    from gru_net import GRUNet
    dev = "cuda" if _cuda() else "cpu"
    torch.manual_seed(SEED)
    stat = df[NUM].astype("float32")
    mu, sd = stat[tr].mean(), stat[tr].std().replace(0, 1)
    # Clip z-scores: test vintages can sit far outside the training range (e.g. 3%
    # rates in 2020 vs 6% in 2005); unclipped they saturate the network.
    stat = ((stat - mu) / sd).fillna(0).clip(-5, 5).values.astype("float32")
    cats = np.stack([df[c].cat.codes.values + 1 for c in CAT], 1).astype("int64")
    y = df.default12.values.astype("float32")
    sizes = [len(df[c].cat.categories) + 1 for c in CAT]

    def batches(m, bs):
        idx = np.flatnonzero(m)
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            yield [torch.from_numpy(a[j]).to(dev) for a in (seq, stat, cats, y)]

    def predict(net, m):
        net.eval()
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(net(s, x, c)).cpu().numpy()
                                   for s, x, c, _ in batches(m, 16384)])

    net = GRUNet(seq.shape[2], stat.shape[1], sizes).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(SEED)
    best, best_state = -1, None
    for ep in range(epochs):
        net.train()
        idx = rng.permutation(np.flatnonzero(tr))
        for i in range(0, len(idx), 4096):
            j = idx[i:i + 4096]
            s, x, c, yy = [torch.from_numpy(a[j]).to(dev) for a in (seq, stat, cats, y)]
            opt.zero_grad()
            loss_fn(net(s, x, c), yy).backward()
            opt.step()
        score = average_precision_score(y[hold], predict(net, hold))
        print(f"  epoch {ep}: holdout PR-AUC {score:.4f}")
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    if save:
        # Everything the dashboard needs to score one loan the same way.
        torch.save({"state": {k: v.cpu() for k, v in best_state.items()},
                    "seq_dim": seq.shape[2], "sizes": sizes, "num": NUM, "cat": CAT,
                    "mu": mu.to_dict(), "sd": sd.to_dict(),
                    "levels": {c: list(df[c].cat.categories) for c in CAT}}, save)
    return lambda m: predict(net, m)


def figures(results, out, exp_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import roc_curve
    slices = list(next(iter(results.values())).keys())
    for kind in ("roc", "calibration"):
        n = len(slices)
        fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4), squeeze=False)
        for ax, sl in zip(axes[0], slices):
            for model, res in results.items():
                y, p = res[sl]
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(y, p)
                    ax.plot(fpr, tpr, label=f"{model} ({roc_auc_score(y, p):.3f})")
                    ax.set_xlabel("False positive rate"), ax.set_ylabel("True positive rate")
                else:
                    t, q = calibration_curve(y, p, n_bins=10, strategy="quantile")
                    ax.plot(q, t, "o-", label=model)
                    ax.set_xlabel("Predicted default rate"), ax.set_ylabel("Observed default rate")
            ax.plot([0, 1], [0, 1] if kind == "roc" else [0, 1], "k--", lw=0.8)
            if kind == "calibration":
                hi = max(max(r[sl][0].mean(), r[sl][1].mean()) for r in results.values()) * 4
                ax.set_xlim(0, hi), ax.set_ylim(0, hi)
            ax.set_title(sl, fontsize=10)
            ax.legend(fontsize=8)
        fig.suptitle(f"{exp_name}: {'ROC' if kind == 'roc' else 'Calibration'}")
        fig.tight_layout()
        fig.savefig(f"{out}/{exp_name}_{kind}.png", dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--model", default="both", choices=["xgb", "gru", "both"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--macro", help="macro_state_month.csv from 04_macro/macro.py; adds macro features")
    ap.add_argument("--dq", help="state_dq.csv from 03_spark_etl/state_dq.py; adds state delinquency features")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df, seq = load(a.features)
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "04_macro"))
    if a.macro:
        from macro import MACRO, add_macro
        df = add_macro(df, pd.read_csv(a.macro))
        NUM.extend(MACRO)
        print("macro coverage:", df[MACRO].notna().mean().round(3).to_dict())
    if a.dq:
        from macro import STATE_DQ, add_state_dq
        df = add_state_dq(df, pd.read_csv(a.dq))
        NUM.extend(STATE_DQ)
        print("state dq coverage:", df[STATE_DQ].notna().mean().round(3).to_dict())
    y = df.default12.values
    rows, lifts = [], []
    for exp_name, exp in EXPERIMENTS.items():
        tr, hold, tests = split(df, exp)
        print(f"\n== {exp_name}: train {tr.sum():,} rows ({y[tr].mean():.4f} default), "
              f"holdout {hold.sum():,}; tests " +
              ", ".join(f"{k} {v.sum():,}" for k, v in tests.items()))
        results, preds = {}, {}
        fitters = []
        if a.model in ("xgb", "both"):
            fitters.append(("XGBoost", lambda: run_xgb(df, tr, hold, f"{a.out}/xgb_{exp_name}.json")))
        if a.model in ("gru", "both"):
            fitters.append(("GRU", lambda: (run_gru(df, seq, tr, hold, save=f"{a.out}/gru_{exp_name}.pt"), None)))
        for model, fit in fitters:
            t0 = time.time()
            predict, imp = fit()
            secs = time.time() - t0
            if imp is not None:
                imp.to_csv(f"{a.out}/importance_{exp_name}_{model}.csv")
            results[model] = {}
            for sl, m in tests.items():
                p = predict(m)
                results[model][sl] = (y[m], p)
                preds[(model, sl)] = (df.loan_id.values[m], df.obs_period.values[m], y[m], p)
                rows.append({"experiment": exp_name, "model": model, "test": sl,
                             "train_rows": int(tr.sum()), "train_seconds": round(secs, 1),
                             **metrics(y[m], p)})
                lifts.append(lift(y[m], p).assign(experiment=exp_name, model=model, test=sl))
                print(f"  {model:8s} {sl:26s} AUC {rows[-1]['roc_auc']:.3f} "
                      f"PR-AUC {rows[-1]['pr_auc']:.3f} top10% {rows[-1]['top_decile_capture']:.2f}")
        figures(results, a.out, exp_name)
        pd.concat([pd.DataFrame({"loan_id": v[0], "obs_period": v[1], "y": v[2], "p": v[3],
                                 "model": k[0], "test": k[1]}) for k, v in preds.items()]
                  ).to_parquet(f"{a.out}/preds_{exp_name}.parquet")
    pd.DataFrame(rows).to_csv(f"{a.out}/metrics.csv", index=False)
    pd.concat(lifts).to_csv(f"{a.out}/lift.csv", index=False)
    print("\n" + pd.DataFrame(rows)[["experiment", "model", "test", "n", "default_rate",
                                     "mean_pred", "roc_auc", "pr_auc", "top_decile_capture"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
