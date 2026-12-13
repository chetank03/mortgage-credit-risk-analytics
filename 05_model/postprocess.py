"""Recalibration under a regime change, and observed vs predicted default rate by state.

    python postprocess.py <features.parquet> <results_dir> [<results_dir> ...]

Reads preds_<exp>.parquet written by train_local.py (loan_id, obs_period, y, p, model, test).

Recalibration, as a lender would do it, in strict time order: fit on the most recent year
whose 12-month outcomes are fully known, apply to later observations only.
  pre2007: fit on 2007-vintage rows observed in 2007 (outcomes known by Dec 2008),
           apply to 2008-vintage rows observed from Jan 2009.
  pre2020: fit on pandemic rows observed in 2020 (outcomes known by Dec 2021),
           apply to rate-rise rows (observed 2022-23).
Methods: Platt (logistic on the logit of the score) and isotonic. Both are monotone, so they
leave ranking (AUC) essentially unchanged and only fix the probability level.

Writes into each results dir: recalibration.csv, recalibration.png, state_preds.csv.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

# case -> (experiment, fit slice, fit obs years, apply slice, apply obs years). At any date a lender
# knows the 12-month outcomes of observations at least a year old, so each fit year ends >= 1 year
# before the first applied observation.
PLAN = {"pre2007, fit 2007 -> 2009": ("pre2007", "2007 vintage (backtest)", (2007, 2007), "2008 vintage", (2009, 2100)),
        "pre2020, fit 2020 -> 2022-23": ("pre2020", "pandemic obs 2020-21", (2020, 2020), "rate rise obs 2022-23", (2022, 2100)),
        "pre2020, fit 2021 -> 2023": ("pre2020", "pandemic obs 2020-21", (2021, 2021), "rate rise obs 2022-23", (2023, 2100))}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ece(y, p, bins=10):
    """Expected calibration error over equal-count bins."""
    order = np.argsort(p)
    err = 0.0
    for idx in np.array_split(order, bins):
        err += len(idx) * abs(y[idx].mean() - p[idx].mean())
    return err / len(y)


def scores(y, p):
    return {"n": len(y), "actual": y.mean(), "mean_pred": p.mean(), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p), "ece": ece(y, p)}


def recalibrate(preds, case):
    exp, fit_t, (f0, f1), app_t, (a0, a1) = PLAN[case]
    yr = preds.obs_period // 100
    rows, curves = [], {}
    for model, g in preds.groupby("model"):
        fit = g[(g.test == fit_t) & yr.loc[g.index].between(f0, f1)]
        app = g[(g.test == app_t) & yr.loc[g.index].between(a0, a1)]
        if fit.y.sum() == 0 or app.y.sum() == 0:
            continue
        yf, pf, ya, pa = fit.y.values, fit.p.values, app.y.values, app.p.values
        platt = LogisticRegression(C=1e6).fit(logit(pf)[:, None], yf)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6).fit(pf, yf)
        for method, p in [("raw", pa), ("platt", platt.predict_proba(logit(pa)[:, None])[:, 1]),
                          ("isotonic", iso.predict(pa))]:
            rows.append({"case": case, "experiment": exp, "model": model, "method": method,
                         "fit_actual": yf.mean(), "fit_pred": pf.mean(), **scores(ya, p)})
            curves[(model, method)] = (ya, p)
    return rows, curves


def plot(curves, exp, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = sorted({m for m, _ in curves})
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.4), squeeze=False)
    for ax, m in zip(axes[0], models):
        hi = 0
        for method, style in [("raw", "o-"), ("platt", "s-"), ("isotonic", "^-")]:
            if (m, method) not in curves:
                continue
            y, p = curves[(m, method)]
            order = np.argsort(p)
            bins = np.array_split(order, 10)
            px, py = [p[b].mean() for b in bins], [y[b].mean() for b in bins]
            hi = max(hi, max(px), max(py))
            ax.plot(px, py, style, label=f"{method} (pred {p.mean():.2%})")
        ax.plot([0, hi * 1.05], [0, hi * 1.05], "k--", lw=0.8)
        ax.set_title(f"{m}: actual {curves[(m, 'raw')][0].mean():.2%}", fontsize=10)
        ax.set_xlabel("Predicted default rate"), ax.set_ylabel("Observed default rate")
        ax.legend(fontsize=8)
    fig.suptitle(f"Recalibration {exp}")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def by_state(preds, states, exp, recal):
    """Observed vs mean predicted default rate per state, per model and test slice."""
    d = preds.merge(states, on=["loan_id", "obs_period"], how="left")
    d = d[d.state.notna() & (d.state != "NA")]
    g = d.groupby(["model", "test", "state"]).agg(n=("y", "size"), observed=("y", "mean"),
                                                   predicted=("p", "mean")).reset_index()
    return g.assign(experiment=exp)


def main(feat, *dirs):
    states = pd.read_parquet(feat, columns=["loan_id", "obs_period", "state"])
    states["state"] = states.state.astype("string")
    for res in dirs:
        rows, sp = [], []
        preds = {e: pd.read_parquet(f"{res}/preds_{e}.parquet").reset_index(drop=True) for e in ("pre2007", "pre2020")}
        for i, case in enumerate(PLAN, 1):
            r, curves = recalibrate(preds[PLAN[case][0]], case)
            rows += r
            if curves:
                plot(curves, case, f"{res}/recalibration_{i}.png")
        sp = [by_state(p, states, e, None) for e, p in preds.items()]
        out = pd.DataFrame(rows)
        out.to_csv(f"{res}/recalibration.csv", index=False)
        pd.concat(sp).to_csv(f"{res}/state_preds.csv", index=False)
        print(res)
        print(out[["case", "model", "method", "n", "actual", "mean_pred", "roc_auc", "pr_auc", "brier", "ece"]]
              .round(4).to_string(index=False))


def _self_check():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.001, 0.05, 20000)
    y = (rng.uniform(size=p.size) < np.clip(p * 2.5, 0, 1)).astype(int)   # truth = 2.5x the score
    platt = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
    q = platt.predict_proba(logit(p)[:, None])[:, 1]
    assert abs(q.mean() - y.mean()) < 0.002, (q.mean(), y.mean())          # level fixed
    assert abs(roc_auc_score(y, q) - roc_auc_score(y, p)) < 1e-9            # ranking unchanged
    assert ece(y, q) < ece(y, p) / 3
    print("postprocess self-check ok")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        _self_check()
    else:
        main(*sys.argv[1:])
