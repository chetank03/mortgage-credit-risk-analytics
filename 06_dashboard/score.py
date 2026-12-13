"""Score one loan with the saved XGBoost and GRU models (same preprocessing as training)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "05_model"))


def load_models(res_dir, exp="pre2020"):
    import torch
    import xgboost as xgb
    from gru_net import GRUNet
    xg = xgb.XGBClassifier()
    xg.load_model(f"{res_dir}/xgb_{exp}.json")
    g = torch.load(f"{res_dir}/gru_{exp}.pt", weights_only=False)
    net = GRUNet(g["seq_dim"], len(g["num"]), g["sizes"])
    net.load_state_dict(g["state"])
    net.eval()
    return xg, net, g


def derive(dq):
    """Delinquency features from 12 months of status, dq[0] = current month (0=current,1=30d,...)."""
    dq = np.asarray(dq)
    late = np.flatnonzero(dq >= 1)
    return {"ever30": float((dq >= 1).any()), "ever60": float((dq >= 2).any()),
            "n_dq_12m": float(len(late)), "mo_since_dq": float(late[0]) if len(late) else 999.0}


def frame(loan, g):
    """One-row DataFrame with categoricals on the training levels."""
    df = pd.DataFrame([{c: loan.get(c, np.nan) for c in g["num"] + g["cat"]}])
    for c in g["cat"]:
        v = loan.get(c)
        v = v if v in g["levels"][c] else "NA"
        df[c] = pd.Categorical([v], categories=g["levels"][c])
    df[g["num"]] = df[g["num"]].astype("float32")
    return df


def score(loan, dq, upbchg, models):
    """loan: dict of NUM/CAT values; dq, upbchg: 12 values each, index 0 = current month."""
    import torch
    xg, net, g = models
    df = frame(loan, g)
    p_xgb = float(xg.predict_proba(df)[:, 1][0])
    mu, sd = pd.Series(g["mu"]), pd.Series(g["sd"])
    stat = ((df[g["num"]].iloc[0] - mu) / sd).fillna(0).clip(-5, 5).values.astype("float32")
    codes = [g["levels"][c].index(df[c].iloc[0]) + 1 for c in g["cat"]]
    dq_o, chg_o = np.asarray(dq, "float32")[::-1], np.asarray(upbchg, "float32")[::-1]  # oldest first
    seq = np.stack([np.minimum(dq_o, 12) / 12, np.clip(chg_o, -1, 1), np.ones(12, "float32")], 1)
    with torch.no_grad():
        p_gru = float(torch.sigmoid(net(torch.from_numpy(seq[None]), torch.from_numpy(stat[None]),
                                        torch.tensor([codes]))))
    return p_xgb, p_gru


def contributions(loan, models):
    """XGBoost per-feature log-odds contributions (SHAP values) for one loan."""
    import xgboost as xgb
    xg, _, g = models
    df = frame(loan, g)
    c = xg.get_booster().predict(xgb.DMatrix(df, enable_categorical=True), pred_contribs=True)[0]
    return pd.Series(c[:-1], index=df.columns)
