"""Macro data: build a state x month table, and join it onto the loan-year panel.

    python macro.py <hpi_at_state.csv> <la.data.3.AllStatesS> <historicalweeklydata.xlsx> <out.csv>

Sources (public):
  FHFA all-transactions house price index, state, quarterly   (fhfa.gov)
  BLS LAUS unemployment rate, state, monthly, seas. adjusted   (bls.gov, series LASST{fips}...03)
  Freddie Mac PMMS 30-year fixed rate, weekly -> monthly mean  (freddiemac.com)

Features use only what was published by the observation month (no leakage):
  HPI lagged 3 months (quarterly release ~2 months after quarter end),
  unemployment lagged 1 month, PMMS for the observation month itself.
"""
import sys

import numpy as np
import pandas as pd

FIPS = {"01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE",
        "11": "DC", "12": "FL", "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN", "19": "IA",
        "20": "KS", "21": "KY", "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN",
        "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH", "34": "NJ", "35": "NM",
        "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
        "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA",
        "54": "WV", "55": "WI", "56": "WY", "72": "PR"}
MACRO = ["hpi_chg", "mtm_ltv", "ur", "ur_chg12", "pmms", "rate_incentive", "pmms_chg_orig"]
STATE_DQ = ["st_dq30", "st_dq90", "st_dq30_chg6"]
START, END = 2000, 2026


def build(hpi_csv, bls_file, pmms_xlsx):
    """One row per (state, month index m = year*12 + month-1): hpi, ur, and national pmms."""
    h = pd.read_csv(hpi_csv, header=None, names=["state", "year", "q", "hpi"])
    h = h[h.year.between(START, END)]
    # Quarter value for each of its three months.
    h = h.loc[h.index.repeat(3)].assign(month=lambda d: (d.q - 1) * 3 + d.groupby(level=0).cumcount())
    h["m"] = h.year * 12 + h.month

    u = pd.read_csv(bls_file, sep="\t", dtype=str)
    u.columns = u.columns.str.strip()
    u = u.apply(lambda c: c.str.strip())
    u = u[u.series_id.str.startswith("LASST") & u.series_id.str.endswith("03")
          & u.period.str.match(r"M(0[1-9]|1[0-2])$")]
    u["state"] = u.series_id.str[5:7].map(FIPS)
    u["m"] = u.year.astype(int) * 12 + u.period.str[1:].astype(int) - 1
    u["ur"] = pd.to_numeric(u.value, errors="coerce")
    u = u.dropna(subset=["state"])
    u = u[u.m.between(START * 12, END * 12 + 11)]

    p = pd.read_excel(pmms_xlsx, header=None, usecols=[0, 1]).iloc[7:]
    p.columns = ["week", "pmms"]
    p = p[pd.to_datetime(p.week, errors="coerce").notna()]
    p["week"] = pd.to_datetime(p.week)
    p["m"] = p.week.dt.year * 12 + p.week.dt.month - 1
    p["pmms"] = pd.to_numeric(p.pmms)
    p = p.groupby("m", as_index=False).pmms.mean().round(3)

    out = (u[["state", "m", "ur"]].merge(h[["state", "m", "hpi"]], on=["state", "m"], how="outer")
           .merge(p, on="m", how="left"))
    out["period"] = (out.m // 12) * 100 + out.m % 12 + 1
    return out.sort_values(["state", "m"])[["state", "period", "hpi", "ur", "pmms"]].reset_index(drop=True)


def add_macro(df, macro):
    """Add MACRO columns to a panel with state, obs_period (YYYYMM), loan_age, ltv, upb_ratio, current_rate."""
    mc = macro.assign(m=macro.period // 100 * 12 + macro.period % 100 - 1).set_index(["state", "m"])
    pm = mc.pmms.groupby(level="m").first()
    st = df.state.astype(str).values
    obs = (df.obs_period // 100 * 12 + df.obs_period % 100 - 1).values
    org = obs - df.loan_age.values

    def look(col, months):
        idx = pd.MultiIndex.from_arrays([st, months])
        return mc[col].reindex(idx).values

    out = df.copy()
    out["hpi_chg"] = look("hpi", obs - 3) / look("hpi", org - 3) - 1
    out["mtm_ltv"] = df.ltv.values * df.upb_ratio.values / (1 + out.hpi_chg.values)
    out["ur"] = look("ur", obs - 1)
    out["ur_chg12"] = out.ur.values - look("ur", obs - 13)
    out["pmms"] = pm.reindex(obs).values
    out["rate_incentive"] = df.current_rate.values - out.pmms.values
    out["pmms_chg_orig"] = out.pmms.values - pm.reindex(org).values
    out[MACRO] = out[MACRO].astype("float32")
    return out


def add_state_dq(df, dq, min_n=200):
    """Add STATE_DQ: the state's share of live loans 30+ / 90+ days late last month
    (state_dq.csv from 03_spark_etl/state_dq.py; lagged 1 month), and the 6-month change.
    State-months with fewer than min_n live loans are NaN."""
    d = dq[dq.n >= min_n].assign(m=dq.period // 100 * 12 + dq.period % 100 - 1).set_index(["state", "m"])
    st = df.state.astype(str).values
    obs = (df.obs_period // 100 * 12 + df.obs_period % 100 - 1).values

    def share(col, months):
        idx = pd.MultiIndex.from_arrays([st, months])
        return (d[col] / d.n).reindex(idx).values

    out = df.copy()
    out["st_dq30"] = share("dq30", obs - 1)
    out["st_dq90"] = share("dq90", obs - 1)
    out["st_dq30_chg6"] = out.st_dq30.values - share("dq30", obs - 7)
    out[STATE_DQ] = out[STATE_DQ].astype("float32")
    return out


def _self_check():
    macro = pd.DataFrame({"state": ["CA"] * 30, "period": [200501 + i if i < 12 else 200601 + i - 12 for i in range(24)]
                          + [200701 + i for i in range(6)],
                          "hpi": np.arange(100, 130, dtype=float), "ur": np.arange(30) / 10 + 4,
                          "pmms": np.arange(30) / 100 + 6})
    df = pd.DataFrame({"state": ["CA", "NV"], "obs_period": [200606, 200606], "loan_age": [12, 12],
                       "ltv": [80.0, 80.0], "upb_ratio": [0.9, 0.9], "current_rate": [6.5, 6.5]})
    r = add_macro(df, macro).iloc[0]
    # obs = Jun 2006 (index 17); HPI at Mar 2006 (14) = 114; origination Jun 2005 (5), HPI at Mar 2005 = 102.
    assert abs(r.hpi_chg - (114 / 102 - 1)) < 1e-6, r.hpi_chg
    assert abs(r.mtm_ltv - 80 * 0.9 / (114 / 102)) < 1e-4
    assert abs(r.ur - (4 + 1.6)) < 1e-6 and abs(r.ur_chg12 - 1.2) < 1e-5   # May 2006 vs May 2005
    assert abs(r.pmms - 6.17) < 1e-6 and abs(r.rate_incentive - (6.5 - 6.17)) < 1e-5
    assert abs(r.pmms_chg_orig - 0.12) < 1e-5
    assert np.isnan(add_macro(df, macro).iloc[1].ur)                      # unknown state -> NaN
    dq = pd.DataFrame({"state": ["CA"] * 12 + ["NV"], "period": [200601 + i for i in range(12)] + [200605],
                       "n": [1000] * 12 + [50], "dq30": [10 * (i + 1) for i in range(12)] + [5], "dq90": [5] * 13})
    r = add_state_dq(df, dq)
    # obs Jun 2006 -> uses May 2006 (dq30 50/1000) and Nov 2005 (missing -> change NaN)
    assert abs(r.st_dq30[0] - 0.05) < 1e-6 and abs(r.st_dq90[0] - 0.005) < 1e-6 and np.isnan(r.st_dq30_chg6[0])
    assert np.isnan(r.st_dq30[1])                                          # NV has n < 200
    r2 = add_state_dq(df.assign(obs_period=[200612, 200612]), dq).iloc[0]  # Nov 2006 110/1000 vs May 50/1000
    assert abs(r2.st_dq30 - 0.11) < 1e-6 and abs(r2.st_dq30_chg6 - 0.06) < 1e-6
    print("macro self-check ok")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        _self_check()
    else:
        t = build(*sys.argv[1:4])
        t.to_csv(sys.argv[4], index=False)
        print(t.groupby("state").size().describe().to_string(), "\n", t.describe().to_string())
