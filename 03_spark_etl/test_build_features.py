"""Check build_features.py on the 200-loan 2007Q1 sample.

Usage: python test_build_features.py <dir ending in 2007Q1>
Recomputes the label and history for every output row in plain pandas.
"""
import sys
import tempfile

import pandas as pd
from pyspark.sql import SparkSession

import build_features as bf
import convert_batch as cb

raw = sys.argv[1]
tmp = tempfile.mkdtemp()
cb.main(raw, f"{tmp}/parquet")
spark = SparkSession.builder.master("local[2]").getOrCreate()
bf.main(f"{tmp}/parquet", f"{tmp}/features", [])
spark = SparkSession.builder.master("local[2]").getOrCreate()
out = spark.read.parquet(f"{tmp}/features").toPandas()
perf = spark.read.parquet(f"{tmp}/parquet/perf").toPandas()

perf["m"] = perf.period // 100 * 12 + perf.period % 100
perf["dq"] = perf.delinq_status.map(lambda s: 99 if s == "RA" else int(s))
perf["evt"] = (perf.dq >= 3) | perf.zero_balance_code.isin(["02", "03", "09"])
max_m = perf.m.max()

# Panel: at most one row per loan per calendar year, no years 2010-2017.
assert not out.duplicated(["loan_id", "obs_year"]).any()
assert (out.obs_period // 100 == out.obs_year).all()
assert not out.obs_year.between(2010, 2017).any()
assert out.loan_id.nunique() > 150 and len(out) > out.loan_id.nunique()
assert out.vintage.eq(2007).all()
for r in out.itertuples():
    lp = perf[perf.loan_id == r.loan_id].set_index("m").sort_index()
    m = r.obs_period // 100 * 12 + r.obs_period % 100
    # Not already in default, outcome window observed.
    assert not lp.loc[:m, "evt"].any(), r.loan_id
    assert m + 12 <= max_m or lp.zero_balance_code.notna().any()
    # Label = default event in the 12 months after the observation.
    assert r.default12 == int(lp.loc[m + 1:m + 12, "evt"].any()), r.loan_id
    # History: h0 is the observation month, h{k} is k rows earlier.
    for k in (0, 1, 11):
        pos = lp.index.get_loc(m) - k
        exp = lp.dq.iloc[pos] if pos >= 0 else None
        got = getattr(r, f"h{k}_dq")
        assert (pd.isna(got) and exp is None) or got == exp, (r.loan_id, k, got, exp)
    assert r.current_upb == lp.loc[m, "current_upb"]
    # Flags are 0/1, never null (blank mod_flag means not modified).
    assert r.ever_mod == int((lp.loc[:m, "mod_flag"] == "Y").any()), r.loan_id
    assert r.defer_12m in (0, 1)
    # Balance change at h1 = upb[m-1] / upb[m-2] - 1.
    pos = lp.index.get_loc(m)
    if pos >= 2:
        exp = lp.current_upb.iloc[pos - 1] / lp.current_upb.iloc[pos - 2] - 1
        assert abs(r.h1_upbchg - exp) < 1e-5, (r.loan_id, r.h1_upbchg, exp)

print(f"OK: {len(out)} rows, {out.loan_id.nunique()} loans, "
      f"default rate {out.default12.mean():.3f}, {out.shape[1]} columns")
