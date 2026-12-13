"""Check the MapReduce jobs on the 200-loan 2007Q1 sample (Unix pipes stand in
for Hadoop: map | sort | reduce | sort | sum).
Usage: python test_mapreduce.py <dir with orig_2007Q1.txt and perf_2007Q1.txt>
1) raw layout and Parquet re-export layout give identical output;
2) rates match a pandas recomputation; transition totals match row counts.
"""
import os
import subprocess
import sys
import tempfile

import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
raw = sys.argv[1]
orig, perf = f"{raw}/orig_2007Q1.txt", f"{raw}/perf_2007Q1.txt"
tmp = tempfile.mkdtemp()


def run(job, files):
    cmd = (f"cat {' '.join(files)} | python3 {here}/{job}_mapper.py | sort | "
           f"python3 {here}/{job}_reducer.py | sort | python3 {here}/sum_reducer.py")
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True).stdout
    return dict(l.split("\t") for l in out.splitlines())


# Re-export layout, as the Spark dump writes it.
p = pd.read_csv(perf, sep="|", header=None, dtype=str, keep_default_na=False)
o = pd.read_csv(orig, sep="|", header=None, dtype=str, keep_default_na=False)
p[[0, 1, 3, 8]].to_csv(f"{tmp}/perf.txt", sep="|", header=False, index=False)
o[[19, 16]].to_csv(f"{tmp}/orig.txt", sep="|", header=False, index=False)

for job in ("transitions", "rates"):
    a = run(job, [orig, perf])
    b = run(job, [f"{tmp}/orig.txt", f"{tmp}/perf.txt"])
    assert a == b, job
rates, trans = run("rates", [orig, perf]), run("transitions", [perf])

# Pandas recomputation of rates by state.
p.columns = [f"c{i}" for i in p.columns]
p["dq"], p["zb"] = p.c3, p.c8
p["bad"] = (p.dq == "RA") | p.zb.isin(["02", "03", "09"]) | \
    (pd.to_numeric(p.dq, errors="coerce") >= 3)
p["pre"] = p.zb == "01"
loan = p.groupby("c0").agg(bad=("bad", "max"), pre=("pre", "max"))
loan["state"] = o.set_index(19)[16]
loan["pre"] = loan.pre & ~loan.bad
exp = loan.groupby("state").agg(n=("bad", "size"), b=("bad", "sum"), p=("pre", "sum"))
for st, r in exp.iterrows():
    assert rates[f"2007|{st}"] == f"{r.n},{int(r.b)},{int(r.p)}", st
assert sum(int(v.split(",")[0]) for v in rates.values()) == 200

ends = {k.split("|")[2]: int(v) for k, v in trans.items() if "|end|" in k}
moves = sum(int(v) for k, v in trans.items() if "|end|" not in k)
assert sum(ends.values()) == 200, ends
assert ends.get("DEFAULT", 0) <= exp.b.sum() and ends.get("PREPAID", 0) >= exp.p.sum()
assert moves <= len(p) - 200, moves
print(f"OK: {len(rates)} state rows, 200 loans, {moves} transitions; "
      f"default {exp.b.sum()} prepaid {exp.p.sum()}")
print({k: v for k, v in trans.items() if k.startswith("2007|C|") or "|end|" in k})
