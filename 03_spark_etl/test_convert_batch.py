"""Check convert_batch.py on a small 2007Q1 slice (200 loans, 13,800 rows).

    python test_convert_batch.py <dir ending in 2007Q1 with orig/perf txt>

Raw Freddie Mac data must not go in the repo, so the slice path is an argument.
"""
import sys
import tempfile

from pyspark.sql import SparkSession
from convert_batch import main

raw = sys.argv[1]
out = tempfile.mkdtemp()
first = main(raw, out)
again = main(raw, out)  # rerun must overwrite, not append
assert first["orig_rows"] == again["orig_rows"] == 200, (first, again)
assert first["perf_rows"] == again["perf_rows"] == 13800, (first, again)

spark = SparkSession.builder.getOrCreate()
o = spark.read.parquet(f"{out}/orig")
p = spark.read.parquet(f"{out}/perf")
assert len(o.columns) == 31 + 2 and len(p.columns) == 14 + 2  # + vintage, quarter
r = o.filter("loan_id = 'F07Q10000001'").first()
assert (r.fico, r.state, r.orig_upb, r.orig_rate, r.vintage, r.quarter) == (706, "WI", 169000.0, 7.375, 2007, "Q1")
r = p.filter("loan_id = 'F07Q10000001' AND period = 200705").first()
assert (r.current_upb, r.delinq_status, r.loan_age, r.zero_balance_code) == (168000.0, "00", 1, None)
# A loan whose id names another quarter (as in 2005Q2) must stay in this
# batch's partition, so the count still matches the raw file.
import os, shutil
stray = os.path.join(tempfile.mkdtemp(), "2007Q1")
shutil.copytree(raw, stray)
p = os.path.join(stray, "orig_2007Q1.txt")
lines = open(p, encoding="latin-1").readlines()
lines[0] = lines[0].replace("F07Q10000001", "F06Q40000001")
open(p, "w", encoding="latin-1").writelines(lines)
out2 = tempfile.mkdtemp()
third = main(stray, out2)
assert third["orig_rows"] == 200, third
assert not os.path.exists(f"{out2}/orig/vintage=2006"), "stray loan left its batch"
print("OK", first)
