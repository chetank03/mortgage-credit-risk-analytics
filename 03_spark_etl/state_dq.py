"""State x month delinquency rates of the loan book, for the st_dq* features.

For every state and calendar month: live loans (a performance record with no
zero-balance code), how many were 30+ and 90+ days late (RA counts as 90+).
Joined one quarter at a time with a broadcast of that quarter's loan_id -> state,
so the 946M-row performance table is never shuffled.

  spark-submit --deploy-mode client state_dq.py <hdfs base> <local out.csv>
"""
import sys

import pandas as pd

from pyspark.sql import SparkSession, functions as F


def quarter_counts(orig, perf, v, q):
    part = (F.col("vintage") == v) & (F.col("quarter") == q)
    states = F.broadcast(orig.filter(part).select("loan_id", "state"))
    p = (perf.filter(part & F.col("zero_balance_code").isNull())
         .select("loan_id", "period",
                 F.when(F.col("delinq_status") == "RA", 99)
                  .otherwise(F.col("delinq_status").cast("int")).alias("dq")))
    return (p.join(states, "loan_id")
            .groupBy("state", "period")
            .agg(F.count("*").alias("n"),
                 F.sum((F.col("dq") >= 1).cast("int")).alias("dq30"),
                 F.sum((F.col("dq") >= 3).cast("int")).alias("dq90")))


def main(base, out):
    spark = SparkSession.builder.appName("state_dq").getOrCreate()
    orig, perf = spark.read.parquet(f"{base}/orig"), spark.read.parquet(f"{base}/perf")
    parts = []
    for v, q in sorted(tuple(r) for r in orig.select("vintage", "quarter").distinct().collect()):
        parts.append(quarter_counts(orig, perf, v, q).toPandas())
        print(v, q, len(parts[-1]), int(parts[-1].n.sum()), flush=True)
    total = pd.concat(parts).groupby(["state", "period"], as_index=False)[["n", "dq30", "dq90"]].sum()
    total.sort_values(["state", "period"]).to_csv(out, index=False)
    print("rows", len(total), "loan-months", int(total.n.sum()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
