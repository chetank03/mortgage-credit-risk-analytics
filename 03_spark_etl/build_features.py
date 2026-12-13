"""Build the modelling table: a loan-month panel, one sampled month per loan per year.

Usage:
    spark-submit build_features.py <parquet_base> <out_dir> [vintage ...]

Reads <parquet_base>/orig and <parquet_base>/perf (written by convert_batch.py).
Writes <out_dir>/vintage=YYYY/ with one row per loan per calendar year of
observation (proposal objective 3: per-loan-month observations). One random
eligible month per loan-year keeps the panel balanced across years and lets the
modelling step apply any time cutoff (train on months up to Dec 2006 or Dec
2019, proposal Figure 1). Observation years 2010-2017 are skipped: no vintage
in that range, and pre-crisis loans in those years do not bear on the
questions. Runs one vintage at a time to bound shuffle size.

Label (stated in the report): default12 = 1 if the loan is 90+ days delinquent
(status >= 3, or RA) or has zero balance code 02/03/09 in the 12 months AFTER
the observation month. Prepay within 12 months (code 01) is label 0 and flagged
in prepay12 (competing risk).

Eligible observation months: loan age >= 1, not already in default at or
before the month, and the 12-month outcome is observed (12 months of data
remain, or the loan terminated inside the window).

Features use only rows at or before the observation month. Never used as
features (leakage): zero balance code/date, anything after the month.
Sequence columns for the GRU: h{k}_dq (delinquency status) and h{k}_upbchg
(balance change vs the month before) for the month k months before the
observation (k=0 is the observation month itself).
"""
import sys
import time

from pyspark.sql import SparkSession, Window, functions as F

HIST = 12  # months of payment history per row
SEED = 6513

# Freddie sentinels meaning "not available".
SENTINEL = {"fico": 9999, "dti": 999, "ltv": 999, "cltv": 999, "mi_pct": 999}
STATIC = ["fico", "ltv", "cltv", "dti", "orig_upb", "orig_rate", "orig_term",
          "mi_pct", "num_units", "num_borrowers", "first_time_buyer", "occupancy",
          "channel", "purpose", "property_type", "state", "zip3"]


def month_index(col):
    return (F.floor(col / 100) * 12 + col % 100).cast("int")


def build(spark, base, vintage, max_m):
    orig = spark.read.parquet(f"{base}/orig").filter(F.col("vintage") == vintage)
    for c, s in SENTINEL.items():
        orig = orig.withColumn(c, F.when(F.col(c) == s, None).otherwise(F.col(c)))
    orig = orig.select("loan_id", "quarter", *STATIC)

    p = (spark.read.parquet(f"{base}/perf").filter(F.col("vintage") == vintage)
         .withColumn("m", month_index(F.col("period")))
         # RA = REO acquisition; treat as deepest delinquency. Blank/XX -> null.
         .withColumn("dq", F.when(F.col("delinq_status") == "RA", 99)
                     .otherwise(F.col("delinq_status").cast("int")))
         # coalesce: zero_balance_code is null on live months, and
         # (false OR null) is null, which would hide the row from max().
         .withColumn("evt", (F.coalesce(F.col("dq") >= 3, F.lit(False)) |
                             F.coalesce(F.col("zero_balance_code").isin("02", "03", "09"),
                                        F.lit(False))).cast("int"))
         .withColumn("prepay", F.coalesce(F.col("zero_balance_code") == "01",
                                          F.lit(False)).cast("int"))
         # Flags are blank (not "N") on most months, so null -> 0.
         .withColumn("mod", F.coalesce(F.col("mod_flag") == "Y", F.lit(False)).cast("int"))
         .withColumn("defer", F.coalesce(F.col("payment_deferral") == "Y",
                                         F.lit(False)).cast("int")))

    w = Window.partitionBy("loan_id").orderBy("m")
    fut = w.rangeBetween(1, HIST)           # the 12 months after the observation
    past = w.rowsBetween(Window.unboundedPreceding, 0)
    last12 = w.rangeBetween(-(HIST - 1), 0)
    loan = Window.partitionBy("loan_id")

    p = (p
         .withColumn("default12", F.coalesce(F.max("evt").over(fut), F.lit(0)))
         .withColumn("prepay12", F.coalesce(F.max("prepay").over(fut), F.lit(0)))
         .withColumn("defaulted_by_now", F.max("evt").over(past))
         .withColumn("last_m", F.max("m").over(loan))
         .withColumn("terminated", F.max(F.col("zero_balance_code").isNotNull().cast("int")).over(loan))
         .withColumn("ever30", F.max((F.col("dq") >= 1).cast("int")).over(past))
         .withColumn("ever60", F.max((F.col("dq") >= 2).cast("int")).over(past))
         .withColumn("ever_mod", F.max("mod").over(past))
         .withColumn("defer_12m", F.max("defer").over(last12))
         .withColumn("n_dq_12m", F.sum((F.col("dq") >= 1).cast("int")).over(last12))
         .withColumn("last_dq_m", F.max(F.when(F.col("dq") >= 1, F.col("m"))).over(past))
         .withColumn("mo_since_dq", F.col("m") - F.col("last_dq_m"))
         # Balance change vs the previous row (scale-free; null on the first month).
         .withColumn("upbchg", (F.col("current_upb") / F.lag("current_upb", 1).over(w) - 1)
                     .cast("float")))

    # Payment history, k months back (k=0 is the observation month).
    for k in range(HIST):
        p = (p.withColumn(f"h{k}_dq", F.lag("dq", k).over(w))
              .withColumn(f"h{k}_upbchg", F.lag("upbchg", k).over(w)))

    outcome_seen = (F.col("m") + HIST <= max_m) | (
        (F.col("terminated") == 1) & (F.col("last_m") <= F.col("m") + HIST))
    year = F.floor(F.col("period") / 100).cast("int")
    eligible = (p.withColumn("obs_year", year)
                .filter((F.col("loan_age") >= 1) & (F.col("defaulted_by_now") == 0)
                        & F.col("zero_balance_code").isNull() & outcome_seen
                        & ((F.col("obs_year") <= 2009) | (F.col("obs_year") >= 2018))))

    # One random eligible month per loan per calendar year (seeded, reproducible).
    pick = Window.partitionBy("loan_id", "obs_year").orderBy(F.rand(SEED))
    obs = (eligible.withColumn("rn", F.row_number().over(pick)).filter("rn = 1")
           .withColumnRenamed("period", "obs_period"))

    hist_cols = [f"h{k}_{x}" for k in range(HIST) for x in ("dq", "upbchg")]
    dyn = ["loan_age", "current_upb", "current_rate", "eltv", "ever30", "ever60",
           "ever_mod", "defer_12m", "n_dq_12m", "mo_since_dq", "borrower_assistance"]
    out = (obs.select("loan_id", "obs_period", "obs_year", "default12", "prepay12",
                      *dyn, *hist_cols)
           .join(orig, "loan_id")
           .withColumn("upb_ratio", F.col("current_upb") / F.col("orig_upb"))
           .withColumn("vintage", F.lit(vintage)))
    return out


def main(base, out_dir, vintages):
    spark = (SparkSession.builder.appName("freddie_build_features")
             .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
             .getOrCreate())
    perf = spark.read.parquet(f"{base}/perf")
    max_m = perf.select(F.max(month_index(F.col("period")))).first()[0]
    if not vintages:
        vintages = sorted(r[0] for r in perf.select("vintage").distinct().collect())
    for v in vintages:
        t0 = time.time()
        df = build(spark, base, int(v), max_m)
        df.write.mode("overwrite").partitionBy("vintage").parquet(out_dir)
        stats = (spark.read.parquet(out_dir).filter(F.col("vintage") == int(v))
                 .agg(F.count("*").alias("rows"), F.avg("default12").alias("default_rate"))
                 .first())
        print(f'{{"vintage": {v}, "rows": {stats.rows}, '
              f'"default_rate": {stats.default_rate:.4f}, "seconds": {time.time() - t0:.1f}}}',
              flush=True)
    spark.stop()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
