"""Convert one Freddie Mac origination quarter (raw pipe text) to Parquet.

Usage:
    spark-submit convert_batch.py <raw_dir> <out_base>

<raw_dir> holds orig_YYYYQn.txt and perf_YYYYQn.txt (HDFS or local).
Writes:
    <out_base>/orig/vintage=YYYY/quarter=Qn/   all 31 origination fields
    <out_base>/perf/vintage=YYYY/quarter=Qn/   14 of 35 performance fields
Re-running a quarter overwrites only that quarter's partitions.
Prints one JSON line with row counts for the batch log (proposal 5.2 step 4).
Field layout: Freddie Mac SFLLD file_layout.xlsx, Release 48.
"""
import json
import re
import sys
import time

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StructType, StructField, StringType

# (name, type) in file order. Every field is listed so the column count is
# checked against the layout; None = read but not kept.
ORIG = [
    ("fico", "int"), ("first_payment_date", "int"), ("first_time_buyer", "string"),
    ("maturity_date", "int"), ("msa", "int"), ("mi_pct", "int"), ("num_units", "int"),
    ("occupancy", "string"), ("cltv", "int"), ("dti", "int"), ("orig_upb", "double"),
    ("ltv", "int"), ("orig_rate", "double"), ("channel", "string"),
    ("prepay_penalty", "string"), ("amort_type", "string"), ("state", "string"),
    ("property_type", "string"), ("zip3", "string"), ("loan_id", "string"),
    ("purpose", "string"), ("orig_term", "int"), ("num_borrowers", "int"),
    ("seller", "string"), ("super_conforming", "string"), ("pre_harp_loan_id", "string"),
    ("special_eligibility", "string"), ("harp", "string"), ("valuation_method", "int"),
    ("interest_only", "string"), ("vantage_score", "int"),
]

PERF = [
    ("loan_id", "string"), ("period", "int"), ("current_upb", "double"),
    ("delinq_status", "string"), ("loan_age", "int"), ("remaining_months", "int"),
    ("defect_settlement_date", None), ("mod_flag", "string"),
    ("zero_balance_code", "string"), ("zero_balance_date", "int"),
    ("current_rate", "double"), ("non_interest_upb", None), ("ddlpi", None),
    ("mi_recoveries", None), ("net_sale_proceeds", None), ("non_mi_recoveries", None),
    ("total_expenses", None), ("legal_costs", None), ("maintenance_costs", None),
    ("taxes_insurance", None), ("misc_expenses", None), ("actual_loss", None),
    ("cumulative_mod_cost", None), ("step_rate", None),
    ("payment_deferral", "string"), ("eltv", "int"), ("zb_removal_upb", None),
    ("delinquent_interest", None), ("disaster_delinq", "string"),
    ("borrower_assistance", "string"), ("current_mod_cost", None),
    ("interest_bearing_upb", None), ("mi_cancellation", None),
    ("servicer", None), ("cramdown_costs", None),
]
assert len(ORIG) == 31 and len(PERF) == 35
assert sum(t is not None for _, t in PERF) == 14


def read(spark, path, fields, vintage, quarter):
    schema = StructType([StructField(n, StringType()) for n, _ in fields])
    # FAILFAST: a line with extra fields stops the batch instead of being
    # silently truncated. Empty fields become null.
    df = spark.read.csv(path, sep="|", schema=schema, mode="FAILFAST")
    df = df.select([F.col(n).cast(t).alias(n) for n, t in fields if t])
    # Partition by the file's quarter, not the loan id's: a few loans carry an
    # id from a neighbouring quarter (2005Q2 has one F04Q4 and one F05Q3), and
    # filing them elsewhere let a later batch's overwrite drop them.
    return df.withColumn("vintage", F.lit(vintage)).withColumn("quarter", F.lit(quarter))


def main(raw_dir, out_base):
    spark = (SparkSession.builder.appName("freddie_convert_batch")
             .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
             .getOrCreate())
    # Batch quarter from the directory name (raw/YYYYQn/, proposal 5.2).
    m = re.findall(r"(\d{4})Q([1-4])", raw_dir)
    if not m:
        sys.exit(f"raw_dir must end in YYYYQn: {raw_dir}")
    vintage, quarter = int(m[-1][0]), "Q" + m[-1][1]
    t0 = time.time()
    log = {"batch": f"{vintage}{quarter}"}
    for name, fields in (("orig", ORIG), ("perf", PERF)):
        df = read(spark, f"{raw_dir}/{name}_{vintage}{quarter}.txt", fields, vintage, quarter)
        df.write.mode("overwrite").partitionBy("vintage", "quarter").parquet(f"{out_base}/{name}")
        # Rows now on disk for this quarter; compare with wc -l of the raw file.
        written = spark.read.parquet(f"{out_base}/{name}")
        log[f"{name}_rows"] = written.filter(
            (F.col("vintage") == vintage) & (F.col("quarter") == quarter)).count()
    log["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(log))
    spark.stop()
    return log


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
