"""Re-export one vintage (or one quarter) from Parquet as pipe text for MapReduce.

Usage: spark-submit dump_for_mr.py <parquet_base> <out_dir> <vintage> [quarter]
Writes <out_dir>/perf (loan_id|period|delinq_status|zero_balance_code) and
<out_dir>/orig (loan_id|state), gzip text. Raw text was deleted after each
ingestion batch, so this rebuilds just the columns the two jobs read.
"""
import sys

from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("freddie_dump_for_mr").getOrCreate()
base, out, v = sys.argv[1], sys.argv[2], int(sys.argv[3])
q = sys.argv[4] if len(sys.argv) > 4 else None


def dump(table, cols, path):
    df = spark.read.parquet(f"{base}/{table}").filter(F.col("vintage") == v)
    if q:
        df = df.filter(F.col("quarter") == q)
    # coalesce: concat_ws drops nulls, which would shift the fields.
    line = F.concat_ws("|", *[F.coalesce(F.col(c).cast("string"), F.lit("")) for c in cols])
    df.select(line.alias("value")).write.mode("overwrite") \
      .option("compression", "gzip").text(f"{out}/{path}")


dump("perf", ["loan_id", "period", "delinq_status", "zero_balance_code"], "perf")
dump("orig", ["loan_id", "state"], "orig")
spark.stop()
