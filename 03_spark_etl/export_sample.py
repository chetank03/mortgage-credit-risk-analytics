"""Export the rows the local models need as one Parquet file.

Usage:
    spark-submit export_sample.py <features_dir> <out_dir> [pct]

Keeps every row of the pre-2007 training set (outcome known by Dec 2006, a
small set) plus a uniform pct% sample of loans (default 10) for everything
else. Sampling is by loan, so a sampled loan keeps all its panel rows. Column
s10 marks the sampled loans; train_local.py uses only s10 rows outside the
pre-2007 training set, so every set it uses is uniform and default rates and
calibration stay true. Doubles become float32 to halve the download.
"""
import sys

from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("freddie_export_sample").getOrCreate()
src, out = sys.argv[1], sys.argv[2]
pct = int(sys.argv[3]) if len(sys.argv) > 3 else 10

df = spark.read.parquet(src)
obs_m = F.floor(F.col("obs_period") / 100) * 12 + F.col("obs_period") % 100
pre2007_train = obs_m + 12 <= 2006 * 12 + 12
df = (df.withColumn("s10", (F.abs(F.hash("loan_id")) % 100 < pct).cast("int"))
        .filter(pre2007_train | (F.col("s10") == 1)))
df = df.select([F.col(c).cast("float").alias(c) if t == "double" else F.col(c)
                for c, t in df.dtypes])
df.coalesce(1).write.mode("overwrite").option("compression", "zstd").parquet(out)

s = spark.read.parquet(out).groupBy("vintage").agg(
    F.count("*").alias("rows"), F.sum("s10").alias("s10_rows"),
    F.round(F.avg("default12"), 4).alias("default_rate"))
s.orderBy("vintage").show()
spark.stop()
