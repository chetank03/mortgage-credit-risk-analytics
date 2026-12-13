"""Write Hive DDL for external tables over our existing HDFS Parquet (zero copy).

    spark-submit gen_ddl.py <out.sql>

Column types come from the Parquet schemas Spark wrote, so Hive reads the same files.
Tables (database ck3399_nyu_edu):
  dim_loan        parquet/orig   origination record, one row per loan   (partitioned vintage, quarter)
  fact_perf       parquet/perf   monthly performance, one row per loan-month
  fact_loan_year  features       modelling panel, one row per loan-year (partitioned vintage)
  dim_macro       hive/macro     state x month: house prices, unemployment, mortgage rate
  mr_rates, mr_transitions       MapReduce outputs
"""
import sys

from pyspark.sql import SparkSession

HIVE = {"string": "STRING", "int": "INT", "bigint": "BIGINT", "double": "DOUBLE", "float": "FLOAT",
        "boolean": "BOOLEAN", "date": "DATE", "smallint": "SMALLINT", "tinyint": "TINYINT",
        "timestamp": "TIMESTAMP"}
DB = "ck3399_nyu_edu"

spark = SparkSession.builder.appName("hive_ddl").getOrCreate()
jvm = spark.sparkContext._jvm
home = jvm.org.apache.hadoop.fs.FileSystem.get(spark.sparkContext._jsc.hadoopConfiguration()) \
    .getHomeDirectory().toString()

out = [f"USE {DB};"]
for name, path, parts in [("dim_loan", "parquet/orig", ["vintage", "quarter"]),
                          ("fact_perf", "parquet/perf", ["vintage", "quarter"]),
                          ("fact_loan_year", "features", ["vintage"])]:
    schema = spark.read.parquet(f"{home}/{path}").schema
    def col(f):
        t = f.dataType.simpleString()
        if t not in HIVE:
            raise SystemExit(f"unmapped type {t} for {name}.{f.name}")
        return f"`{f.name}` {HIVE[t]}"
    cols = ",\n  ".join(col(f) for f in schema if f.name not in parts)
    pcols = ", ".join(col(f) for f in schema if f.name in parts)
    out += [f"DROP TABLE IF EXISTS {name};",
            f"CREATE EXTERNAL TABLE {name} (\n  {cols}\n)\nPARTITIONED BY ({pcols})\n"
            f"STORED AS PARQUET\nLOCATION '{home}/{path}';",
            f"MSCK REPAIR TABLE {name};"]

out += [
    "DROP TABLE IF EXISTS dim_macro;",
    "CREATE EXTERNAL TABLE dim_macro (state STRING, period INT, hpi DOUBLE, ur DOUBLE, pmms DOUBLE)\n"
    "ROW FORMAT DELIMITED FIELDS TERMINATED BY ','\n"
    f"LOCATION '{home}/hive/macro'\nTBLPROPERTIES ('skip.header.line.count'='1');",
    "DROP TABLE IF EXISTS mr_rates;",
    "CREATE EXTERNAL TABLE mr_rates (k STRING, v STRING)\n"
    f"ROW FORMAT DELIMITED FIELDS TERMINATED BY '\\t'\nLOCATION '{home}/hive/mr_rates';",
    "DROP TABLE IF EXISTS mr_transitions;",
    "CREATE EXTERNAL TABLE mr_transitions (k STRING, n BIGINT)\n"
    f"ROW FORMAT DELIMITED FIELDS TERMINATED BY '\\t'\nLOCATION '{home}/hive/mr_transitions';",
]
open(sys.argv[1], "w").write("\n\n".join(out) + "\n")
print("wrote", sys.argv[1], "home", home)
