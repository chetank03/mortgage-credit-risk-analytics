"""Proposal objective 5: logistic regression and GBTClassifier in Spark MLlib.

Usage:
    spark-submit --py-files splits.py mllib_baseline.py <features_dir> <out_json>

Runs on the full features table on the cluster (no sampling), for both
out-of-time experiments in splits.py, with the same strict cutoffs as
train_local.py so the numbers compare directly.
"""
import json
import sys
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (Imputer, OneHotEncoder, StandardScaler, StringIndexer,
                                VectorAssembler)
from pyspark.sql import SparkSession, functions as F

from splits import EXPERIMENTS

NUM = ["fico", "ltv", "cltv", "dti", "orig_upb", "orig_rate", "orig_term", "mi_pct",
       "num_units", "num_borrowers", "loan_age", "current_upb", "current_rate", "eltv",
       "ever30", "ever60", "ever_mod", "defer_12m", "n_dq_12m", "mo_since_dq", "upb_ratio"]
CAT = ["first_time_buyer", "occupancy", "channel", "purpose", "property_type", "state"]
SEED = 6513

spark = SparkSession.builder.appName("freddie_mllib").getOrCreate()
df = spark.read.parquet(sys.argv[1])
df = (df.withColumn("mo_since_dq", F.coalesce("mo_since_dq", F.lit(999)))
        .withColumn("obs_m", F.floor(F.col("obs_period") / 100) * 12 + F.col("obs_period") % 100)
        .fillna("NA", subset=CAT)
        .withColumn("label", F.col("default12").cast("double")))
for c in NUM:
    df = df.withColumn(c, F.col(c).cast("double"))

prep = [Imputer(inputCols=NUM, outputCols=[c + "_i" for c in NUM], strategy="median"),
        StringIndexer(inputCols=CAT, outputCols=[c + "_x" for c in CAT], handleInvalid="keep")]
models = {
    "LogisticRegression": prep + [
        OneHotEncoder(inputCols=[c + "_x" for c in CAT], outputCols=[c + "_o" for c in CAT]),
        VectorAssembler(inputCols=[c + "_i" for c in NUM] + [c + "_o" for c in CAT],
                        outputCol="raw"),
        StandardScaler(inputCol="raw", outputCol="features"),
        LogisticRegression(maxIter=50, regParam=1e-4)],
    # Trees take the indexed categoricals directly (state has ~55 levels).
    "GBTClassifier": prep + [
        VectorAssembler(inputCols=[c + "_i" for c in NUM] + [c + "_x" for c in CAT],
                        outputCol="features"),
        GBTClassifier(maxIter=60, maxDepth=6, stepSize=0.1, subsamplingRate=0.5,
                      maxBins=64, seed=SEED)],
}
roc = BinaryClassificationEvaluator(metricName="areaUnderROC")
pr = BinaryClassificationEvaluator(metricName="areaUnderPR")
prob1 = F.udf(lambda v: float(v[1]), "double")

out = []
for exp_name, exp in EXPERIMENTS.items():
    train = df.filter(F.col("obs_m") + 12 <= exp["train_end"]).cache()
    n_train = train.count()
    for model_name, stages in models.items():
        t0 = time.time()
        model = Pipeline(stages=stages).fit(train)
        secs = round(time.time() - t0, 1)
        for test_name, cond in exp["tests"].items():
            t = df.filter(F.col("obs_m") + 12 > exp["train_end"])
            for col, vals in cond.items():
                t = t.filter(F.col(col).isin(vals))
            p = model.transform(t).withColumn("p", prob1("probability")).cache()
            agg = p.agg(F.count("*"), F.avg("label"), F.avg("p")).first()
            out.append({"experiment": exp_name, "model": model_name, "test": test_name,
                        "train_rows": n_train, "train_seconds": secs, "n": agg[0],
                        "default_rate": agg[1], "mean_pred": agg[2],
                        "roc_auc": roc.evaluate(p), "pr_auc": pr.evaluate(p)})
            p.unpersist()
            print(json.dumps(out[-1]), flush=True)
    train.unpersist()

with open(sys.argv[2], "w") as f:
    json.dump(out, f, indent=1)
spark.stop()
