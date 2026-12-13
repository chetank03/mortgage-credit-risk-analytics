# Cluster: features -> sample export -> MLlib LR + GBT. Run with nohup from ~.
set -e
cd ~
S='spark-submit --master yarn --deploy-mode client'
date > logs_stage.txt
$S project/build_features.py parquet features > logs_features.txt 2>&1
hdfs dfs -du -s -h features >> logs_stage.txt
$S project/export_sample.py features export 10 > logs_export.txt 2>&1
hdfs dfs -get -f 'export/part-*.parquet' features_sample.parquet
ls -l features_sample.parquet >> logs_stage.txt
$S --py-files project/splits.py project/mllib_baseline.py features mllib_results.json > logs_mllib.txt 2>&1
date >> logs_stage.txt
