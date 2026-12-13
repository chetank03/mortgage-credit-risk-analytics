#!/bin/bash
# Build the Hive warehouse over our HDFS data and run the analysis queries.
# Run from ~/project/hive with macro_state_month.csv there and ~/mr_rates.tsv, ~/mr_transitions.tsv in ~.
set -e
cd "$(dirname "$0")"
BL="beeline -u jdbc:hive2://localhost:10000 --silent=true --showHeader=true --outputformat=table"

for t in macro mr_rates mr_transitions; do hdfs dfs -mkdir -p hive/$t; done
hdfs dfs -put -f macro_state_month.csv hive/macro/
hdfs dfs -put -f ~/mr_rates.tsv hive/mr_rates/
hdfs dfs -put -f ~/mr_transitions.tsv hive/mr_transitions/

spark-submit --master yarn --deploy-mode client gen_ddl.py create_tables.sql 2>/dev/null
$BL -f create_tables.sql
$BL -f views.sql
$BL -f queries.sql 2>&1 | tee ~/hive_results.txt
