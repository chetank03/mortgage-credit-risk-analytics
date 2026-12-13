#!/bin/bash
# Live demo (about 3 minutes): run on the Dataproc master from ~.
#   bash ~/project/mr/live_demo.sh
# 1. What is in HDFS. 2. MapReduce reduce-side join (orig x perf) on one quarter of raw
# Freddie Mac text, 2007Q1: default and prepay rate by state. 3. One Hive query that joins
# the full MapReduce output with state house prices.
set -e
cd ~/project/mr
JAR=$(ls /usr/lib/hadoop/hadoop-streaming*.jar | head -1)
OUT=demo_live/rates
line() { printf '\n==== %s ====\n' "$1"; }

line "1. Data in HDFS"
hdfs dfs -du -h -s parquet/orig parquet/perf features 2>/dev/null
hdfs dfs -ls raw/2007Q1 | awk 'NR>1 {printf "%-45s %6.1f MB\n", $8, $5/1e6}'

line "2. MapReduce: default/prepay by state, 2007Q1 (raw text, reduce-side join)"
hdfs dfs -rm -r -skipTrash -f $OUT > /dev/null 2>&1 || true
t0=$(date +%s)
hadoop jar "$JAR" -D mapreduce.job.name=freddie_live_demo -D mapreduce.job.reduces=8 \
  -files common.py,rates_mapper.py,rates_reducer.py \
  -mapper "python3 rates_mapper.py" -reducer "python3 rates_reducer.py" \
  -input raw/2007Q1/orig_2007Q1.txt -input raw/2007Q1/perf_2007Q1.txt -output $OUT 2>&1 \
  | grep --line-buffered -E "map [0-9]+% reduce|completed successfully|Map input records|Reduce output records" | sed -u 's/^.*INFO [A-Za-z.]*: //'
echo "job time: $(( $(date +%s) - t0 )) s"
echo
printf "%-6s %9s %10s %9s\n" state loans default% prepay%
# Each of the 8 reducers emits partial counts per state (in-reducer aggregation); add them up.
hdfs dfs -cat "$OUT/part-*" | awk -F'[|\t,]' '{n[$2]+=$3; d[$2]+=$4; p[$2]+=$5}
  END {for (s in n) if (n[s] >= 2000) printf "%-6s %9d %10.1f %9.1f\n", s, n[s], 100*d[s]/n[s], 100*p[s]/n[s]}' \
  | sort -k3 -nr | head -8

line "3. Hive: full MapReduce output (all 2007 loans) joined with FHFA house prices"
beeline -u jdbc:hive2://localhost:10000 --silent=true --showHeader=true --outputformat=table -e "
USE ck3399_nyu_edu;
WITH hp AS (SELECT state, min(CASE WHEN period BETWEEN 200801 AND 201112 THEN hpi END)
                         / max(CASE WHEN period BETWEEN 200601 AND 200712 THEN hpi END) - 1 AS chg
            FROM dim_macro GROUP BY state)
SELECT round(corr(r.defaulted / r.loans, hp.chg), 3) AS corr_default_vs_house_prices, count(*) AS states
FROM v_mr_rates r JOIN hp ON hp.state = r.state WHERE r.vintage = 2007 AND r.loans >= 1000;" 2>&1 | grep -v SLF4J
