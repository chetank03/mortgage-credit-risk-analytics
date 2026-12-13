#!/usr/bin/env bash
# One origination quarter through the pipeline (proposal section 5.2).
#   bash run_batch.sh ~/uploads/historical_data_2007Q1.zip [--keep-raw]
# Steps: unzip -> hdfs put raw/YYYYQn -> Spark to Parquet -> row-count check
#        -> log -> delete raw (unless --keep-raw, e.g. while MapReduce jobs are
#        still being written and need this quarter's text).
# MapReduce jobs (step 2 in the proposal) slot in after the put once they exist.
set -euo pipefail

zip=$1; keep=${2:-}
q=$(basename "$zip" .zip); q=${q#historical_data_}            # 2007Q1
[[ $q =~ ^[0-9]{4}Q[1-4]$ ]] || { echo "bad zip name: $zip"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
local_dir=~/raw_local/$q
log=~/project/batch_log.jsonl

mkdir -p "$local_dir"
unzip -o -q "$zip" -d "$local_dir"
orig_wc=$(wc -l < "$local_dir/orig_$q.txt"); perf_wc=$(wc -l < "$local_dir/perf_$q.txt")
echo "local rows: orig=$orig_wc perf=$perf_wc"

hdfs dfs -mkdir -p raw/$q
hdfs dfs -put -f "$local_dir"/*.txt raw/$q/
hdfs dfs -du -h raw/$q

out=$(spark-submit --master yarn --deploy-mode client "$here/convert_batch.py" raw/$q parquet 2>/dev/null | tail -1)
echo "spark: $out"
spark_orig=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['orig_rows'])" "$out")
spark_perf=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['perf_rows'])" "$out")

if [[ $spark_orig != "$orig_wc" || $spark_perf != "$perf_wc" ]]; then
    echo "COUNT MISMATCH: keeping raw/$q for inspection"; exit 1
fi
echo "counts match"
hdfs dfs -du -s -h parquet/orig parquet/perf
python3 -c "import json,sys;d=json.loads(sys.argv[1]);d.update(orig_wc=int(sys.argv[2]),perf_wc=int(sys.argv[3]));print(json.dumps(d))" \
    "$out" "$orig_wc" "$perf_wc" >> "$log"

rm -rf "$local_dir"
if [[ $keep == --keep-raw ]]; then
    echo "kept raw/$q in HDFS"
else
    hdfs dfs -rm -r -skipTrash raw/$q
fi
hdfs dfs -du -s -h /user/$USER
