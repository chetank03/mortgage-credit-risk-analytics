# Run the two MapReduce jobs over every vintage. Usage (from ~, with nohup):
#   nohup bash project/mr/run_mapreduce.sh > logs_mr.txt 2>&1 &
# Per vintage: Spark re-exports perf/orig text (gzip) -> Job 1 transitions,
# Job 2 rates (reduce-side join) -> delete the text. Then sum jobs combine the
# per-vintage partial counts. 2007Q1 is also run on the kept raw text and on
# its re-export, and the two outputs must be identical.
set -e
cd ~/project/mr
JAR=$(ls /usr/lib/hadoop/hadoop-streaming*.jar /usr/lib/hadoop-mapreduce/hadoop-streaming*.jar 2>/dev/null | head -1)
SPARK='spark-submit --master yarn --deploy-mode client'
mkdir -p ~/mr_logs
FILES=common.py,transitions_mapper.py,transitions_reducer.py,rates_mapper.py,rates_reducer.py,sum_reducer.py

job() {   # job <name> <out> <input...>
  name=$1; out=$2; shift 2
  ins=""; for i in "$@"; do ins="$ins -input $i"; done
  hdfs dfs -rm -r -skipTrash -f "$out" >/dev/null 2>&1 || true
  t0=$(date +%s)
  hadoop jar "$JAR" -D mapreduce.job.name="freddie_mr_${name}" -D mapreduce.job.reduces=8 \
    -files $FILES -mapper "python3 ${name}_mapper.py" -reducer "python3 ${name}_reducer.py" \
    $ins -output "$out" > ~/mr_logs/${name}_$(echo "$out" | tr / _).log 2>&1
  echo "{\"job\": \"$name\", \"output\": \"$out\", \"seconds\": $(( $(date +%s) - t0 ))}"
}

sumjob() {   # sumjob <in_glob> <out>
  hdfs dfs -rm -r -skipTrash -f "$2" >/dev/null 2>&1 || true
  hadoop jar "$JAR" -D mapreduce.job.name=freddie_mr_sum -D mapreduce.job.reduces=1 \
    -files sum_reducer.py -mapper cat -reducer "python3 sum_reducer.py" \
    -input "$1" -output "$2" > ~/mr_logs/sum_$(echo "$2" | tr / _).log 2>&1
}

date
# Check: raw 2007Q1 text vs its Parquet re-export give identical results.
$SPARK dump_for_mr.py parquet mr_in/check 2007 Q1 > ~/mr_logs/dump_check.log 2>&1
job transitions mr_check/raw_t raw/2007Q1/perf_2007Q1.txt
job transitions mr_check/dump_t mr_in/check/perf
job rates mr_check/raw_r raw/2007Q1/orig_2007Q1.txt raw/2007Q1/perf_2007Q1.txt
job rates mr_check/dump_r mr_in/check/orig mr_in/check/perf
for j in t r; do
  sumjob "mr_check/raw_$j" "mr_check/raw_${j}_sum"; sumjob "mr_check/dump_$j" "mr_check/dump_${j}_sum"
  if diff <(hdfs dfs -cat "mr_check/raw_${j}_sum/part-*") <(hdfs dfs -cat "mr_check/dump_${j}_sum/part-*") > /dev/null; then
    echo "CHECK $j: raw 2007Q1 == re-export ($(hdfs dfs -cat "mr_check/raw_${j}_sum/part-*" | wc -l) lines)"
  else echo "CHECK $j: MISMATCH"; exit 1; fi
done
hdfs dfs -rm -r -skipTrash -f mr_in > /dev/null

for v in 2005 2006 2007 2008 2018 2019 2020 2021 2022; do
  t0=$(date +%s)
  $SPARK dump_for_mr.py parquet mr_in/$v $v > ~/mr_logs/dump_$v.log 2>&1
  echo "{\"dump\": $v, \"seconds\": $(( $(date +%s) - t0 )), \"size\": \"$(hdfs dfs -du -s -h mr_in/$v | awk '{print $1$2}')\"}"
  job transitions mr_out/transitions/$v mr_in/$v/perf
  job rates mr_out/rates/$v mr_in/$v/orig mr_in/$v/perf
  hdfs dfs -rm -r -skipTrash mr_in/$v > /dev/null
done

sumjob "mr_out/transitions/*" mr_final/transitions
sumjob "mr_out/rates/*" mr_final/rates
hdfs dfs -cat 'mr_final/transitions/part-*' > ~/mr_transitions.tsv
hdfs dfs -cat 'mr_final/rates/part-*' > ~/mr_rates.tsv
wc -l ~/mr_transitions.tsv ~/mr_rates.tsv
date
