# Scalable Mortgage Credit Risk Analytics

Predicting which US mortgages will become seriously delinquent (90+ days late or a default
termination) in the next 12 months, from Freddie Mac loan-level data, with Hadoop MapReduce,
Spark, Hive and Spark MLlib on NYU Dataproc, plus GPU XGBoost and a GRU sequence model.

CS-GY 6513-C Big Data, Fall 2026, NYU Tandon (Prof. Amit Patel).
Team: Chetan Kodeboyina (ck3399), Qiheng Li (ql2813), Meghana Gudamsetty (mg8716).

## What it does

| Stage | Tech | Code | Output |
|---|---|---|---|
| 1. Ingest | HDFS, PySpark | `03_spark_etl/run_batch.sh`, `convert_batch.py` | 36 quarters (2005-08, 2018-22) as Snappy Parquet, partitioned by vintage/quarter |
| 2. MapReduce | Hadoop Streaming (Python) | `02_mapreduce/` | Default/prepay rates by vintage x state (reduce-side join), monthly delinquency transition counts |
| 3. Features | PySpark window functions | `03_spark_etl/build_features.py` | 72.1M-row loan-year panel, 12-month label, payment-history features |
| 4. Macro data | pandas | `04_macro/macro.py` | State x month house prices (FHFA), unemployment (BLS), 30-yr rate (Freddie Mac PMMS) |
| 5. Models (cluster) | Spark MLlib | `05_model/mllib_baseline.py` | Logistic regression + GBT on the full panel |
| 6. Models (GPU PC) | XGBoost, PyTorch | `05_model/train_local.py` | XGBoost + GRU over the 12-month history, with and without macro features |
| 7. Warehouse | Hive | `07_hive/` | External tables over the Parquet (zero copy), star join of the panel with macro data, analysis queries |
| 8. Dashboard | Streamlit, Plotly | `06_dashboard/` | Live demo: MapReduce insights, Hive + macro, model results, score a loan |

Out-of-time evaluation (no leakage): a model trained on outcomes known by Dec 2006 is tested on
the 2007 vintage onward; a model trained on outcomes known by Dec 2019 is tested on the pandemic
(2020-21) and the 2022-23 rate rise. Metrics: ROC-AUC, PR-AUC, Brier, top-decile capture, lift,
calibration (never accuracy: defaults are 0.5-4% of rows).

## Repository layout

```
02_mapreduce/   Hadoop Streaming jobs (mappers, reducers), runner, live demo, tests
03_spark_etl/   ingestion (zip -> HDFS -> Parquet), feature panel, export for the GPU PC, tests
04_macro/       macro data table builder (+ self-check)
05_model/       out-of-time splits, Spark MLlib baseline, XGBoost + GRU trainer
06_dashboard/   Streamlit app, single-loan scorer, scorer test
07_hive/        DDL generator, views, analysis queries, results
```

Raw Freddie Mac data is not in this repo (license: free registration at freddiemac.com; the
data may not be redistributed). Model outputs too large for git (`preds_*.parquet`) are excluded.

## How to run

### 0. Data
Register at https://freddiemac.embs.com/FLoan/ and download the Standard dataset quarterly zips
`historical_data_YYYYQn.zip` for 2005Q1-2008Q4 and 2018Q1-2022Q4. Upload each zip to the
Dataproc master (`~/uploads/`). Code goes in `~/project/` on the master (`mr/` for MapReduce).

### 1. Ingest one quarter at a time (cluster)
```bash
bash ~/project/run_batch.sh ~/uploads/historical_data_2007Q1.zip [--keep-raw]
```
Unzips, puts the text in HDFS, converts to Parquet with Spark, checks Spark row counts equal
`wc -l`, logs to `~/project/batch_log.jsonl`, then deletes the raw text (20 GB HDFS quota).

### 2. MapReduce (cluster)
```bash
nohup bash ~/project/mr/run_mapreduce.sh > logs_mr.txt 2>&1 &
```
First checks that both jobs give identical output on the kept raw 2007Q1 text and on its
Parquet re-export, then runs every vintage. Writes `~/mr_rates.tsv`, `~/mr_transitions.tsv`.
Short live demo (one quarter sample + one Hive query): `bash ~/project/mr/live_demo.sh`.

### 3. Features, export and MLlib (cluster)
```bash
nohup bash ~/project/run_model_stage.sh > logs_stage.txt 2>&1 &
```
`build_features.py parquet features` -> `export_sample.py features export 10` ->
`mllib_baseline.py` (LR + GBT, both experiments, JSON metrics). Use `--deploy-mode client`
(the cluster default runs the driver on a worker). If the 5-hour YARN limit is hit, rerun one
model with `--only pre2020 --models GBTClassifier --train-pct 20`.

### 4. Macro table (anywhere with internet)
```bash
python 04_macro/macro.py                       # self-check
python 04_macro/macro.py hpi_at_state.csv la.data.3.AllStatesS historicalweeklydata.xlsx macro_state_month.csv
```
Inputs: https://www.fhfa.gov/hpi/download/quarterly_datasets/hpi_at_state.csv,
https://download.bls.gov/pub/time.series/la/la.data.3.AllStatesS (send a User-Agent with an email),
https://www.freddiemac.com/pmms/docs/historicalweeklydata.xlsx.

### 5. XGBoost + GRU (GPU PC)
```bash
pip install -r requirements.txt
cd 05_model
python train_local.py features_sample.parquet --out results
python train_local.py features_sample.parquet --out results_macro --macro ../04_macro/macro_state_month.csv
```
About 15 minutes on an RTX 5070 Ti. Writes metrics, lift, importances, ROC/calibration plots,
predictions and the saved models (`xgb_*.json`, `gru_*.pt`).

Then recalibration and the state comparison (needs both results dirs):
```bash
python postprocess.py features_sample.parquet results results_macro
```
Writes `recalibration.csv`, `recalibration_*.png` and `state_preds.csv` into each results dir.

### 6. Hive (cluster)
```bash
cd ~/project/hive && bash run_hive.sh      # needs macro_state_month.csv and ~/mr_*.tsv
```

### 7. Dashboard (PC)
```bash
cd 06_dashboard && streamlit run app.py --server.headless true     # Windows: run_dashboard.bat
```

### Tests
```bash
python 02_mapreduce/test_mapreduce.py <2007Q1 sample dir>      # raw == re-export, rates vs pandas
python 03_spark_etl/test_convert_batch.py <2007Q1 sample dir>
python 03_spark_etl/test_build_features.py <2007Q1 sample dir>   # vs a pandas recomputation
python 04_macro/macro.py                              # lag/leakage self-check
python 06_dashboard/test_score.py <features.parquet> 05_model/results   # scorer == trainer
```

## Code logic (high level)

- **Ingestion** (`convert_batch.py`): reads the pipe-delimited origination (31 fields, all kept)
  and performance (35 fields, 14 kept) files with explicit schemas that are checked against the
  Freddie Mac layout, adds `vintage`/`quarter` from the file name and writes Parquet.
- **MapReduce** (`02_mapreduce/`): `rates` is a reduce-side join keyed by loan id (mapper tags
  origination vs performance lines; reducer emits per vintage x state: loans, ever defaulted,
  prepaid), with in-reducer aggregation and a final sum job. `transitions` rebuilds each loan's
  monthly status path (C, 30, 60, 90+, PREPAID, DEFAULT) and counts month-to-month moves.
- **Features** (`build_features.py`): Freddie sentinel codes (FICO 9999, DTI/LTV 999) become
  nulls; one random eligible month per loan per year. Window
  functions give the label (90+ days late or zero-balance code 02/03/09 in the next 12 months)
  and history features (ever 30/60 days late, months since last delinquency, modifications,
  deferrals, balance change, a 12-month delinquency/balance history for the GRU). Nothing after
  the observation month is used.
- **Splits** (`splits.py`): a training row's 12-month outcome window must end by the cutoff.
- **Models**: MLlib pipelines (imputer, one-hot, scaler, LR / GBT). XGBoost with native
  categoricals and early stopping on a loan-level holdout. The GRU reads the 12-month history;
  static features are z-scored and clipped to [-5, 5] (recent vintages sit far outside the
  2005-06 range).
- **Macro** (`macro.py`): HPI lagged 3 months, unemployment 1 month (publication delays), PMMS
  for the observation month; features include house price change since origination,
  mark-to-market LTV, unemployment change and refinance incentive.
- **Hive** (`gen_ddl.py`): generates external-table DDL from the Parquet schemas, so Hive reads
  the files Spark wrote. `views.sql` builds the star join; `queries.sql` holds the analyses.

## Results (ROC-AUC / PR-AUC)

| Test slice (actual 12-mo default rate) | MLlib LR | MLlib GBT | XGBoost | GRU |
|---|---|---|---|---|
| 2007 vintage backtest (4.3%) | .785 / .325 | .819 / .347 | .835 / .389 | .841 / .415 |
| 2008 vintage (3.1%) | .781 / .288 | .838 / .299 | .858 / .351 | .854 / .373 |
| 2018-19 vintages (2.2%) | .752 / .149 | .766 / .215 | .796 / .269 | .808 / .289 |
| 2020 vintage (0.55%) | .840 / .163 | .860 / .206 | .877 / .297 | .887 / .342 |
| 2021 vintage (0.67%) | .820 / .148 | .864 / .215 | .873 / .275 | .872 / .289 |
| 2022 vintage (1.3%) | .806 / .173 | .852 / .250 | .864 / .305 | .845 / .284 |
| Pandemic, obs 2020-21 (1.6%), trained to 2019 | .842 / .142 | .836 / .331 | .851 / .378 | .865 / .394 |
| Rate rise, obs 2022-23 (0.73%), trained to 2019 | .841 / .082 | .853 / .285 | .865 / .334 | .870 / .350 |

- A model trained only on pre-2007 outcomes ranks the crisis loans well (AUC 0.84) but
  under-predicts the level (1.7% predicted vs 4.3% actual): ranking survives a regime change,
  calibration does not.
- The GRU over the payment history has the best PR-AUC on 7 of 8 slices.
- Hive, all 72M loan-years: 12-month default rate is 11.5% where state house prices fell more
  than 20% since origination vs 0.6% where they rose more than 20%; across states, the 2007
  vintage default rate correlates -0.90 with the state's 2006-11 house price drop.
- Macro features raise AUC slightly and improve calibration under stress (2007 predicted
  1.7% -> 2.0-2.2%).
- Recalibrating (isotonic/Platt) on the latest year with known outcomes helps only while the
  regime persists: crisis 2009, GRU + macro 2.1% -> 2.5% vs 3.6% actual; but fit on the 2020
  pandemic peak, base models predict 2.6-3.1% for 2022-23 vs 0.73% actual. AUC unchanged.
- By state, the 2007 backtest correlates only 0.14-0.25 with observed default rates: the models
  flag LA, MS, AL (Katrina in the training years), not NV, FL, AZ, CA. Pandemic: 0.83-0.85.
- Adding each state's recent delinquency (`03_spark_etl/state_dq.py`: 30+/90+ share of live loans
  last month and its 6-month change, from all 954M live loan-months) helps XGBoost: 2007 backtest
  PR-AUC .385 -> .416, state correlation 0.17 -> 0.42. The GRU does not benefit (PR-AUC .418 -> .390).
  Run: `python train_local.py features_sample.parquet --out results_dq --macro ../04_macro/macro_state_month.csv --dq state_dq.csv`,
  then `python compare_runs.py results results_macro results_dq`.

## Data sources

- Freddie Mac Single-Family Loan-Level Dataset: https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset
- FHFA House Price Index (state, all-transactions): https://www.fhfa.gov/data/hpi
- BLS Local Area Unemployment Statistics: https://www.bls.gov/lau/
- Freddie Mac Primary Mortgage Market Survey: https://www.freddiemac.com/pmms
