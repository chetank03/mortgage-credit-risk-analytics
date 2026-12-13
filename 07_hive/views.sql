USE ck3399_nyu_edu;

-- MapReduce output keys split into columns.
CREATE OR REPLACE VIEW v_mr_rates AS
SELECT CAST(split(k, '\\|')[0] AS INT) AS vintage, split(k, '\\|')[1] AS state,
       CAST(split(v, ',')[0] AS BIGINT) AS loans, CAST(split(v, ',')[1] AS BIGINT) AS defaulted,
       CAST(split(v, ',')[2] AS BIGINT) AS prepaid
FROM mr_rates;

CREATE OR REPLACE VIEW v_mr_transitions AS
SELECT CAST(split(k, '\\|')[0] AS INT) AS vintage, split(k, '\\|')[1] AS from_state,
       split(k, '\\|')[2] AS to_state, n
FROM mr_transitions
WHERE split(k, '\\|')[1] <> 'end';

-- Macro table keyed by month index m = year*12 + month-1, so lags are plain subtraction.
-- Materialized (ORC): as a view, Hive 3 returned m = 0 for this text table.
DROP VIEW IF EXISTS v_macro;
DROP TABLE IF EXISTS macro_m;
CREATE TABLE macro_m STORED AS ORC AS
SELECT state, (period DIV 100) * 12 + period % 100 - 1 AS m, hpi, ur, pmms FROM dim_macro;

-- Star join: each loan-year fact row with macro conditions known at the observation month
-- (HPI lagged 3 months, unemployment 1 month), same rules as 04_macro/macro.py.
CREATE OR REPLACE VIEW v_loan_year_macro AS
SELECT f.loan_id, f.vintage, f.obs_period, f.state, f.default12, f.ltv, f.upb_ratio, f.current_rate,
       ho.hpi / hg.hpi - 1                           AS hpi_chg,
       f.ltv * f.upb_ratio / (ho.hpi / hg.hpi)       AS mtm_ltv,
       u.ur,
       f.current_rate - p.pmms                       AS rate_incentive
FROM (SELECT *, (obs_period DIV 100) * 12 + obs_period % 100 - 1 AS m
      FROM fact_loan_year) f
LEFT JOIN macro_m ho ON ho.state = f.state AND ho.m = f.m - 3
LEFT JOIN macro_m hg ON hg.state = f.state AND hg.m = f.m - f.loan_age - 3
LEFT JOIN macro_m u  ON u.state = f.state AND u.m = f.m - 1
LEFT JOIN (SELECT m, max(pmms) AS pmms FROM macro_m GROUP BY m) p ON p.m = f.m;
