USE ck3399_nyu_edu;
SHOW TABLES;

-- Q1. Scale: rows and 12-month default rate per vintage in the modelling panel.
SELECT vintage, count(*) AS loan_years, round(100 * avg(default12), 2) AS default_pct
FROM fact_loan_year GROUP BY vintage ORDER BY vintage;

-- Q2. House prices: 12-month default rate by price change since origination (all vintages).
SELECT bucket AS hpi_since_origination, count(*) AS loan_years, round(100 * avg(default12), 2) AS default_pct
FROM (SELECT default12,
             CASE WHEN hpi_chg < -0.20 THEN '1: fell >20%'
                  WHEN hpi_chg < -0.10 THEN '2: fell 10-20%'
                  WHEN hpi_chg < 0     THEN '3: fell 0-10%'
                  WHEN hpi_chg < 0.20  THEN '4: rose 0-20%'
                  ELSE                      '5: rose >20%' END AS bucket
      FROM v_loan_year_macro WHERE hpi_chg IS NOT NULL) t
GROUP BY bucket ORDER BY bucket;

-- Q3. Unemployment: default rate by state unemployment rate at observation.
SELECT bucket AS unemployment, count(*) AS loan_years, round(100 * avg(default12), 2) AS default_pct
FROM (SELECT default12,
             CASE WHEN ur < 4 THEN '1: <4%' WHEN ur < 6 THEN '2: 4-6%' WHEN ur < 8 THEN '3: 6-8%'
                  WHEN ur < 10 THEN '4: 8-10%' ELSE '5: 10%+' END AS bucket
      FROM v_loan_year_macro WHERE ur IS NOT NULL) t
GROUP BY bucket ORDER BY bucket;

-- Q4. MapReduce x macro: 2007 lifetime default rate by state vs the state's house price drop
--     from its 2006-07 peak to its 2008-11 trough.
WITH hp AS (
  SELECT state, max(CASE WHEN period BETWEEN 200601 AND 200712 THEN hpi END) AS peak,
                min(CASE WHEN period BETWEEN 200801 AND 201112 THEN hpi END) AS trough
  FROM dim_macro GROUP BY state)
SELECT r.state, r.loans, round(100 * r.defaulted / r.loans, 1) AS default_pct,
       round(100 * (d.trough / d.peak - 1), 1) AS hpi_drop_pct
FROM v_mr_rates r JOIN hp d ON d.state = r.state
WHERE r.vintage = 2007 AND r.loans >= 1000
ORDER BY default_pct DESC LIMIT 10;

-- Q5. Correlation across states of that price drop with the 2007 default rate.
WITH hp AS (
  SELECT state, max(CASE WHEN period BETWEEN 200601 AND 200712 THEN hpi END) AS peak,
                min(CASE WHEN period BETWEEN 200801 AND 201112 THEN hpi END) AS trough
  FROM dim_macro GROUP BY state)
SELECT round(corr(r.defaulted / r.loans, d.trough / d.peak - 1), 3) AS corr_default_vs_hpi_change,
       count(*) AS states
FROM v_mr_rates r JOIN hp d ON d.state = r.state
WHERE r.vintage = 2007 AND r.loans >= 1000;

-- Q6. Monthly roll rate current -> 30 days late, by vintage (from the MapReduce transitions job).
SELECT vintage, round(100 * sum(CASE WHEN to_state = '30' THEN n END) / sum(n), 2) AS c_to_30_pct
FROM v_mr_transitions WHERE from_state = 'C' AND vintage IN (2005, 2006, 2007, 2008, 2018, 2019, 2020, 2021, 2022)
GROUP BY vintage ORDER BY vintage;
