-- 04  Vintage curves: cumulative default rate by months on book (MOB).
--
-- For every issue quarter and MOB m, the share of loans that defaulted within
-- m months of issue. A (quarter, m) cell is only reported once every loan in
-- the quarter has been on book for m months, so the curves are never mixed
-- with censored loans.
CREATE OR REPLACE TABLE vintage_by_quarter AS
WITH mob AS (
    SELECT range AS m FROM range(1, 49)
),
loan_mob AS (
    SELECT
        l.issue_quarter,
        mob.m,
        CASE WHEN l.default_date IS NOT NULL
                  AND l.default_date <= CAST(l.issue_date + to_months(CAST(mob.m AS INTEGER)) AS DATE)
             THEN 1 ELSE 0 END AS defaulted_by_m
    FROM loans l
    CROSS JOIN mob
    WHERE l.issue_date >= DATE '2013-01-01'
),
cells AS (
    SELECT issue_quarter, m AS mob, count(*) AS loans, avg(defaulted_by_m) AS cum_default_rate
    FROM loan_mob
    GROUP BY issue_quarter, m
)
SELECT
    issue_quarter,
    mob,
    loans,
    cum_default_rate,
    cum_default_rate - lag(cum_default_rate, 1, 0) OVER (PARTITION BY issue_quarter ORDER BY mob) AS marginal_default_rate
FROM cells
WHERE CAST(issue_quarter + INTERVAL 3 MONTH + to_months(CAST(mob AS INTEGER)) - INTERVAL 1 DAY AS DATE)
      <= (SELECT max(as_of_date) FROM loans)
ORDER BY issue_quarter, mob;

-- By Bondora grade, loans issued in the modelling sample. Here each loan
-- enters cell m only if it has itself been on book m months.
CREATE OR REPLACE TABLE vintage_by_grade AS
WITH mob AS (
    SELECT range AS m FROM range(1, 37)
),
loan_mob AS (
    SELECT
        l.bondora_rating,
        mob.m,
        CASE WHEN l.default_date IS NOT NULL
                  AND l.default_date <= CAST(l.issue_date + to_months(CAST(mob.m AS INTEGER)) AS DATE)
             THEN 1 ELSE 0 END AS defaulted_by_m
    FROM loans l
    CROSS JOIN mob
    WHERE l.issue_date BETWEEN getvariable('sample_start') AND getvariable('valid_end')
      AND l.bondora_rating IS NOT NULL
      AND CAST(l.issue_date + to_months(CAST(mob.m AS INTEGER)) AS DATE) <= l.as_of_date
)
SELECT bondora_rating, m AS mob, count(*) AS loans, avg(defaulted_by_m) AS cum_default_rate
FROM loan_mob
GROUP BY bondora_rating, m
HAVING count(*) >= 200
ORDER BY bondora_rating, mob;
