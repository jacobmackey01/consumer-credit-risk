-- 05  Portfolio summary: volume, mix and 12-month bad rate.

-- Volume and mix by issue year. Mix shares use a window over the year.
CREATE OR REPLACE TABLE portfolio_by_year AS
WITH by_year_grade AS (
    SELECT
        year(l.issue_date)              AS issue_year,
        COALESCE(l.bondora_rating, 'unrated') AS bondora_rating,
        count(*)                        AS loans,
        sum(l.amount)                   AS volume_eur,
        avg(l.interest_rate)            AS avg_rate,
        avg(o.bad_12m)                  AS bad_rate_12m,      -- NULLs (censored) are ignored
        count(o.bad_12m)                AS eligible_loans
    FROM loans l
    JOIN loan_outcomes o USING (loan_id)
    GROUP BY ALL
)
SELECT
    *,
    volume_eur / sum(volume_eur) OVER (PARTITION BY issue_year) AS volume_share_in_year
FROM by_year_grade
ORDER BY issue_year, bondora_rating;

-- Bad rate by segment on the modelling sample, one pass with GROUPING SETS.
CREATE OR REPLACE TABLE portfolio_by_segment AS
SELECT
    CASE
        WHEN grouping(bondora_rating) = 0 THEN 'grade'
        WHEN grouping(term_bucket) = 0    THEN 'term'
        WHEN grouping(purpose) = 0        THEN 'purpose'
        WHEN grouping(country) = 0        THEN 'country'
        ELSE 'total'
    END                                            AS dimension,
    COALESCE(bondora_rating, term_bucket, purpose, country, 'all') AS segment,
    count(*)                                       AS loans,
    sum(amount)                                    AS volume_eur,
    avg(bad_12m)                                   AS bad_rate_12m,
    avg(interest_rate)                             AS avg_rate
FROM (
    SELECT
        * REPLACE (COALESCE(bondora_rating, 'unrated') AS bondora_rating),
        CASE WHEN term_months <= 12 THEN '<=12m'
             WHEN term_months <= 24 THEN '13-24m'
             WHEN term_months <= 36 THEN '25-36m'
             ELSE '37-60m' END                     AS term_bucket,
        CASE use_of_loan
            WHEN '0' THEN 'loan consolidation' WHEN '1' THEN 'real estate'
            WHEN '2' THEN 'home improvement'   WHEN '3' THEN 'business'
            WHEN '4' THEN 'education'          WHEN '5' THEN 'travel'
            WHEN '6' THEN 'vehicle'            WHEN '7' THEN 'other'
            WHEN '8' THEN 'health'             ELSE 'not stated'
        END                                        AS purpose
    FROM model_sample
)
GROUP BY GROUPING SETS ((bondora_rating), (term_bucket), (purpose), (country), ())
ORDER BY dimension, bad_rate_12m;

-- Sample sizes and bad rates per split and quarter.
CREATE OR REPLACE TABLE sample_by_quarter AS
SELECT issue_quarter, split, count(*) AS loans, avg(bad_12m) AS bad_rate_12m, avg(interest_rate) AS avg_rate
FROM loans JOIN loan_outcomes USING (loan_id)
GROUP BY ALL
ORDER BY issue_quarter;
