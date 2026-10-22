-- 06  Loss given default and exposure at default from Bondora's recoveries.
--
-- Recovery rate = principal recovered / exposure at default (EAD1: principal
-- outstanding at default). Recoveries keep arriving for years, so the curve
-- is shown by months since default and LGD is measured only on workouts at
-- least getvariable('lgd_min_months') old. Not discounted and gross of
-- collection costs.
CREATE OR REPLACE TABLE recovery_curve AS
WITH defaults AS (
    SELECT
        datediff('month', default_date, as_of_date) AS months_since_default,
        ead_at_default,
        principal_recovery
    FROM loans
    WHERE default_date IS NOT NULL
      AND issue_date >= DATE '2013-01-01'
      AND ead_at_default > 0
)
SELECT
    least(months_since_default // 6 * 6, 48)   AS months_since_default_bucket,
    count(*)                                   AS defaults,
    sum(principal_recovery) / sum(ead_at_default) AS recovery_rate
FROM defaults
GROUP BY ALL
ORDER BY 1;

CREATE OR REPLACE TABLE lgd_estimate AS
WITH mature AS (
    SELECT ead_at_default, principal_recovery
    FROM loans
    WHERE default_date IS NOT NULL
      AND issue_date >= DATE '2013-01-01'
      AND ead_at_default > 0
      AND datediff('month', default_date, as_of_date) >= getvariable('lgd_min_months')
),
ead AS (
    -- exposure at default as a share of the amount lent, for 12-month defaults
    SELECT sum(l.ead_at_default) / sum(l.amount) AS ead_factor, count(*) AS n
    FROM model_sample l
    WHERE l.bad_12m = 1 AND l.split IN ('train', 'valid') AND l.ead_at_default > 0
)
SELECT
    (SELECT count(*) FROM mature)                                             AS mature_defaults,
    1 - (SELECT sum(principal_recovery) / sum(ead_at_default) FROM mature)    AS lgd,
    (SELECT ead_factor FROM ead)                                              AS ead_factor,
    (SELECT n FROM ead)                                                       AS ead_defaults;
