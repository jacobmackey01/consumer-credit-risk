-- 03  Default definition, eligibility window and the chronological split.
--
-- Default ("bad"): Bondora records a DefaultDate when a loan enters default
--   (Bondora's published rule: 60+ days past due). A loan is bad if that date
--   falls on or before issue_date + 12 months.
-- Eligibility: only loans whose whole 12-month window lies before the snapshot
--   date. A loan issued 5 months before the snapshot has had 5 months to
--   default; counting it as "good" would understate risk in the latest
--   vintages (right-censoring). Ineligible loans get bad_12m = NULL.
-- Split by issue date (variables set by db.py from config.py):
--   train      sample_start .. train_end
--   valid      train_end    .. valid_end
--   oot        valid_end    .. last eligible issue date
CREATE OR REPLACE TABLE loan_outcomes AS
WITH windows AS (
    SELECT
        loan_id,
        issue_date,
        as_of_date,
        default_date,
        CAST(issue_date + to_months(getvariable('horizon_months')) AS DATE) AS horizon_end
    FROM loans
)
SELECT
    loan_id,
    horizon_end,
    horizon_end <= as_of_date                                   AS eligible,
    CASE
        WHEN horizon_end > as_of_date THEN NULL                 -- window not complete
        WHEN default_date IS NOT NULL AND default_date <= horizon_end THEN 1
        ELSE 0
    END                                                         AS bad_12m,
    CASE
        WHEN horizon_end > as_of_date THEN 'censored'
        WHEN issue_date < getvariable('sample_start') THEN 'pre_sample'
        WHEN issue_date <= getvariable('train_end') THEN 'train'
        WHEN issue_date <= getvariable('valid_end') THEN 'valid'
        ELSE 'oot'
    END                                                         AS split
FROM windows;

CREATE OR REPLACE VIEW model_sample AS
SELECT l.*, o.horizon_end, o.bad_12m, o.split
FROM loans l
JOIN loan_outcomes o USING (loan_id)
WHERE o.split IN ('train', 'valid', 'oot');
