-- 01  Raw layer: Bondora LoanData exactly as published, every column as text.
-- Typing happens in 02 so that a bad value fails loudly in one place.
-- {raw_csv} is substituted by db.py with the path of the extracted CSV.
CREATE OR REPLACE TABLE raw_loans AS
SELECT *
FROM read_csv('{raw_csv}',
              all_varchar = true, header = true,
              delim = ',', quote = '"', escape = '"',
              strict_mode = false);
