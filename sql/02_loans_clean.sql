-- 02  Cleaned loans: one row per loan, typed.
--
-- Only four kinds of column survive from raw_loans (see docs/LEAKAGE_AUDIT.md):
--   * application data known at origination      -> candidate model features
--   * the amount actually lent (Amount)           -> exposure for EAD and profit only:
--                                                     it depends on investor funding
--   * Bondora's own grade and price at listing     -> benchmarks, never features
--   * outcome fields                               -> used only to build the label
--                                                     (02/03) and LGD (06)
-- Everything else (payments, balances, current status, recoveries beyond the
-- LGD study, identifiers, free-text location, date of birth) is not selected.
CREATE OR REPLACE TABLE loans AS
WITH typed AS (
    SELECT
        -- keys and dates
        LoanId                                        AS loan_id,
        CAST(ReportAsOfEOD AS DATE)                   AS as_of_date,
        CAST(LoanDate AS DATE)                        AS issue_date,
        CAST(date_trunc('quarter', CAST(LoanDate AS DATE)) AS DATE) AS issue_quarter,

        -- outcome fields (label and LGD only)
        CAST(NULLIF(DefaultDate, '') AS DATE)         AS default_date,
        TRY_CAST(EAD1 AS DOUBLE)                      AS ead_at_default,
        COALESCE(TRY_CAST(PrincipalRecovery AS DOUBLE), 0) AS principal_recovery,

        -- benchmarks: the lender's own risk view at listing
        NULLIF(Rating, '')                            AS bondora_rating,
        TRY_CAST(Interest AS DOUBLE) / 100            AS interest_rate,

        -- loan terms
        TRY_CAST(Amount AS DOUBLE)                    AS amount,
        TRY_CAST(AppliedAmount AS DOUBLE)             AS applied_amount,
        TRY_CAST(LoanDuration AS INTEGER)             AS term_months,
        NULLIF(UseOfLoan, '')                         AS use_of_loan,

        -- applicant
        CASE NewCreditCustomer WHEN 'True' THEN 1 WHEN 'False' THEN 0 END AS new_credit_customer,
        NULLIF(VerificationType, '')                  AS verification_type,
        TRY_CAST(Age AS INTEGER)                      AS age,
        NULLIF(Country, '')                           AS country,
        NULLIF(Education, '')                         AS education,
        NULLIF(EmploymentStatus, '')                  AS employment_status,
        NULLIF(EmploymentDurationCurrentEmployer, '') AS employment_duration,
        NULLIF(WorkExperience, '')                    AS work_experience,
        NULLIF(OccupationArea, '')                    AS occupation_area,
        NULLIF(HomeOwnershipType, '')                 AS home_ownership,
        TRY_CAST(replace(NrOfDependants, 'Plus', '') AS INTEGER) AS dependants,

        -- affordability
        TRY_CAST(IncomeTotal AS DOUBLE)               AS income_total,
        TRY_CAST(IncomeFromPrincipalEmployer AS DOUBLE) AS income_principal_employer,
        TRY_CAST(ExistingLiabilities AS INTEGER)      AS existing_liabilities,
        TRY_CAST(LiabilitiesTotal AS DOUBLE)          AS liabilities_total,
        TRY_CAST(RefinanceLiabilities AS INTEGER)     AS refinance_liabilities,
        TRY_CAST(DebtToIncome AS DOUBLE)              AS debt_to_income_raw,
        TRY_CAST(FreeCash AS DOUBLE)                  AS free_cash_raw,

        -- history with Bondora before this loan
        TRY_CAST(NoOfPreviousLoansBeforeLoan AS INTEGER)   AS prev_loans_count,
        TRY_CAST(AmountOfPreviousLoansBeforeLoan AS DOUBLE) AS prev_loans_amount,
        TRY_CAST(PreviousRepaymentsBeforeLoan AS DOUBLE)    AS prev_repayments,
        TRY_CAST(PreviousEarlyRepaymentsCountBeforeLoan AS INTEGER) AS prev_early_repayments_count,

        -- application process
        TRY_CAST(ApplicationSignedHour AS INTEGER)    AS application_hour,
        TRY_CAST(ApplicationSignedWeekday AS INTEGER) AS application_weekday,
        TRY_CAST(MonthlyPaymentDay AS INTEGER)        AS payment_day,

        -- credit bureau scores: each country has its own bureau and scale
        CASE Country
            WHEN 'EE' THEN NULLIF(CreditScoreEeMini, '')
            WHEN 'FI' THEN NULLIF(CreditScoreFiAsiakasTietoRiskGrade, '')
            WHEN 'ES' THEN COALESCE(NULLIF(CreditScoreEsMicroL, ''), NULLIF(CreditScoreEsEquifaxRisk, ''))
        END                                           AS bureau_score_raw
    FROM raw_loans
)
SELECT
    * EXCLUDE (debt_to_income_raw, free_cash_raw, bureau_score_raw),
    -- From June 2017 Bondora stopped filling DebtToIncome and FreeCash and
    -- writes 0 for both. A zero in both at once is "not collected", not a
    -- borrower with no debts and no spare income, so it becomes NULL.
    CASE WHEN debt_to_income_raw = 0 AND free_cash_raw = 0 THEN NULL ELSE debt_to_income_raw END AS debt_to_income,
    CASE WHEN debt_to_income_raw = 0 AND free_cash_raw = 0 THEN NULL ELSE free_cash_raw END      AS free_cash,
    country || ':' || COALESCE(bureau_score_raw, 'none')                                         AS bureau_score,
    -- AppliedAmount, not Amount: the amount lent depends on how much investors funded,
    -- which is only known after listing and follows Bondora's own grade.
    applied_amount / NULLIF(income_total, 0)                                                     AS applied_to_income
FROM typed;
