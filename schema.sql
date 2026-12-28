-- =====================================================
-- HR Attrition database schema (MySQL 8.0+)
-- Run this whole file in MySQL Workbench:
--   File > Open SQL Script > schema.sql > click the lightning bolt
-- WARNING: it drops and recreates the tables below.
-- =====================================================

CREATE DATABASE IF NOT EXISTS hr_attrition
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE hr_attrition;

DROP VIEW  IF EXISTS v_latest_predictions;
DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS employees;

-- -----------------------------------------------------
-- 1. employees
--    One row per employee. The feature columns match the
--    columns the model was trained on. full_name is only a
--    lookup key and is never given to the model.
-- -----------------------------------------------------
CREATE TABLE employees (
    id                              INT            NOT NULL,
    full_name                       VARCHAR(100)   NOT NULL,

    -- numeric features
    age                             INT,
    job_level                       INT,
    monthly_income                  DECIMAL(12,2),
    stock_option_level              INT,
    salary_hike_pct                 DECIMAL(6,2),
    years_at_company                DECIMAL(6,2),
    total_working_years             DECIMAL(6,2),
    years_since_promotion           DECIMAL(6,2),
    num_prior_companies             INT,
    commute_minutes                 DECIMAL(8,2),
    overtime_hours_per_week         DECIMAL(8,2),
    business_travel_days_per_year   DECIMAL(8,2),
    training_hours                  DECIMAL(8,2),
    manager_support_score           DECIMAL(6,2),
    burnout_score                   DECIMAL(6,2),
    engagement_score                DECIMAL(6,2),
    work_life_balance_score         DECIMAL(6,2),
    performance_rating              DECIMAL(6,2),
    last_review_score               DECIMAL(6,2),
    perceived_ai_job_risk           DECIMAL(6,2),

    -- categorical features
    gender                          VARCHAR(30),
    marital_status                  VARCHAR(30),
    education_level                 VARCHAR(50),
    department                      VARCHAR(60),
    job_role                        VARCHAR(80),
    work_mode                       VARCHAR(30),
    uses_ai_tools_at_work           VARCHAR(10),

    -- real outcome, when known (NULL otherwise). Never a model input.
    actual_attrition                VARCHAR(10)    NULL,

    PRIMARY KEY (id),
    INDEX idx_employees_name       (full_name),
    INDEX idx_employees_department (department)
) ENGINE=InnoDB;

-- -----------------------------------------------------
-- 2. predictions
--    One row each time the app scores an employee, so HR
--    keeps a history. predicted_label is computed by MySQL
--    from the probability, so the app only inserts
--    employee_id and leave_probability.
-- -----------------------------------------------------
CREATE TABLE predictions (
    prediction_id      INT            NOT NULL AUTO_INCREMENT,
    employee_id        INT            NOT NULL,
    leave_probability  DECIMAL(5,4)   NOT NULL,
    predicted_label    VARCHAR(5)
        GENERATED ALWAYS AS (IF(leave_probability >= 0.5, 'Leave', 'Stay')) STORED,
    model_version      VARCHAR(40)    NOT NULL DEFAULT 'logistic_model_v1',
    predicted_at       TIMESTAMP      NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (prediction_id),
    INDEX idx_predictions_employee (employee_id, predicted_at),
    CONSTRAINT fk_predictions_employee
        FOREIGN KEY (employee_id) REFERENCES employees (id)
        ON DELETE CASCADE,
    CONSTRAINT chk_probability
        CHECK (leave_probability BETWEEN 0 AND 1)
) ENGINE=InnoDB;

-- -----------------------------------------------------
-- 3. v_latest_predictions
--    Most recent prediction for each employee, with name.
-- -----------------------------------------------------
CREATE VIEW v_latest_predictions AS
SELECT  e.id,
        e.full_name,
        e.department,
        e.job_role,
        p.leave_probability,
        p.predicted_label,
        p.predicted_at
FROM employees e
JOIN predictions p
      ON p.employee_id = e.id
JOIN (SELECT employee_id, MAX(prediction_id) AS last_id
      FROM predictions
      GROUP BY employee_id) latest
      ON latest.last_id = p.prediction_id;