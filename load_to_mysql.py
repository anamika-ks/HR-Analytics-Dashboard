"""
Loads employees.csv into the MySQL 'employees' table.

Run order:
  1. Run schema.sql in MySQL Workbench
  2. python make_employees.py
  3. python load_to_mysql.py

Needs: python -m pip install pandas sqlalchemy pymysql cryptography
"""
from getpass import getpass
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

BASE = Path(__file__).resolve().parent
CSV = BASE / "employees.csv"

HOST = "localhost"
PORT = 3306
USER = "root"
DATABASE = "hr_attrition"

# columns declared INT in schema.sql
INT_COLS = ["id", "age", "job_level", "stock_option_level", "num_prior_companies"]

if not CSV.exists():
    raise SystemExit("employees.csv not found. Run make_employees.py first.")

emp = pd.read_csv(CSV)

# ---- check the data fits the schema before loading ----
problems = []
for col in INT_COLS:
    if col in emp.columns:
        s = pd.to_numeric(emp[col], errors="coerce").dropna()
        if not (s % 1 == 0).all():
            problems.append(f"{col} has decimal values but the table column is INT. "
                            f"Change it to DECIMAL(6,2) in schema.sql.")
if emp["id"].duplicated().any():
    problems.append("Duplicate ids found. id must be unique.")
if emp["full_name"].isna().any():
    problems.append("Some rows have no full_name.")
if problems:
    print("Fix these first:")
    for p in problems:
        print(" -", p)
    raise SystemExit(1)

password = getpass(f"MySQL password for {USER}@{HOST}: ")
url = URL.create(
    drivername="mysql+pymysql",
    username=USER,
    password=password,
    host=HOST,
    port=PORT,
    database=DATABASE,
)
engine = create_engine(url)

# delete and reload in one transaction, so a failed load keeps the old data
with engine.begin() as conn:
    # predictions first because of the foreign key
    conn.execute(text("DELETE FROM predictions"))
    conn.execute(text("DELETE FROM employees"))
    emp.to_sql("employees", conn, if_exists="append", index=False, chunksize=500)

with engine.connect() as conn:
    n = conn.execute(text("SELECT COUNT(*) FROM employees")).scalar()

print(f"Loaded {len(emp)} rows. The employees table now has {n} rows.")
print("Check in Workbench:  SELECT * FROM employees LIMIT 10;")