"""
Builds employees.csv: your dataset rows plus a fake full_name.

Run:  python make_employees.py
Needs: python -m pip install pandas faker

Put this file in HR_Dashboard next to app.py.
"""
from pathlib import Path

import pandas as pd
from faker import Faker

BASE = Path(__file__).resolve().parent
TEST_CSV = BASE.parent / "test.csv"       # preferred: rows the model never saw
TRAIN_CSV = BASE.parent / "train.csv"     # fallback
SAMPLE_SIZE = 1000                        # rows to use when falling back to train.csv
OUT = BASE / "employees.csv"

fake = Faker()
Faker.seed(42)

if TEST_CSV.exists():
    emp = pd.read_csv(TEST_CSV)
    print(f"Using {TEST_CSV.name}: {len(emp)} rows (unseen by the model)")
elif TRAIN_CSV.exists():
    emp = pd.read_csv(TRAIN_CSV).sample(n=SAMPLE_SIZE, random_state=42)
    print(f"test.csv not found. Using {SAMPLE_SIZE} rows from {TRAIN_CSV.name}.")
    print("Note: the model has seen these rows, so predictions look better than reality.")
else:
    raise SystemExit("Could not find test.csv or train.csv one folder above this script.")

if "id" not in emp.columns:
    raise SystemExit("The dataset has no 'id' column.")

emp = emp.drop_duplicates(subset="id").reset_index(drop=True)

# keep the real outcome (if the file has it) under a name that cannot be mistaken for a feature
if "attrition" in emp.columns:
    emp = emp.rename(columns={"attrition": "actual_attrition"})
    emp["actual_attrition"] = emp["actual_attrition"].astype(str)

emp.insert(1, "full_name", [fake.name() for _ in range(len(emp))])

emp.to_csv(OUT, index=False)
print(f"Saved {len(emp)} employees to {OUT}")
print(emp[["id", "full_name", "department", "job_role"]].head())
