import os
import sqlite3
import pandas as pd

DB = "data/hospital.db"

# ---------- EXTRACT: read the raw CSV files ----------
departments = pd.read_csv("data/raw/departments.csv")
doctors     = pd.read_csv("data/raw/doctors.csv")
patients    = pd.read_csv("data/raw/patients.csv")
admissions  = pd.read_csv("data/raw/admissions.csv", parse_dates=["admit_date", "discharge_date"])
billing     = pd.read_csv("data/raw/billing.csv")
print("Read admissions:", len(admissions))

# ---------- TRANSFORM: clean the data ----------
# 1. remove duplicate admissions
admissions = admissions.drop_duplicates(subset="admission_id")

# 2. fill missing insurance with "Unknown"
patients["insurance_type"] = patients["insurance_type"].fillna("Unknown")

# 3. remove rows where discharge is before admit
bad_dates = admissions["discharge_date"] < admissions["admit_date"]
print("Removed rows with bad dates:", bad_dates.sum())
admissions = admissions[~bad_dates]

# 4. create new columns: length of stay and the target we will predict
admissions["los_days"] = (admissions["discharge_date"] - admissions["admit_date"]).dt.days
admissions["prolonged_stay"] = (admissions["los_days"] > 7).astype(int)

# 5. dates as text (SQLite stores dates as text)
admissions["admit_date"] = admissions["admit_date"].dt.strftime("%Y-%m-%d")
admissions["discharge_date"] = admissions["discharge_date"].dt.strftime("%Y-%m-%d")

# 6. keep only bills that belong to a valid admission
billing = billing[billing["admission_id"].isin(admissions["admission_id"])]
print("Clean admissions:", len(admissions))

# ---------- LOAD: build the database and insert the data ----------
if os.path.exists(DB):
    os.remove(DB)                                  # start fresh each run

conn = sqlite3.connect(DB)
conn.execute("PRAGMA foreign_keys = ON")           # make SQLite enforce foreign keys
conn.executescript(open("database.sql").read())    # create tables + view

# parent tables first, child tables after (foreign keys need parents to exist)
departments.to_sql("departments", conn, if_exists="append", index=False)
doctors.to_sql("doctors", conn, if_exists="append", index=False)
patients.to_sql("patients", conn, if_exists="append", index=False)
admissions.to_sql("admissions", conn, if_exists="append", index=False)
billing.to_sql("billing", conn, if_exists="append", index=False)
conn.commit()

# ---------- CHECK: count the rows ----------
for table in ["departments", "doctors", "patients", "admissions", "billing"]:
    n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    print(f"{table:12s} {n} rows")
conn.close()
