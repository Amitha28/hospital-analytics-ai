import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)                      # same random numbers every run
Path("data/raw").mkdir(parents=True, exist_ok=True)

# 1. DEPARTMENTS (5 rows)
departments = pd.DataFrame({
    "dept_id": [1, 2, 3, 4, 5],
    "dept_name": ["Cardiology", "Orthopedics", "Neurology", "Pediatrics", "General Medicine"],
    "cost_per_day": [1800, 1500, 2200, 900, 800],
})

# 2. DOCTORS (5 per department = 25 rows)
doctors = pd.DataFrame({
    "doctor_id": range(1, 26),
    "doctor_name": [f"Dr. {i}" for i in range(1, 26)],
    "dept_id": np.repeat([1, 2, 3, 4, 5], 5),
    "years_experience": np.random.randint(1, 35, 25),
})

# 3. PATIENTS (1000 rows)
n_patients = 1000
patients = pd.DataFrame({
    "patient_id": [f"P{i:04d}" for i in range(1, n_patients + 1)],
    "age": np.random.randint(1, 90, n_patients),
    "gender": np.random.choice(["Male", "Female"], n_patients),
    "insurance_type": np.random.choice(["Private", "Medicare", "Medicaid", "Self-Pay"], n_patients),
    "chronic_conditions": np.random.randint(0, 5, n_patients),
})

# 4. ADMISSIONS (3000 rows)
n_adm = 3000
adm = pd.DataFrame({
    "admission_id": [f"A{i:05d}" for i in range(1, n_adm + 1)],
    "patient_id": np.random.choice(patients.patient_id, n_adm),
    "dept_id": np.random.choice(departments.dept_id, n_adm),
    "admit_date": pd.to_datetime("2024-01-01") + pd.to_timedelta(np.random.randint(0, 365, n_adm), unit="D"),
    "admission_type": np.random.choice(["Emergency", "Elective", "Urgent"], n_adm),
    "severity": np.random.randint(1, 5, n_adm),          # 1 = mild ... 4 = critical
})
# pick a doctor from the same department
adm["doctor_id"] = adm.dept_id.apply(lambda d: np.random.choice(doctors[doctors.dept_id == d].doctor_id))

# length of stay = a formula + random noise (this is the pattern the model will learn)
info = adm.merge(patients[["patient_id", "age", "chronic_conditions"]], on="patient_id")
los = (1 + info.severity * 1.0 + info.chronic_conditions * 0.5
              + (info.age > 65) * 2 + (info.admission_type == "Emergency") * 1.5 + (info.dept_id - 3) * 0.4
       + np.random.normal(0, 1.5, n_adm))
adm["los_days"] = los.round().clip(lower=1).astype(int)
adm["discharge_date"] = adm.admit_date + pd.to_timedelta(adm.los_days, unit="D")
adm = adm.drop(columns="los_days")                       # raw data does not contain LOS; ETL calculates it

# 5. BILLING (1 bill per admission)
days = (adm.discharge_date - adm.admit_date).dt.days
cost = adm.dept_id.map(departments.set_index("dept_id").cost_per_day)
billing = pd.DataFrame({
    "bill_id": [f"B{i:05d}" for i in range(1, n_adm + 1)],
    "admission_id": adm.admission_id,
    "total_amount": days * cost,
    "payment_status": np.random.choice(["Paid", "Pending", "Overdue"], n_adm, p=[0.7, 0.2, 0.1]),
})

# 6. ADD A LITTLE MESS (so the ETL has something to clean)
adm = pd.concat([adm, adm.sample(30, random_state=1)])           # 30 duplicate rows
patients.loc[patients.sample(40, random_state=2).index, "insurance_type"] = None   # 40 missing values

# 7. SAVE
departments.to_csv("data/raw/departments.csv", index=False)
doctors.to_csv("data/raw/doctors.csv", index=False)
patients.to_csv("data/raw/patients.csv", index=False)
adm.to_csv("data/raw/admissions.csv", index=False)
billing.to_csv("data/raw/billing.csv", index=False)
print("Created:", len(patients), "patients,", len(adm), "admission rows,", len(billing), "bills")