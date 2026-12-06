-- Database design for the hospital project

CREATE TABLE departments (
    dept_id      INTEGER PRIMARY KEY,
    dept_name    TEXT NOT NULL,
    cost_per_day REAL
);

CREATE TABLE doctors (
    doctor_id        INTEGER PRIMARY KEY,
    doctor_name      TEXT NOT NULL,
    dept_id          INTEGER NOT NULL,
    years_experience INTEGER,
    FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
);

CREATE TABLE patients (
    patient_id         TEXT PRIMARY KEY,
    age                INTEGER,
    gender             TEXT,
    insurance_type     TEXT,
    chronic_conditions INTEGER
);

CREATE TABLE admissions (
    admission_id   TEXT PRIMARY KEY,
    patient_id     TEXT NOT NULL,
    doctor_id      INTEGER NOT NULL,
    dept_id        INTEGER NOT NULL,
    admit_date     TEXT NOT NULL,
    discharge_date TEXT NOT NULL,
    admission_type TEXT,
    severity       INTEGER,
    los_days       INTEGER,
    prolonged_stay INTEGER,
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id),
    FOREIGN KEY (doctor_id)  REFERENCES doctors(doctor_id),
    FOREIGN KEY (dept_id)    REFERENCES departments(dept_id)
);

CREATE TABLE billing (
    bill_id        TEXT PRIMARY KEY,
    admission_id   TEXT NOT NULL,
    total_amount   REAL,
    payment_status TEXT,
    FOREIGN KEY (admission_id) REFERENCES admissions(admission_id)
);

-- One flat table that the ML model, dashboard and chatbot all read from
CREATE VIEW vw_admissions AS
SELECT a.admission_id, a.admit_date, a.admission_type, a.severity,
       a.los_days, a.prolonged_stay,
       d.dept_name,
       doc.doctor_name, doc.years_experience,
       p.age, p.gender, p.insurance_type, p.chronic_conditions,
       b.total_amount, b.payment_status
FROM admissions a
JOIN departments d  ON a.dept_id = d.dept_id
JOIN doctors doc    ON a.doctor_id = doc.doctor_id
JOIN patients p     ON a.patient_id = p.patient_id
LEFT JOIN billing b ON a.admission_id = b.admission_id;