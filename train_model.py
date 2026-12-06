import os
import json
import sqlite3
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- 1. LOAD data from the database ----------
conn = sqlite3.connect("data/hospital.db")
df = pd.read_sql("SELECT * FROM vw_admissions", conn)
conn.close()
df = df.sort_values("admit_date")          # oldest first

# ---------- 2. CHOOSE features (only things known at admission) ----------
number_cols = ["age", "chronic_conditions", "severity", "years_experience"]
text_cols = ["gender", "insurance_type", "admission_type", "dept_name"]
X = df[number_cols + text_cols]
y = df["prolonged_stay"]                   # 1 = stay longer than 7 days

# ---------- 3. SPLIT: train on the past, test on the most recent 20% ----------
cut = int(len(df) * 0.8)
X_train, X_test = X.iloc[:cut], X.iloc[cut:]
y_train, y_test = y.iloc[:cut], y.iloc[cut:]
print("Train rows:", len(X_train), "| Test rows:", len(X_test))
print("Share of prolonged stays in test:", round(y_test.mean(), 3))

# ---------- 4. PREPROCESS: scale numbers, one-hot encode text ----------
prep = ColumnTransformer([
    ("numbers", StandardScaler(), number_cols),
    ("text", OneHotEncoder(handle_unknown="ignore"), text_cols),
])

# ---------- 5. TRAIN two models and compare ----------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6,
                                            class_weight="balanced", random_state=42),
}
results = {}
best_name, best_auc, best_pipe = None, 0, None
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]        # probability of a long stay
    pred = (prob >= 0.5).astype(int)
    results[name] = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "roc_auc": round(roc_auc_score(y_test, prob), 3),
    }
    print(name, results[name])
    if results[name]["roc_auc"] > best_auc:
        best_name, best_auc, best_pipe = name, results[name]["roc_auc"], pipe

# ---------- 6. SAVE the best model and its scores ----------
os.makedirs("models", exist_ok=True)               # create the folder if it is missing
joblib.dump(best_pipe, "models/stay_model.joblib")
with open("models/metrics.json", "w") as f:
    json.dump({"best_model": best_name, "results": results}, f, indent=2)
print("Saved best model:", best_name)

# ---------- 7. WHICH FEATURES MATTER? (logistic regression coefficients) ----------
lr = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))])
lr.fit(X_train, y_train)
names = lr.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lr.named_steps["model"].coef_[0], index=names).sort_values(key=abs, ascending=False)
print("\nTop 5 drivers of long stays:")
print(coefs.head(5).round(2))