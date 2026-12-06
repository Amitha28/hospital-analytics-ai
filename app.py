import json
import sqlite3
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hospital Analytics", page_icon="🏥", layout="wide")
st.title("🏥 Hospital Analytics & Stay Risk Prediction")


# ---------- load data and model once (cache = do not reload on every click) ----------
@st.cache_data
def load_data():
    conn = sqlite3.connect("data/hospital.db")
    df = pd.read_sql("SELECT * FROM vw_admissions", conn, parse_dates=["admit_date"])
    conn.close()
    return df


@st.cache_resource
def load_model():
    return joblib.load("models/stay_model.joblib")


df = load_data()

# ---------- sidebar filter ----------
all_depts = sorted(df["dept_name"].unique())
chosen = st.sidebar.multiselect("Department", all_depts, default=all_depts)
data = df[df["dept_name"].isin(chosen)]

tab1, tab2, tab3 = st.tabs(["📊 Analytics", "🔮 Risk Prediction", "💬 Chatbot"])

# =====================================================================
# TAB 1: ANALYTICS
# =====================================================================
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Admissions", f"{len(data):,}")
    c2.metric("Average stay", f"{data['los_days'].mean():.1f} days")
    c3.metric("Prolonged stays (>7 days)", f"{100 * data['prolonged_stay'].mean():.1f}%")
    c4.metric("Total billed", f"${data['total_amount'].sum() / 1e6:.2f}M")

    left, right = st.columns(2)
    with left:
        st.subheader("Admissions per month")
        st.line_chart(data.groupby(data["admit_date"].dt.strftime("%Y-%m")).size())
    with right:
        st.subheader("Average stay by department (days)")
        st.bar_chart(data.groupby("dept_name")["los_days"].mean())

    left, right = st.columns(2)
    with left:
        st.subheader("Prolonged-stay rate by severity (%)")
        st.bar_chart(data.groupby("severity")["prolonged_stay"].mean() * 100)
    with right:
        st.subheader("Revenue by department ($)")
        st.bar_chart(data.groupby("dept_name")["total_amount"].sum())

    st.subheader("Doctor summary")
    doctors = data.groupby("doctor_name").agg(
        admissions=("admission_id", "count"),
        avg_stay=("los_days", "mean"),
        prolonged_rate=("prolonged_stay", "mean"),
    ).round(2).sort_values("admissions", ascending=False)
    st.dataframe(doctors)

# =====================================================================
# TAB 2: RISK PREDICTION
# =====================================================================
with tab2:
    st.subheader("Model performance")
    try:
        info = json.load(open("models/metrics.json"))
        st.write(f"Best model: **{info['best_model']}**  (tested on the most recent 20% of admissions)")
        st.dataframe(pd.DataFrame(info["results"]).T)
    except FileNotFoundError:
        st.warning("No metrics found. Run: python3 train_model.py")

    st.subheader("Predict a new admission")
    with st.form("predict_form"):
        a, b, c = st.columns(3)
        age = a.number_input("Age", 0, 110, 70)
        gender = a.selectbox("Gender", ["Male", "Female"])
        insurance = a.selectbox("Insurance", ["Private", "Medicare", "Medicaid", "Self-Pay", "Unknown"])
        chronic = b.slider("Chronic conditions", 0, 4, 2)
        severity = b.slider("Severity (1 mild - 4 critical)", 1, 4, 3)
        adm_type = b.selectbox("Admission type", ["Emergency", "Elective", "Urgent"])
        dept = c.selectbox("Department", all_depts)
        experience = c.slider("Doctor experience (years)", 1, 35, 10)
        submitted = st.form_submit_button("Predict")

    if submitted:
        new_patient = pd.DataFrame([{
            "age": age, "chronic_conditions": chronic, "severity": severity,
            "years_experience": experience, "gender": gender, "insurance_type": insurance,
            "admission_type": adm_type, "dept_name": dept,
        }])
        probability = load_model().predict_proba(new_patient)[0, 1]
        st.metric("Chance of a stay longer than 7 days", f"{probability:.0%}")
        st.progress(float(probability))
        if probability >= 0.5:
            st.error("High risk: consider early discharge planning.")
        else:
            st.success("Lower risk based on admission-time information.")

# =====================================================================
# TAB 3: CHATBOT
# =====================================================================
with tab3:
    st.write("Ask about the data, e.g. *Which department has the longest average stay?* "
             "or *What does prolonged_stay mean?*")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for m in st.session_state.messages:                      # show earlier messages
        with st.chat_message(m["role"]):
            st.write(m["text"])
            if m.get("sql"):
                st.code(m["sql"], language="sql")
            if m.get("table") is not None:
                st.dataframe(m["table"])

    question = st.chat_input("Ask a question about the hospital data...")
    if question:
        st.session_state.messages.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                from chatbot import ask                      # loaded only when the chatbot is used
                with st.spinner("Thinking..."):
                    answer, sql, table = ask(question)
                st.write(answer)
                if sql:
                    st.code(sql, language="sql")
                if table is not None and len(table) > 1:
                    st.dataframe(table)
                st.session_state.messages.append(
                    {"role": "assistant", "text": answer, "sql": sql,
                     "table": table if table is not None and len(table) > 1 else None})
            except Exception as e:
                st.error(f"Chatbot error: {e}. Is Ollama running? Try: ollama list")