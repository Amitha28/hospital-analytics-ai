import json
import re
import sqlite3
import time
import pandas as pd
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings

DB = "data/hospital.db"
MODEL = "qwen2.5-coder:1.5b"        # small and fast. If answers look wrong, use "llama3.2:3b"

llm = ChatOllama(model=MODEL, temperature=0, num_predict=120, num_ctx=1536, keep_alive="30m")
embeddings = OllamaEmbeddings(model="nomic-embed-text", keep_alive=1800)


# ---------- 1. DATABASE helper (read-only, SELECT only) ----------
def run_sql(sql):
    sql = sql.strip().rstrip(";")
    banned = r"\b(insert|update|delete|drop|alter|create|replace|attach|pragma)\b"
    if not sql.lower().startswith(("select", "with")) or re.search(banned, sql, re.I) or ";" in sql:
        raise ValueError("Only a single SELECT query is allowed")
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)    # read-only connection
    try:
        return pd.read_sql(sql, conn).head(50)
    finally:
        conn.close()


# ---------- 2. KNOWLEDGE ----------
NOTES = [
    "The main table is vw_admissions. It has one row per hospital admission.",
    "los_days is the length of stay in days (discharge date minus admit date).",
    "prolonged_stay is 1 when los_days is more than 7 days, otherwise 0.",
    "severity runs from 1 (mild) to 4 (critical).",
    "admission_type is Emergency, Elective or Urgent.",
    "total_amount is the bill in dollars. payment_status is Paid, Pending or Overdue.",
    "admit_date is text like 2024-03-15. Use strftime('%Y-%m', admit_date) to group by month.",
    "The ML model predicts prolonged_stay using age, chronic conditions, severity, doctor "
    "experience, gender, insurance, admission type and department. It uses only information "
    "known at admission, so billing is not used.",
]

# ---------- QUICK ANSWERS: common questions run a ready-made query (no LLM, instant) ----------
# each entry: (words that must all appear in the question, the SQL to run). Specific ones first.
QUICK = [
    (("over 65",), "SELECT COUNT(*) AS admissions_over_65 FROM vw_admissions WHERE age > 65"),
    (("average", "stay", "emergency"), "SELECT ROUND(AVG(los_days),1) AS avg_los_emergency FROM vw_admissions WHERE admission_type = 'Emergency'"),
    (("how many", "emergency"), "SELECT COUNT(*) AS emergency_admissions FROM vw_admissions WHERE admission_type = 'Emergency'"),
    (("how many", "admissions"), "SELECT COUNT(*) AS total_admissions FROM vw_admissions"),
    (("how many", "patients"), "SELECT COUNT(DISTINCT patient_id) AS patients_admitted FROM admissions"),
    (("longest", "stay", "department"), "SELECT dept_name, ROUND(AVG(los_days),1) AS avg_los FROM vw_admissions GROUP BY dept_name ORDER BY avg_los DESC LIMIT 1"),
    (("average", "stay", "department"), "SELECT dept_name, ROUND(AVG(los_days),1) AS avg_los FROM vw_admissions GROUP BY dept_name ORDER BY avg_los DESC"),
    (("prolonged", "department"), "SELECT dept_name, ROUND(100.0*AVG(prolonged_stay),1) AS prolonged_pct FROM vw_admissions GROUP BY dept_name ORDER BY prolonged_pct DESC"),
    (("prolonged", "severity"), "SELECT severity, ROUND(100.0*AVG(prolonged_stay),1) AS prolonged_pct FROM vw_admissions GROUP BY severity"),
    (("admissions", "severity"), "SELECT severity, COUNT(*) AS admissions FROM vw_admissions GROUP BY severity"),
    (("age", "gender"), "SELECT gender, ROUND(AVG(age),1) AS avg_age FROM vw_admissions GROUP BY gender"),
    (("revenue", "department"), "SELECT dept_name, ROUND(SUM(total_amount)) AS revenue FROM vw_admissions GROUP BY dept_name ORDER BY revenue DESC"),
    (("bill", "department"), "SELECT dept_name, ROUND(AVG(total_amount)) AS avg_bill FROM vw_admissions GROUP BY dept_name ORDER BY avg_bill DESC"),
    (("month", "admissions"), "SELECT strftime('%Y-%m', admit_date) AS month, COUNT(*) AS admissions FROM vw_admissions GROUP BY month ORDER BY month"),
    (("doctor", "most"), "SELECT doctor_name, COUNT(*) AS admissions FROM vw_admissions GROUP BY doctor_name ORDER BY admissions DESC LIMIT 5"),
    (("insurance",), "SELECT insurance_type, COUNT(*) AS admissions, ROUND(AVG(total_amount)) AS avg_bill FROM vw_admissions GROUP BY insurance_type ORDER BY admissions DESC"),
    (("payment",), "SELECT payment_status, COUNT(*) AS bills, ROUND(SUM(total_amount)) AS amount FROM vw_admissions GROUP BY payment_status"),
]

conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
COLUMNS = [r[1] for r in conn.execute("PRAGMA table_info(vw_admissions)")]
conn.close()

_store = None          # the RAG search index is built only when first needed


def get_store():
    global _store
    if _store is None:
        print("(building the RAG search index - only happens once)")
        texts = list(NOTES)
        conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        dept = pd.read_sql("""SELECT dept_name, COUNT(*) AS n, ROUND(AVG(los_days),1) AS avg_los,
                              ROUND(100.0*AVG(prolonged_stay),1) AS pct FROM vw_admissions
                              GROUP BY dept_name""", conn)
        conn.close()
        for r in dept.itertuples():
            texts.append(f"{r.dept_name}: {r.n} admissions, average stay {r.avg_los} days, "
                         f"{r.pct}% were prolonged stays.")
        try:
            m = json.load(open("models/metrics.json"))
            best = m["results"][m["best_model"]]
            texts.append(f"The best ML model is {m['best_model']} with ROC-AUC {best['roc_auc']} "
                         f"and recall {best['recall']}.")
        except FileNotFoundError:
            pass
        _store = InMemoryVectorStore(embeddings)
        _store.add_documents([Document(page_content=t) for t in texts])
    return _store


def format_answer(df):
    """Turn a query result into a short answer using Python (no LLM = fast and exact)."""
    if len(df) == 0:
        return "The query returned no rows."
    if len(df) == 1:
        return "Result: " + ", ".join(f"{c} = {df.iloc[0][c]}" for c in df.columns)
    return "Here is the result (see the table)."


# ---------- 3. THE AGENT ----------
def ask(question):
    q = question.lower()

    # step 1: common question? run its ready-made query - no LLM at all
    for words, quick_sql in QUICK:
        if all(w in q for w in words):
            df = run_sql(quick_sql)
            return format_answer(df), quick_sql, df

    # step 2: explanation question? use RAG (search the notes, then answer from them)
    info_words = ("mean", "define", "definition", "explain", "how does", "what does",
                  "model", "accuracy", "roc")
    if any(w in q for w in info_words):
        context = "\n".join(d.page_content for d in get_store().similarity_search(question, k=3))
        answer = llm.invoke(f"Answer in 1-2 sentences using only this context.\nContext:\n{context}\n"
                            f"Question: {question}\nAnswer:").content
        return answer, None, None

    # step 3: anything else -> ONE model call writes the SQL; retry once if it fails
    error_note = ""
    sql = None
    for attempt in range(2):
        raw = llm.invoke(
            f"SQLite table vw_admissions({', '.join(COLUMNS)}).\n"
            "prolonged_stay is 1 or 0. los_days is length of stay. Dates are text YYYY-MM-DD.\n"
            "Rules: 'average' = AVG() with GROUP BY. 'how many' = COUNT(*).\n"
            "Q: Which department has the highest average bill?\n"
            "SQL: SELECT dept_name, AVG(total_amount) AS avg_bill FROM vw_admissions "
            "GROUP BY dept_name ORDER BY avg_bill DESC LIMIT 1\n"
            "Q: How many patients are over 70?\n"
            "SQL: SELECT COUNT(*) FROM vw_admissions WHERE age > 70\n"
            "Output only one SELECT query.\n"
            f"{error_note}Q: {question}\nSQL:").content
        match = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.S | re.I)    # remove ``` fences
        sql = (match.group(1) if match else raw).strip()
        try:
            df = run_sql(sql)
            return format_answer(df), sql, df
        except Exception as e:
            error_note = f"Your last query failed: {e}\nLast query: {sql}\nFix it.\n"
    return "Sorry, I could not write a valid query for that. Try rephrasing.", sql, None


# ---------- 4. TEST in the terminal: python3 chatbot.py ----------
if __name__ == "__main__":
    print("Ready. Common questions are instant; others load the model on first use.")
    while True:
        q = input("\nAsk a question (or type quit): ")
        if q.lower() == "quit":
            break
        start = time.time()
        answer, sql, df = ask(q)
        print("\nSQL:", sql)
        print("Answer:", answer)
        if df is not None and len(df) > 1:
            print(df.to_string(index=False))
        print(f"({time.time() - start:.1f} sec)")