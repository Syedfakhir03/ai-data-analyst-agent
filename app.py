import os
import pandas as pd
import streamlit as st
from agent import ask

st.set_page_config(page_title="AI Data Analyst", page_icon="📊")
st.title("📊 AI Data Analyst Agent")
st.caption("Ask a business question in plain English. The agent writes SQL, runs it on the store database, and explains the result.")

if not os.getenv("GEMINI_API_KEY"):
    st.error("Set GEMINI_API_KEY first (free key: https://aistudio.google.com/apikey). See the README.")
    st.stop()

examples = [
    "What were the top 3 product categories by revenue in 2025?",
    "Show monthly revenue for 2025.",
    "Which city has the highest average order value?",
    "How much did sales jump on 11.11 compared to a normal day?",
    "Which marketing channel brings customers who spend the most?",
]
choice = st.selectbox("Try an example, or type your own below", [""] + examples)
question = st.text_input("Your question", value=choice)

if st.button("Ask", type="primary") and question:
    with st.spinner("Analysing..."):
        out = ask(question)
    st.subheader("Answer")
    st.write(out["answer"])

    good = [s for s in out["steps"] if "rows" in s["result"]]
    if good:
        last = good[-1]["result"]
        df = pd.DataFrame(last["rows"], columns=last["columns"])
        # Chart only when the result is "label + number", which the prompt asks for.
        if df.shape[1] == 2 and pd.api.types.is_numeric_dtype(df.iloc[:, 1]) and 1 < len(df) <= 60:
            st.bar_chart(df.set_index(df.columns[0]))

    st.subheader(f"How the agent got there ({len(out['steps'])} queries)")
    for i, s in enumerate(out["steps"], 1):
        with st.expander(f"Step {i}"):
            st.code(s["sql"], language="sql")
            if "error" in s["result"]:
                st.warning(s["result"]["error"])
            else:
                st.dataframe(pd.DataFrame(s["result"]["rows"], columns=s["result"]["columns"]))
