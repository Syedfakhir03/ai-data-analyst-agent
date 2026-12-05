import os
import altair as alt
import pandas as pd
import streamlit as st
from agent import DB_PATH, ask, run_sql

st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")
st.title("📊 AI Data Analyst Agent")
st.caption("Ask a business question in plain English. The agent writes SQL, runs it on the store database, fixes its own mistakes and explains the result.")

EXAMPLES = [
    "What were the top 3 product categories by revenue in 2025?",
    "Show monthly revenue for 2025.",
    "Which city has the highest average order value?",
    "How much did sales jump on 11.11 compared to a normal day?",
    "Which marketing channel brings customers who spend the most?",
    "Which payment method has the highest cancellation rate?",
]

with st.sidebar:
    st.header("💡 Try a question")
    for q in EXAMPLES:
        if st.button(q, width="stretch"):
            st.session_state.pending = q
    st.divider()
    st.header("🗄️ Database")
    for table in ["customers", "products", "orders", "order_items"]:
        st.write(f"`{table}`: {run_sql(f'SELECT COUNT(*) FROM {table}')['rows'][0][0]:,} rows")
    st.caption(f"Read-only: {os.path.basename(DB_PATH)}")
    if st.button("🧹 Clear chat"):
        st.session_state.history = []

if not os.getenv("GEMINI_API_KEY"):
    st.error("Set GEMINI_API_KEY first (free key: https://aistudio.google.com/app/apikey). See the README.")
    st.stop()


def chart(result):
    """Draw the result when it's 'label + number', which the prompt asks the agent to return."""
    df = pd.DataFrame(result["rows"], columns=result["columns"])
    if df.shape[1] != 2 or not pd.api.types.is_numeric_dtype(df.iloc[:, 1]) or not 1 < len(df) <= 60:
        return
    x, y = df.columns
    is_time = df[x].astype(str).str.match(r"^\d{4}-\d{2}").all()  # months or dates -> line chart
    mark = alt.Chart(df).mark_line(point=True, color="#7c5cff") if is_time else alt.Chart(df).mark_bar(color="#7c5cff")
    st.altair_chart(mark.encode(x=alt.X(f"{x}:{'O' if is_time else 'N'}", sort=None if is_time else "-y"), y=f"{y}:Q",
                                tooltip=[x, alt.Tooltip(f"{y}:Q", format=",.2f")]).properties(height=320), width="stretch")


def show(out):
    st.markdown(out["answer"])
    good = [s for s in out["steps"] if "rows" in s["result"]]
    if good:
        chart(good[-1]["result"])
    with st.expander(f"🔎 How the agent got there ({len(out['steps'])} queries)"):
        for i, s in enumerate(out["steps"], 1):
            st.markdown(f"**Step {i}**")
            st.code(s["sql"], language="sql")
            if "error" in s["result"]:
                st.warning(f"Error, so the agent retried: {s['result']['error']}")
            else:
                st.dataframe(pd.DataFrame(s["result"]["rows"], columns=s["result"]["columns"]), hide_index=True)


st.session_state.setdefault("history", [])
for q, out in st.session_state.history:
    st.chat_message("user").write(q)
    with st.chat_message("assistant", avatar="📊"):
        show(out)

question = st.chat_input("Ask about sales, customers, products...") or st.session_state.pop("pending", None)
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant", avatar="📊"):
        try:
            with st.spinner("Writing SQL and analysing..."):
                out = ask(question)
        except Exception as e:  # show a readable message, not a traceback
            st.error(f"The AI call failed: {type(e).__name__}: {e}\n\nCheck your GEMINI_API_KEY and GEMINI_MODEL (see the README's Troubleshooting section).")
            st.stop()
        show(out)
    st.session_state.history.append((question, out))
