"""The AI data analyst agent.

How it works (the "agent loop"):
1. We send the question + the database schema + one tool (run_sql) to Gemini.
2. Gemini either answers in text, or asks us to run a SQL query.
3. If it asks for SQL, we run it (read-only) and send the result back.
4. Repeat until Gemini answers in text, or we hit MAX_STEPS.
"""
import os
import sqlite3

DB_PATH = os.getenv("SHOP_DB", "data/shop.db")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
MAX_STEPS = 6
MAX_ROWS = 100


def get_schema():
    """Return every table and its columns as text, e.g. 'orders(order_id, customer_id, ...)'."""
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as con:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return "\n".join(
            f"{t}({', '.join(c[1] + ' ' + c[2] for c in con.execute(f'PRAGMA table_info({t})'))})" for t in tables
        )


def run_sql(query):
    """Run one read-only SELECT query and return columns + rows (or an error the model can fix)."""
    if not query.strip().lower().startswith(("select", "with")):
        return {"error": "Only SELECT queries are allowed."}
    try:
        # mode=ro means the database file itself cannot be changed, even by a sneaky query.
        with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as con:
            cur = con.execute(query)
            rows = cur.fetchmany(MAX_ROWS)
            return {"columns": [d[0] for d in cur.description], "rows": [list(r) for r in rows]}
    except sqlite3.Error as e:
        return {"error": str(e)}  # sent back to the model so it can correct its SQL


SYSTEM_PROMPT = """You are a careful data analyst for a Malaysian online store.
Answer the user's question by querying the SQLite database with the run_sql tool.

Database schema:
{schema}

Rules:
- Revenue = order_items.quantity * products.unit_price, counting only orders with status = 'Delivered'.
- Money is in Malaysian Ringgit (RM). Dates are text in YYYY-MM-DD format; use strftime() for months.
- If a query fails, read the error and try again.
- For results to chart, return exactly two columns: a label (or date) and a number.
- Finish with a short answer (2-4 sentences) that quotes the key numbers. Don't invent numbers."""


def ask(question, client=None):
    """Answer a question. Returns {"answer": str, "steps": [{"sql": str, "result": dict}, ...]}."""
    from google import genai
    from google.genai import types

    client = client or genai.Client()  # reads GEMINI_API_KEY from the environment
    sql_tool = types.Tool(function_declarations=[types.FunctionDeclaration(
        name="run_sql",
        description="Run a read-only SQLite SELECT query on the store database and get the rows back.",
        parameters_json_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    )])
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT.format(schema=get_schema()),
        tools=[sql_tool],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),  # we run the loop ourselves
    )
    history = [types.Content(role="user", parts=[types.Part(text=question)])]
    steps = []

    for _ in range(MAX_STEPS):
        response = client.models.generate_content(model=MODEL, contents=history, config=config)
        if not response.function_calls:
            return {"answer": response.text, "steps": steps}

        history.append(response.candidates[0].content)  # remember what the model asked for
        results = []
        for call in response.function_calls:
            result = run_sql(call.args.get("query", ""))
            steps.append({"sql": call.args.get("query", ""), "result": result})
            results.append(types.Part.from_function_response(name=call.name, response=result, id=getattr(call, "id", None)))
        history.append(types.Content(role="user", parts=results))

    return {"answer": "I stopped after too many steps without a final answer. Try a simpler question.", "steps": steps}


if __name__ == "__main__":
    import sys
    out = ask(" ".join(sys.argv[1:]) or "What were the top 3 categories by revenue in 2025?")
    for s in out["steps"]:
        print("SQL:", s["sql"], "\n->", str(s["result"])[:300], "\n")
    print(out["answer"])
