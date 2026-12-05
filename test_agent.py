"""Tests that run without an API key. Run: python test_agent.py"""
import sqlite3
from types import SimpleNamespace as NS
import agent


def test_select_works():
    r = agent.run_sql("SELECT COUNT(*) AS n FROM customers")
    assert r["columns"] == ["n"] and r["rows"][0][0] == 3000


def test_writes_are_blocked():
    assert "error" in agent.run_sql("DELETE FROM customers")
    # Even a SELECT-looking statement can't change the file: the connection is read-only.
    assert "error" in agent.run_sql("WITH x AS (SELECT 1) DELETE FROM customers")
    assert sqlite3.connect(agent.DB_PATH).execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 3000


def test_bad_sql_returns_error_not_crash():
    assert "no such table" in agent.run_sql("SELECT * FROM nope")["error"]


class FakeClient:
    """Pretends to be Gemini: first asks for one SQL query, then answers."""
    def __init__(self):
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        if self.calls == 1:
            call = NS(name="run_sql", args={"query": "SELECT category, COUNT(*) FROM products GROUP BY category"})
            return NS(function_calls=[call], candidates=[NS(content="model turn")], text=None)
        return NS(function_calls=None, text="There are 5 categories.")


def test_agent_loop_runs_tool_then_answers():
    out = agent.ask("How many categories?", client=FakeClient())
    assert out["answer"] == "There are 5 categories."
    assert len(out["steps"]) == 1 and len(out["steps"][0]["result"]["rows"]) == 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("passed", name)
