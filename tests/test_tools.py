"""Unit tests for sandboxed calculator, read-only SQL tool, and ReActAgent."""

import sqlite3
import unittest

from src.agent.react_agent import DeterministicMockProvider, ReActAgent
from src.agent.tools import (
    ReadOnlySQLTool,
    ToolSecurityError,
    safe_calculate,
    validate_read_only_sql,
)
from src.retrieval.chunker import Chunk
from src.retrieval.hybrid import HybridRetriever


class TestToolsAndAgent(unittest.TestCase):
    def test_safe_calculate_allows_arithmetic(self):
        self.assertEqual(safe_calculate("(12 + 8) * 3 / 2"), 30.0)
        self.assertAlmostEqual(safe_calculate("sqrt(144) + pow(2, 3)"), 20.0)

    def test_safe_calculate_blocks_code_execution(self):
        for payload in [
            "__import__('os').system('id')",
            "open('/etc/passwd').read()",
            "2 ** 99999",
            "x + 1",
        ]:
            with self.assertRaises(ToolSecurityError):
                safe_calculate(payload)

    def test_sql_guardrail_blocks_writes_and_stacked_queries(self):
        self.assertEqual(
            validate_read_only_sql("SELECT id, name FROM metrics;"),
            "SELECT id, name FROM metrics",
        )
        for bad_sql in [
            "DROP TABLE metrics",
            "DELETE FROM metrics WHERE id = 1",
            "SELECT * FROM metrics; DROP TABLE metrics",
            "PRAGMA table_info(metrics)",
            "ATTACH DATABASE '/tmp/x.db' AS x",
        ]:
            with self.assertRaises(ToolSecurityError):
                validate_read_only_sql(bad_sql)

    def test_readonly_sql_tool_queries_sqlite(self):
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE scores (pipeline TEXT, f1 REAL)")
        conn.execute("INSERT INTO scores VALUES ('hybrid', 0.84)")
        tool = ReadOnlySQLTool(conn)
        rows = tool.query("SELECT pipeline, f1 FROM scores")
        self.assertEqual(rows, [{"pipeline": "hybrid", "f1": 0.84}])

    def test_react_agent_mock_uses_calculator_and_search(self):
        retriever = HybridRetriever()
        retriever.index(
            [Chunk("c1", "Reciprocal Rank Fusion uses smoothing constant k=60.", "rrf.md", 0)]
        )
        agent = ReActAgent(retriever=retriever, provider=DeterministicMockProvider(), max_steps=4)

        calc_res = agent.run("What is 15 + 27?")
        self.assertEqual(calc_res.steps[0].action, "calculator")
        self.assertEqual(calc_res.steps[0].observation, "42")

        rag_res = agent.run("What constant does Reciprocal Rank Fusion use?")
        self.assertEqual(rag_res.steps[0].action, "search_docs")
        self.assertTrue(len(rag_res.citations) >= 1)


if __name__ == "__main__":
    unittest.main()
