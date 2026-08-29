"""Sandboxed tools for the ReAct agent (AST calculator, read-only SQL, doc search)."""

from __future__ import annotations

import ast
import math
import operator
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from src.retrieval.hybrid import HybridRetriever


# ---------------------------------------------------------------------------
# Safe AST Calculator (no eval / exec)
# ---------------------------------------------------------------------------

_ALLOWED_BIN_OPS: Dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY_OPS: Dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: Dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "min": min,
    "max": max,
    "pow": pow,
}

_ALLOWED_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_MAX_EXPONENT = 100


class ToolSecurityError(ValueError):
    """Raised when a tool input violates safety guardrails."""


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ToolSecurityError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_CONSTS:
            return _ALLOWED_CONSTS[node.id]
        raise ToolSecurityError(f"Disallowed identifier: {node.id}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _ALLOWED_UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ToolSecurityError(f"Disallowed unary operator: {type(node.op).__name__}")
        return float(op_fn(_eval_ast_node(node.operand)))

    if isinstance(node, ast.BinOp):
        op_fn = _ALLOWED_BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ToolSecurityError(f"Disallowed binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ToolSecurityError(f"Exponent {right} exceeds safety cap ({_MAX_EXPONENT}).")
        return float(op_fn(left, right))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ToolSecurityError("Only direct allowlisted function calls are permitted.")
        if node.keywords:
            raise ToolSecurityError("Keyword arguments are not permitted in calculator calls.")
        fn = _ALLOWED_FUNCS.get(node.func.id)
        if fn is None:
            raise ToolSecurityError(f"Disallowed function: {node.func.id}")
        args = [_eval_ast_node(arg) for arg in node.args]
        return float(fn(*args))

    raise ToolSecurityError(f"Disallowed AST expression node: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    """Safely evaluate a mathematical expression using Python's AST module."""
    cleaned = expression.strip()
    if not cleaned or len(cleaned) > 256:
        raise ToolSecurityError("Expression must be non-empty and at most 256 characters.")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical expression: {cleaned}") from exc
    return _eval_ast_node(tree)


# ---------------------------------------------------------------------------
# Read-only SQLite Query Tool
# ---------------------------------------------------------------------------

_FORBIDDEN_SQL_RE = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|"
    r"PRAGMA|VACUUM|REINDEX|EXEC|EXECUTE|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|GRANT|REVOKE"
    r")\b",
    re.IGNORECASE,
)

_SQL_COMMENT_RE = re.compile(r"(--[^\n]*|/\*.*?\*/)", re.DOTALL)


def validate_read_only_sql(sql: str) -> str:
    """Ensure SQL is a single read-only SELECT/WITH statement."""
    if not sql or not sql.strip():
        raise ToolSecurityError("SQL query must not be empty.")

    stripped = _SQL_COMMENT_RE.sub("", sql).strip()
    # Allow a single trailing semicolon, block stacked queries.
    if stripped.endswith(";"):
        stripped = stripped[:-1].strip()
    if ";" in stripped:
        raise ToolSecurityError("Multiple SQL statements are not allowed.")

    first_token = stripped.split(maxsplit=1)[0].upper() if stripped else ""
    if first_token not in {"SELECT", "WITH"}:
        raise ToolSecurityError(f"Only SELECT/WITH queries are allowed, got '{first_token}'.")

    forbidden = _FORBIDDEN_SQL_RE.search(stripped)
    if forbidden:
        raise ToolSecurityError(f"Forbidden SQL keyword detected: {forbidden.group(1).upper()}")

    return stripped


class ReadOnlySQLTool:
    """Executes validated read-only SQL queries against a SQLite database."""

    def __init__(self, connection: sqlite3.Connection, max_rows: int = 50) -> None:
        self._conn = connection
        self._conn.row_factory = sqlite3.Row
        self.max_rows = max_rows

    def query(self, sql: str) -> List[Dict[str, Any]]:
        safe_sql = validate_read_only_sql(sql)
        cursor = self._conn.execute(safe_sql)
        rows = cursor.fetchmany(self.max_rows)
        return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------

@dataclass
class ToolSpec:
    name: str
    description: str
    func: Callable[[str], str]


class ToolRegistry:
    """Central registry exposed to the ReAct orchestrator."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_specs(self) -> List[ToolSpec]:
        return list(self._tools.values())

    def execute(self, name: str, tool_input: str) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return f"Error: unknown tool '{name}'. Available tools: {', '.join(sorted(self._tools))}"
        try:
            return spec.func(tool_input)
        except Exception as exc:
            return f"Error running tool '{name}': {exc}"


def build_default_tool_registry(
    retriever: HybridRetriever,
    sql_tool: Optional[ReadOnlySQLTool] = None,
    default_top_k: int = 4,
) -> ToolRegistry:
    """Create the default toolset: search_docs, calculator, and optional sql_query."""
    registry = ToolRegistry()

    def _search_docs(query: str) -> str:
        hits = retriever.search(query, top_k=default_top_k)
        if not hits:
            return "No relevant documents found."
        lines = []
        for idx, hit in enumerate(hits, start=1):
            section = hit.chunk.metadata.get("section", "General")
            lines.append(
                f"[{idx}] id={hit.chunk.chunk_id} source={hit.chunk.source} "
                f"section=\"{section}\" score={hit.score:.4f}\n{hit.chunk.text}"
            )
        return "\n\n".join(lines)

    def _calculator(expr: str) -> str:
        result = safe_calculate(expr)
        if result.is_integer():
            return str(int(result))
        return f"{result:.6g}"

    registry.register(
        ToolSpec(
            name="search_docs",
            description="Search the indexed knowledge base using hybrid BM25 + dense RRF retrieval.",
            func=_search_docs,
        )
    )
    registry.register(
        ToolSpec(
            name="calculator",
            description="Safely evaluate arithmetic expressions (AST-sandboxed, no exec/eval).",
            func=_calculator,
        )
    )

    if sql_tool is not None:
        def _sql_query(sql: str) -> str:
            rows = sql_tool.query(sql)
            return str(rows) if rows else "Query returned 0 rows."

        registry.register(
            ToolSpec(
                name="sql_query",
                description="Run a read-only SELECT/WITH SQL query against the analytics SQLite store.",
                func=_sql_query,
            )
        )

    return registry
