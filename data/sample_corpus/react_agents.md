# ReAct Agents and Sandboxed Tool Calling

ReAct (Reasoning + Acting) interleaves explicit thought traces, structured tool invocations, and observations in an iterative loop before producing a final answer.

## ReAct Execution Loop

1. **Thought**: The model analyzes what information is still missing to answer the question.
2. **Action**: It emits a structured tool call (for example, `search_docs`, `calculator`, or `sql_query`).
3. **Observation**: The host runtime validates guardrails, executes the tool safely, and feeds the observation back into the scratchpad.
4. **Final Answer**: Once sufficient evidence is collected, or `max_steps` is reached, the agent synthesizes a cited final answer.

## Safety Guardrails

Production agents must never expose arbitrary `eval` or `exec` sinks. Calculator tools should parse expressions via Python's `ast` module with an allowlist of arithmetic operators, and SQL tools should enforce read-only `SELECT`/`WITH` statements and block DDL/DML keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`).
