"""ReAct loop orchestrator with local Ollama/vLLM Mistral-7B client and mock provider."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol

from src.retrieval.bm25 import RetrievalResult
from src.retrieval.hybrid import HybridRetriever

from .tools import ToolRegistry, build_default_tool_registry


_ACTION_RE = re.compile(r"Action:\s*([a-zA-Z0-9_]+)\s*\nAction Input:\s*(.+?)(?=\nObservation:|\Z)", re.DOTALL)
_FINAL_RE = re.compile(r"Final Answer:\s*(.+)", re.DOTALL)
_THOUGHT_RE = re.compile(r"Thought:\s*(.+?)(?=\nAction:|\nFinal Answer:|\Z)", re.DOTALL)
_CALC_HINT_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:[\+\-\*/]\s*\d+(?:\.\d+)?)+)\b")


class LLMProvider(Protocol):
    """Minimal chat/completion provider interface for ReAct reasoning."""

    def generate(self, prompt: str) -> str:
        ...


class OllamaMistralClient:
    """Local Ollama client targeting Mistral-7B-Instruct (or any local model)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "mistral:7b-instruct",
        timeout_seconds: int = 60,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return str(body.get("response", "")).strip()
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach Ollama at {self.base_url} (model={self.model}): {exc}"
            ) from exc


class VLLMOpenAIClient:
    """Local vLLM OpenAI-compatible completions client."""

    def __init__(
        self,
        base_url: str = "http://localhost:8001/v1",
        model: str = "mistralai/Mistral-7B-Instruct-v0.3",
        timeout_seconds: int = 60,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"]).strip()
        except (urllib.error.URLError, KeyError, IndexError) as exc:
            raise RuntimeError(f"vLLM request failed ({self.base_url}): {exc}") from exc


class DeterministicMockProvider:
    """Offline deterministic ReAct provider for CI, unit tests, and demos."""

    def generate(self, prompt: str) -> str:
        if "Question:" not in prompt:
            return "Final Answer: No question provided."

        question_block = prompt.split("Question:", 1)[1]
        question = question_block.split("\n", 1)[0].strip()
        scratchpad = prompt.split("Scratchpad:", 1)[1] if "Scratchpad:" in prompt else ""

        calc_match = _CALC_HINT_RE.search(question)
        if calc_match and "Action: calculator" not in scratchpad:
            expr = calc_match.group(1).strip()
            return (
                f"Thought: The question contains an arithmetic expression ({expr}). "
                "I should evaluate it safely with the calculator tool.\n"
                f"Action: calculator\n"
                f"Action Input: {expr}"
            )

        if "Observation:" not in scratchpad:
            return (
                "Thought: I should retrieve grounded passages from the knowledge base first.\n"
                "Action: search_docs\n"
                f"Action Input: {question}"
            )

        last_obs = scratchpad.rsplit("Observation:", 1)[-1].strip()
        if "Question:" in last_obs:
            last_obs = last_obs.split("Question:", 1)[0].strip()

        snippet_lines = [
            line.strip()
            for line in last_obs.splitlines()
            if line.strip() and not line.startswith("[")
        ]
        summary = " ".join(snippet_lines[:3])[:420]
        if not summary:
            summary = "No supporting context was found in the indexed corpus."

        return (
            "Thought: I have gathered observations from the tools and can synthesize a grounded answer.\n"
            f"Final Answer: Based on the retrieved evidence: {summary}"
        )


@dataclass
class AgentStep:
    step: int
    thought: str
    action: Optional[str] = None
    action_input: Optional[str] = None
    observation: Optional[str] = None


@dataclass
class AgentResponse:
    question: str
    answer: str
    citations: List[Dict[str, Any]]
    steps: List[AgentStep]
    latency_ms: float
    retrieved_chunks: List[RetrievalResult] = field(default_factory=list)


class ReActAgent:
    """Iterative Reasoning + Acting orchestrator over HybridRetriever and sandboxed tools."""

    def __init__(
        self,
        retriever: HybridRetriever,
        provider: Optional[LLMProvider] = None,
        tools: Optional[ToolRegistry] = None,
        max_steps: int = 4,
    ) -> None:
        self.retriever = retriever
        self.provider: LLMProvider = provider or DeterministicMockProvider()
        self.tools = tools or build_default_tool_registry(retriever)
        self.max_steps = max_steps

    def _build_prompt(self, question: str, scratchpad: str) -> str:
        tool_docs = "\n".join(
            f"- {spec.name}: {spec.description}" for spec in self.tools.list_specs()
        )
        return (
            "You are a grounded technical assistant using the ReAct pattern.\n"
            "Available tools:\n"
            f"{tool_docs}\n\n"
            "Respond using either:\n"
            "Thought: <reasoning>\n"
            "Action: <tool_name>\n"
            "Action Input: <input>\n"
            "OR:\n"
            "Thought: <reasoning>\n"
            "Final Answer: <concise, cited answer>\n\n"
            f"Question: {question}\n"
            f"Scratchpad:\n{scratchpad}"
        )

    def run(
        self,
        question: str,
        top_k: int = 4,
        on_step: Optional[Callable[[AgentStep], None]] = None,
    ) -> AgentResponse:
        start = time.perf_counter()
        retrieved = self.retriever.search(question, top_k=top_k)
        scratchpad = ""
        steps: List[AgentStep] = []
        final_answer = ""

        for step_num in range(1, self.max_steps + 1):
            prompt = self._build_prompt(question, scratchpad)
            raw = self.provider.generate(prompt)

            thought_match = _THOUGHT_RE.search(raw)
            thought = thought_match.group(1).strip() if thought_match else ""

            final_match = _FINAL_RE.search(raw)
            if final_match:
                final_answer = final_match.group(1).strip()
                step = AgentStep(step=step_num, thought=thought)
                steps.append(step)
                if on_step:
                    on_step(step)
                break

            action_match = _ACTION_RE.search(raw)
            if action_match:
                action_name = action_match.group(1).strip()
                action_input = action_match.group(2).strip()
                observation = self.tools.execute(action_name, action_input)
                step = AgentStep(
                    step=step_num,
                    thought=thought,
                    action=action_name,
                    action_input=action_input,
                    observation=observation,
                )
                steps.append(step)
                if on_step:
                    on_step(step)
                scratchpad += (
                    f"Thought: {thought}\n"
                    f"Action: {action_name}\n"
                    f"Action Input: {action_input}\n"
                    f"Observation: {observation}\n"
                )
            else:
                final_answer = raw.strip()
                step = AgentStep(step=step_num, thought=thought or "Direct response.")
                steps.append(step)
                if on_step:
                    on_step(step)
                break

        if not final_answer:
            top_text = " ".join(r.chunk.text[:220] for r in retrieved[:2])
            final_answer = (
                f"Reached max_steps ({self.max_steps}). Best retrieved evidence: {top_text}"
                if top_text
                else "Unable to find supporting context within max_steps."
            )

        citations = [
            {
                "chunk_id": hit.chunk.chunk_id,
                "source": hit.chunk.source,
                "section": hit.chunk.metadata.get("section"),
                "score": hit.score,
                "retriever": hit.retriever,
                "excerpt": hit.chunk.text[:220],
            }
            for hit in retrieved
        ]
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return AgentResponse(
            question=question,
            answer=final_answer,
            citations=citations,
            steps=steps,
            latency_ms=latency_ms,
            retrieved_chunks=retrieved,
        )
