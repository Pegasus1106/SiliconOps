"""Deterministic provider for tests and offline demos. Clearly not a model.

A script is a list of steps; each step is either a tool call `{"tool": name, "input": {...}}`
or a callable `(messages) -> step` that can read earlier tool results (for example to cite the
evidence id a previous tool returned). Usage is reported as zero, and its price entry is $0.
"""
from __future__ import annotations

import itertools
import json
from typing import Callable

from siliconops.llm.base import ModelTurn, Usage, parse_content

Step = dict | Callable[[list[dict]], dict]


class ScriptedProvider:
    name = "scripted"

    def __init__(self, steps: list[Step], model_id: str = "scripted/v1"):
        self.steps = steps
        self.model_id = model_id
        self._ids = itertools.count(1)

    def _turn_index(self, messages: list[dict]) -> int:
        return sum(1 for m in messages if m["role"] == "assistant")

    def converse(self, *, system: str, messages: list[dict], tools: list[dict], max_tokens: int, temperature: float) -> ModelTurn:
        i = self._turn_index(messages)
        step = self.steps[i] if i < len(self.steps) else {"tool": "conclude", "input": {
            "outcome": "inconclusive", "diagnosis": "script exhausted", "root_cause": None, "evidence_ids": [],
            "unresolved_questions": ["scripted provider ran out of steps"]}}
        if callable(step):
            step = step(messages)
        content = []
        if step.get("text"):
            content.append({"text": step["text"]})
        content.append({"toolUse": {"toolUseId": f"tooluse_{i}_{next(self._ids)}", "name": step["tool"], "input": step["input"]}})
        return ModelTurn(content=content, stop_reason="tool_use", usage=Usage(), latency_ms=0, tool_uses=parse_content(content))


def tool_results(messages: list[dict]) -> list[dict]:
    """All tool results seen so far, parsed from JSON text blocks."""
    out = []
    for m in messages:
        for b in m.get("content", []):
            tr = b.get("toolResult")
            if tr:
                for c in tr.get("content", []):
                    if "json" in c:
                        out.append(c["json"])
                    elif "text" in c:
                        try:
                            out.append(json.loads(c["text"]))
                        except ValueError:
                            out.append({"text": c["text"]})
    return out
