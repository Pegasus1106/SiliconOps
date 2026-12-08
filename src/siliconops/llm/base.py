"""Provider-neutral model interface (Bedrock Converse message/tool format)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolUse:
    tool_use_id: str
    name: str
    input: dict


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass
class ModelTurn:
    content: list[dict]                       # assistant content blocks, Converse format
    stop_reason: str
    usage: Usage
    latency_ms: int
    tool_uses: list[ToolUse] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(b["text"] for b in self.content if "text" in b).strip()


class ProviderError(Exception):
    def __init__(self, message: str, *, billed_possible: bool, retryable: bool):
        super().__init__(message)
        self.billed_possible = billed_possible   # the request may have reached the model (charge conservatively)
        self.retryable = retryable


class Provider(Protocol):
    name: str
    model_id: str

    def converse(self, *, system: str, messages: list[dict], tools: list[dict], max_tokens: int, temperature: float) -> ModelTurn: ...


def parse_content(content: list[dict]) -> list[ToolUse]:
    out = []
    for b in content:
        if "toolUse" in b:
            t = b["toolUse"]
            out.append(ToolUse(t["toolUseId"], t["name"], t.get("input") or {}))
    return out


def estimate_tokens(*parts: Any) -> int:
    """Conservative token estimate for budget reservation (~3 characters per token)."""
    import json

    chars = sum(len(p) if isinstance(p, str) else len(json.dumps(p, default=str)) for p in parts)
    return chars // 3 + 64
