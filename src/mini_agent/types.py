"""Shared contracts for runtime, model output, events, and persistent state."""

from copy import deepcopy
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol, Self, get_args, get_origin


class ToolErrorType(str, Enum):
    NONE = "none"
    NOT_FOUND = "not_found"
    VALIDATION = "validation"
    TRANSIENT_TIMEOUT = "transient_timeout"
    EXECUTION = "execution"
    DOOM_LOOP = "doom_loop"


class TurnStatus(str, Enum):
    COMPLETED = "completed"
    PARTIAL_FAILED = "partial_failed"  # Earlier tool effects may already persist.
    MAX_STEPS_REACHED = "max_steps_reached"
    FAILED = "failed"


class EventType(str, Enum):
    TURN_START = "turn_start"
    LLM_REQUEST = "llm_request"
    THOUGHT = "thought"
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"
    DOOM_LOOP_BLOCKED = "doom_loop_blocked"
    CONTEXT_COMPACTED = "context_compacted"
    FINAL_ANSWER = "final_answer"
    ERROR = "error"
    TURN_END = "turn_end"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _encode(value: Any) -> Any:
    if isinstance(value, _Record):
        return value.to_dict()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    return value


def _decode(kind: Any, value: Any) -> Any:
    if get_origin(kind) is list:
        item_type, = get_args(kind)
        return [_decode(item_type, item) for item in value]
    if isinstance(kind, type):
        if issubclass(kind, _Record):
            return kind.from_dict(value)
        if issubclass(kind, (Path, Enum)):
            return kind(value)
    return deepcopy(value)


@dataclass
class _Record:
    """Convert declared fields while leaving arbitrary JSON payloads untyped."""

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _encode(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        return cls(**{
            f.name: _decode(f.type, data[f.name])
            for f in fields(cls) if f.name in data
        })


@dataclass
class ToolContext(_Record):
    """Runtime injects session_id independently of model arguments."""

    session_id: str
    data_dir: Path
    docs_dir: Path
    timeout_sec: float = 10.0


@dataclass
class ToolCall(_Record):
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass
class ToolResult(_Record):
    tool_call_id: str
    tool_name: str
    ok: bool
    content: str
    error_type: ToolErrorType = ToolErrorType.NONE
    latency_ms: float = 0.0


ToolHandler = Callable[[dict[str, Any], ToolContext], Awaitable[str]]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    is_read_only: bool
    concurrency_safe: bool
    handler: ToolHandler

    def to_dict(self) -> dict[str, Any]:
        """Only metadata is serializable. Rebind the handler at load time."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": deepcopy(self.parameters),
            "is_read_only": self.is_read_only,
            "concurrency_safe": self.concurrency_safe,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], handler: ToolHandler) -> Self:
        return cls(**deepcopy(data), handler=handler)

    def to_openai_schema(self) -> dict[str, Any]:
        parameters = deepcopy(self.parameters)
        if "session_id" in parameters.get("properties", {}) or (
            "session_id" in parameters.get("required", [])
        ):
            raise ValueError("session_id is reserved for ToolContext")
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


@dataclass
class ParsedLLMOutput(_Record):
    thought: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_answer: str | None = None
    parse_error: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class AgentEvent(_Record):
    event_type: EventType
    session_id: str
    turn_id: int
    step_index: int = 0
    timestamp: str = field(default_factory=_now)
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepRecord(_Record):
    """A tool step committed together with all its results."""

    step_index: int
    thought: str | None
    tool_calls: list[ToolCall]
    tool_results: list[ToolResult]


@dataclass
class Turn(_Record):
    turn_id: int
    user_input: str
    steps: list[StepRecord] = field(default_factory=list)
    final_answer: str = ""
    status: TurnStatus = TurnStatus.COMPLETED
    error_message: str | None = None
    created_at: str = field(default_factory=_now)


@dataclass
class SessionState(_Record):
    """Persistent history, independent of messages projected for the model."""

    session_id: str
    turns: list[Turn] = field(default_factory=list)
    summary: str = ""
    compacted_until_turn: int = 0  # Last turn included in the summary.
    masked_until_turn: int = 0  # Last turn with masked tool payloads.


class LLMClient(Protocol):
    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]: ...


class TokenEstimator(Protocol):
    def estimate_messages(self, messages: list[dict[str, Any]]) -> int: ...


class EventListener(Protocol):
    def on_event(self, event: AgentEvent) -> None: ...
