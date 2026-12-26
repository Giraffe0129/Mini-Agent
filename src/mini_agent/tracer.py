import json
from pathlib import Path

from .types import AgentEvent


class TraceListener:
    def __init__(self, trace_dir: Path | None = None) -> None:
        self.events: list[AgentEvent] = []
        self.trace_dir = trace_dir

    def on_event(self, event: AgentEvent) -> None:
        self.events.append(event)
        if self.trace_dir is None:
            return
        name = f"{event.session_id}.jsonl"
        if Path(name).name != name or ":" in name:
            raise ValueError("Expected a session ID without path components")
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event.to_dict(), ensure_ascii=False)
        with (self.trace_dir / name).open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
