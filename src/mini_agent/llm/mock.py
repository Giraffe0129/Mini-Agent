import json
from copy import deepcopy
from typing import Any, Callable

from ..types import ToolCall

Response = dict[str, Any]
Callback = Callable[[list[Response], list[Response] | None], Response]


def make_text_response(content: str) -> Response:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def as_tool_call(call: ToolCall) -> Response:
    arguments = call.raw_arguments or json.dumps(call.arguments, ensure_ascii=False)
    return {"id": call.id, "type": "function",
            "function": {"name": call.name, "arguments": arguments}}


def make_tool_calls_response(
    calls: list[ToolCall | Response], content: str = ""
) -> Response:
    response = make_text_response(content)
    response["choices"][0]["message"]["tool_calls"] = [
        as_tool_call(c) if isinstance(c, ToolCall) else c for c in calls
    ]
    return response


class MockLLMClient:
    def __init__(self, script: list[Response | Exception | Callback]) -> None:
        self._script = iter(script)
        self.recorded_calls: list[dict[str, Any]] = []

    async def complete(
        self, messages: list[Response], tools: list[Response] | None = None
    ) -> Response:
        self.recorded_calls.append(deepcopy({"messages": messages, "tools": tools}))
        item = next(self._script, None)
        if item is None:
            raise RuntimeError("MockLLMClient script exhausted")
        if isinstance(item, Exception):
            raise item
        return item(messages, tools) if callable(item) else deepcopy(item)
