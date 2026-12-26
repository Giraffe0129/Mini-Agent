"""Normalize a ChatCompletion dictionary without dropping broken calls."""

import json
import re
from typing import Any

from .types import ParsedLLMOutput, ToolCall

_THOUGHT = re.compile(r"<thought>(.*?)</thought>", re.S | re.I)
_BLOCK = re.compile(r"\x60{3}tool_call\s*(.*?)\x60{3}", re.S)


def _call(call_id: str, function: dict[str, Any]) -> ToolCall:
    args = function.get("arguments", "")
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    call = ToolCall(call_id, function.get("name") or "", {}, raw)
    try:
        parsed = json.loads(raw or "{}") if raw.strip() else {}
    except ValueError as exc:
        call.parse_error = f"Invalid JSON in arguments: {exc}"
    else:
        if isinstance(parsed, dict):
            call.arguments = parsed
        else:
            call.parse_error = f"Expected a JSON object, got {type(parsed).__name__}"
    return call


class OutputParser:
    def parse(self, raw_response: dict[str, Any]) -> ParsedLLMOutput:
        out = ParsedLLMOutput()
        usage = raw_response.get("usage")
        if isinstance(usage, dict):
            out.usage = {k: v for k, v in usage.items() if isinstance(v, int)}
        try:
            msg = raw_response["choices"][0]["message"]
            if not isinstance(msg, dict):
                raise TypeError
        except (KeyError, IndexError, TypeError):
            out.parse_error = "Missing choices[0].message"
            return out

        content = msg.get("content") or ""
        if not isinstance(content, str):
            out.parse_error = "Expected text content"
            return out
        tags = "\n".join(t.strip() for t in _THOUGHT.findall(content)).strip()
        out.thought = (msg.get("reasoning_content") or "").strip() or tags or None
        body = _THOUGHT.sub("", content).strip()
        native = msg.get("tool_calls") or []
        try:
            for item in native:
                out.tool_calls.append(_call(item["id"], item["function"]))
            if not native:
                for i, block in enumerate(_BLOCK.findall(body), 1):
                    fn = json.loads(block)
                    if not isinstance(fn, dict) or not fn.get("name"):
                        raise ValueError("Expected tool_call with name")
                    out.tool_calls.append(_call(f"call_text_{i}", fn))
                body = _BLOCK.sub("", body).strip()
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            out.parse_error = f"Invalid tool_call: {exc}"
            return out
        if out.tool_calls:
            out.thought = out.thought or body or None
        elif body:
            out.final_answer = body
        else:
            out.parse_error = "Expected a final answer or tool calls"
        return out
