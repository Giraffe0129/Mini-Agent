import asyncio
from time import perf_counter
from typing import Any

import jsonschema

from ..types import ToolCall, ToolContext, ToolErrorType, ToolResult, ToolSpec


def truncate_output(text: str, max_chars: int = 2000) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars * 7 // 10
    tail = max_chars - head
    marker = f"\n... [truncated, original length: {len(text)} characters] ...\n"
    return text[:head] + marker + (text[-tail:] if tail else "")


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"Duplicate tool: {spec.name}")
        spec.to_openai_schema()
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def get_openai_schemas(self) -> list[dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._specs.values()]

    async def execute_one(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        start = perf_counter()

        def result(error: ToolErrorType, content: str) -> ToolResult:
            return ToolResult(call.id, call.name, error == ToolErrorType.NONE,
                              content, error, (perf_counter() - start) * 1000)

        if call.parse_error:
            return result(ToolErrorType.VALIDATION, call.parse_error)
        spec = self.get(call.name)
        if spec is None:
            return result(ToolErrorType.NOT_FOUND, f"Unknown tool: {call.name}")
        if "session_id" in call.arguments:
            return result(ToolErrorType.VALIDATION, "session_id is runtime-only")
        try:
            jsonschema.validate(call.arguments, spec.parameters)
        except jsonschema.ValidationError as exc:
            return result(ToolErrorType.VALIDATION, f"{exc.json_path}: {exc.message}")
        except Exception as exc:
            return result(ToolErrorType.EXECUTION, f"Schema error: {exc}")
        try:
            output = await asyncio.wait_for(
                spec.handler(call.arguments, ctx), timeout=ctx.timeout_sec
            )
            return result(ToolErrorType.NONE, truncate_output(output))
        except asyncio.TimeoutError:
            return result(ToolErrorType.TRANSIENT_TIMEOUT, f"Timeout after {ctx.timeout_sec}s")
        except Exception as exc:
            return result(ToolErrorType.EXECUTION, f"{type(exc).__name__}: {exc}")

    async def execute_batch(
        self, calls: list[ToolCall], ctx: ToolContext
    ) -> list[ToolResult]:
        results: list[ToolResult] = []
        group: list[ToolCall] = []

        async def flush() -> None:
            if group:
                results.extend(await asyncio.gather(*(self.execute_one(c, ctx) for c in group)))
                group.clear()

        for call in calls:
            spec = self.get(call.name)
            if spec and spec.concurrency_safe:
                group.append(call)
            else:
                await flush()
                results.append(await self.execute_one(call, ctx))
        await flush()
        return results
