"""Per-turn execution and a minimal default ChatCompletion projection."""

import asyncio
import inspect
import json
import logging
from dataclasses import replace
from typing import Any, AsyncIterator, Awaitable, Callable

from .parser import OutputParser
from .tools.registry import ToolRegistry
from .types import (
    AgentEvent, EventListener, EventType, LLMClient, SessionState, StepRecord,
    ToolCall, ToolContext, ToolErrorType, ToolResult, Turn, TurnStatus,
)


def _messages(session: SessionState, current: Turn) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for turn in [*session.turns, current]:
        messages.append({"role": "user", "content": turn.user_input})
        for step in turn.steps:
            calls = [
                {"id": c.id, "type": "function", "function": {
                    "name": c.name,
                    "arguments": c.raw_arguments or json.dumps(c.arguments, ensure_ascii=False),
                }} for c in step.tool_calls
            ]
            messages.append({"role": "assistant", "content": None, "tool_calls": calls})
            for r in step.tool_results:
                content = r.content if r.ok else f"{r.error_type.value}: {r.content}"
                messages.append({"role": "tool", "tool_call_id": r.tool_call_id,
                                 "content": content})
        if turn.status == TurnStatus.PARTIAL_FAILED:
            messages.append({"role": "user", "content":
                             "[运行时提示] Some tools already succeeded. Check live state before repeating."})
        if turn.final_answer:
            messages.append({"role": "assistant", "content": turn.final_answer})
    return messages


def _signature(call: ToolCall) -> tuple[str, str]:
    args = call.raw_arguments if call.parse_error else json.dumps(
        call.arguments, sort_keys=True, ensure_ascii=False
    )
    return call.name, args


class AgentLoop:
    def __init__(
        self,
        llm_client: LLMClient,
        registry: ToolRegistry,
        parser: OutputParser | None = None,
        listeners: list[EventListener] | None = None,
        max_steps_per_turn: int = 6,
        max_parse_retries: int = 2,
        before_turn_hook: Callable[[SessionState], bool | Awaitable[bool]] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.registry = registry
        self.parser = parser or OutputParser()
        self.listeners = listeners or []
        self.max_steps_per_turn = max_steps_per_turn
        self.max_parse_retries = max_parse_retries
        self.before_turn_hook = before_turn_hook

    async def run_turn(
        self,
        session: SessionState,
        user_input: str,
        tool_ctx: ToolContext,
        message_builder: Callable[[SessionState, Turn], list[dict[str, Any]]] | None = None,
    ) -> AsyncIterator[AgentEvent]:
        turn = Turn(session.turns[-1].turn_id + 1 if session.turns else 1, user_input)
        ctx = replace(tool_ctx, session_id=session.session_id)
        build = message_builder or _messages
        failed: set[tuple[str, str]] = set()
        attempts: dict[tuple[str, str], int] = {}
        succeeded: set[tuple[str, str]] = set()
        index = 0

        def emit(kind: EventType, **payload: Any) -> AgentEvent:
            event = AgentEvent(kind, session.session_id, turn.turn_id, index, payload=payload)
            for listener in self.listeners:
                try:
                    listener.on_event(event)
                except Exception:
                    logging.getLogger(__name__).exception("Event listener failed")
            return event

        yield emit(EventType.TURN_START, user_input=user_input)
        try:
            if self.before_turn_hook:
                compacted = self.before_turn_hook(session)
                if inspect.isawaitable(compacted):
                    compacted = await compacted
                if compacted:
                    yield emit(EventType.CONTEXT_COMPACTED)
            schemas = self.registry.get_openai_schemas()
            for index in range(1, self.max_steps_per_turn + 1):
                messages = list(build(session, turn))
                retries = 0
                while True:
                    yield emit(EventType.LLM_REQUEST, retry=retries)
                    raw = await self.llm_client.complete(messages, tools=schemas or None)
                    output = self.parser.parse(raw)
                    if not output.parse_error:
                        break
                    if retries >= self.max_parse_retries:
                        raise ValueError(output.parse_error)
                    yield emit(EventType.ERROR, error=output.parse_error, retrying=True)
                    messages.append({"role": "user", "content":
                                     f"[运行时提示] {output.parse_error}. Return valid tool calls or an answer."})
                    retries += 1

                if output.thought:
                    yield emit(EventType.THOUGHT, thought=output.thought)
                if output.final_answer and not output.tool_calls:
                    turn.final_answer = output.final_answer
                    yield emit(EventType.FINAL_ANSWER, final_answer=turn.final_answer)
                    break

                calls = output.tool_calls
                pending: list[ToolCall] = []
                blocked: dict[int, ToolResult] = {}
                for pos, call in enumerate(calls):
                    signature = _signature(call)
                    if signature in failed or signature in succeeded or (
                        attempts.get(signature, 0) >= 2
                    ):
                        blocked[pos] = ToolResult(
                            call.id, call.name, False, "Repeated failure. Change the arguments.",
                            ToolErrorType.DOOM_LOOP,
                        )
                        yield emit(EventType.DOOM_LOOP_BLOCKED, **call.to_dict())
                    else:
                        pending.append(call)
                        attempts[signature] = attempts.get(signature, 0) + 1
                        yield emit(EventType.TOOL_START, **call.to_dict())

                batch = iter(await self.registry.execute_batch(pending, ctx))
                results = [blocked[i] if i in blocked else next(batch) for i in range(len(calls))]
                turn.steps.append(StepRecord(index, output.thought, calls, results))
                for call, result in zip(calls, results, strict=True):
                    if not result.ok and result.error_type != ToolErrorType.TRANSIENT_TIMEOUT:
                        failed.add(_signature(call))
                    elif result.ok:
                        succeeded.add(_signature(call))
                    yield emit(EventType.TOOL_END, **result.to_dict())
            else:
                turn.status = TurnStatus.MAX_STEPS_REACHED
                turn.error_message = "Maximum steps reached"
                yield emit(EventType.ERROR, error=turn.error_message)
                messages = list(build(session, turn))
                messages.append({"role": "user", "content":
                                 "[运行时提示] Tool step limit reached. Summarize completed work and state any limits."})
                yield emit(EventType.LLM_REQUEST, retry=0, final_summary=True)
                raw = await self.llm_client.complete(messages, tools=None)
                output = self.parser.parse(raw)
                if output.final_answer:
                    turn.final_answer = output.final_answer
                    yield emit(EventType.FINAL_ANSWER, final_answer=turn.final_answer)
        except (GeneratorExit, asyncio.CancelledError):
            if not turn.final_answer and turn.status == TurnStatus.COMPLETED:
                succeeded = any(r.ok for step in turn.steps for r in step.tool_results)
                turn.status = TurnStatus.PARTIAL_FAILED if succeeded else TurnStatus.FAILED
                turn.error_message = "Turn interrupted"
            raise
        except Exception as exc:
            succeeded = any(r.ok for step in turn.steps for r in step.tool_results)
            if turn.status != TurnStatus.MAX_STEPS_REACHED:
                turn.status = TurnStatus.PARTIAL_FAILED if succeeded else TurnStatus.FAILED
            turn.error_message = str(exc) or type(exc).__name__
            yield emit(EventType.ERROR, error=turn.error_message)
        finally:
            session.turns.append(turn)
        yield emit(EventType.TURN_END, status=turn.status.value, error_message=turn.error_message)
