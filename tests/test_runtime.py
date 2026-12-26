import asyncio
import json
from pathlib import Path

import pytest

from mini_agent.llm.mock import MockLLMClient, make_text_response, make_tool_calls_response
from mini_agent.loop import AgentLoop
from mini_agent.parser import OutputParser
from mini_agent.tools.registry import ToolRegistry, truncate_output
from mini_agent.tracer import TraceListener
from mini_agent.types import (
    AgentEvent, EventType, SessionState, ToolCall, ToolContext, ToolErrorType,
    ToolSpec, TurnStatus,
)


def context():
    return ToolContext("s", Path("."), Path("."), 1)


def register(registry, name, handler, safe=True):
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    registry.register(ToolSpec(name, name, schema, safe, safe, handler))


def call(i, name="read"):
    return ToolCall(str(i), name, {"x": i})


def collect(loop, session, builder=None):
    async def run():
        return [e async for e in loop.run_turn(session, "question", context(), builder)]
    return asyncio.run(run())


def test_mixed_and_clean_text():
    parser = OutputParser()
    raw = make_tool_calls_response([call(1)], "checking")
    out = parser.parse(raw)
    assert out.thought == "checking" and out.final_answer is None
    raw["choices"][0]["message"].update(content="<thought>tag</thought>body",
                                        reasoning_content="first")
    assert parser.parse(raw).thought == "first"
    out = parser.parse(make_text_response("<thought>line\n2</thought> answer"))
    assert (out.thought, out.final_answer) == ("line\n2", "answer")


@pytest.mark.parametrize("args", ["{", "[]", "null", "42"])
def test_bad_arguments_keep_identity(args):
    raw = make_tool_calls_response([ToolCall("abc", "read", {}, args), call(2)])
    out = OutputParser().parse(raw)
    bad, good = out.tool_calls
    assert bad.parse_error and not out.parse_error
    assert (bad.id, bad.name, bad.raw_arguments) == ("abc", "read", args)
    assert good.arguments == {"x": 2}


def test_fallback_and_missing_response():
    parser = OutputParser()
    block = '\x60\x60\x60tool_call\n{"name":"read","arguments":{"x":2}}\n\x60\x60\x60'
    out = parser.parse(make_text_response("checking\n" + block + "\n" + block))
    assert [c.id for c in out.tool_calls] == ["call_text_1", "call_text_2"]
    assert out.thought == "checking" and not out.final_answer
    assert parser.parse({}).parse_error
    assert parser.parse(make_text_response("<thought>only</thought>")).parse_error


def test_registry_errors_and_truncation():
    async def handler(args, ctx):
        raise RuntimeError("failed")

    registry = ToolRegistry()
    register(registry, "read", handler)
    with pytest.raises(ValueError):
        register(registry, "read", handler)
    results = asyncio.run(registry.execute_batch([
        call(1), call(2, "unknown"), ToolCall("3", "read", {"x": "bad"}),
        ToolCall("4", "read", {"session_id": "other", "x": 1}),
    ], context()))
    assert [r.error_type for r in results] == [
        ToolErrorType.EXECUTION, ToolErrorType.NOT_FOUND,
        ToolErrorType.VALIDATION, ToolErrorType.VALIDATION,
    ]
    assert "x" in results[2].content
    assert all(r.latency_ms > 0 for r in results)
    text = truncate_output("abcdefghijklmnop", 10)
    assert text.startswith("abcdefg") and "16" in text and text.endswith("nop")


def test_batch_barrier_and_order():
    log = []
    ready = asyncio.Event()
    active_reads = 0
    peak_reads = 0

    async def handler(args, ctx):
        nonlocal active_reads, peak_reads
        i = args["x"]
        if i in (1, 2):
            active_reads += 1
            peak_reads = max(peak_reads, active_reads)
            log.append(f"R{i}-start")
        if i == 1:
            await ready.wait()
        if i == 2:
            ready.set()
        if i in (1, 2):
            log.append(f"R{i}-end")
            active_reads -= 1
        elif i == 3:
            log.append("W1")
        else:
            log.append("R3")
        return str(i)

    registry = ToolRegistry()
    register(registry, "read", handler)
    register(registry, "write", handler, False)
    calls = [call(1), call(2), call(3, "write"), call(4)]
    results = asyncio.run(registry.execute_batch(calls, context()))
    assert peak_reads == 2
    assert log.index("R1-end") < log.index("W1")
    assert log.index("R2-end") < log.index("W1") < log.index("R3")
    assert [r.content for r in results] == ["1", "2", "3", "4"]


def test_recovery_trace_and_pairing(tmp_path):
    async def handler(args, ctx):
        return ctx.session_id

    registry = ToolRegistry()
    register(registry, "read", handler)
    trace = TraceListener(tmp_path)
    session = SessionState("实际")
    bad = ToolCall("bad", "read", {}, "{")
    mock = MockLLMClient([{}, make_tool_calls_response([bad, call(1)], "checking"),
                          lambda messages, tools: make_text_response("done")])
    events = collect(AgentLoop(mock, registry, listeners=[trace]), session)
    assert len(mock.recorded_calls[0]["messages"]) == 1
    assert len(mock.recorded_calls[1]["messages"]) == 2
    messages = mock.recorded_calls[2]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool"]
    assert [m["tool_call_id"] for m in messages[-2:]] == ["bad", "1"]
    assert "validation" in messages[-2]["content"] and messages[-1]["content"] == "实际"
    assert session.turns[0].final_answer == "done"
    assert SessionState.from_dict(json.loads(json.dumps(session.to_dict()))) == session
    lines = (tmp_path / "实际.jsonl").read_text(encoding="utf-8").splitlines()
    assert events == trace.events == [AgentEvent.from_dict(json.loads(s)) for s in lines]
    assert events[0].event_type == EventType.TURN_START
    assert events[-1].event_type == EventType.TURN_END


def test_timeout_retry_then_partial_failure():
    attempts = []

    async def handler(args, ctx):
        attempts.append(1)
        if len(attempts) == 1:
            raise asyncio.TimeoutError
        return "ok"

    registry = ToolRegistry()
    register(registry, "read", handler)
    session = SessionState("s")
    response = make_tool_calls_response([call(1)])
    mock = MockLLMClient([response, response, RuntimeError("offline")])
    collect(AgentLoop(mock, registry), session)
    turn = session.turns[0]
    assert turn.status == TurnStatus.PARTIAL_FAILED
    assert turn.steps[0].tool_results[0].error_type == ToolErrorType.TRANSIENT_TIMEOUT
    assert turn.steps[1].tool_results[0].ok and len(attempts) == 2


def test_block_and_budget():
    response = make_tool_calls_response([call(1)])
    session = SessionState("s")
    mock = MockLLMClient([response, response, make_text_response("Summary")])
    events = collect(AgentLoop(mock, ToolRegistry(), max_steps_per_turn=2), session)
    assert any(e.event_type == EventType.DOOM_LOOP_BLOCKED for e in events)
    assert session.turns[0].status == TurnStatus.MAX_STEPS_REACHED
    assert session.turns[0].steps[-1].tool_results[0].error_type == ToolErrorType.DOOM_LOOP
    assert mock.recorded_calls[-1]["tools"] is None


def test_retry_limit_and_custom_projection():
    session = SessionState("s")
    mock = MockLLMClient([{}, {}, {}])
    collect(AgentLoop(mock, ToolRegistry()), session,
            lambda s, t: [{"role": "user", "content": s.session_id + t.user_input}])
    assert len(mock.recorded_calls) == 3
    assert mock.recorded_calls[0]["messages"][0]["content"] == "squestion"
    assert session.turns[0].status == TurnStatus.FAILED


def test_deadline_cancels_handler():
    cancelled = []

    async def handler(args, ctx):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    registry = ToolRegistry()
    register(registry, "read", handler)
    ctx = context()
    ctx.timeout_sec = 0.02
    result = asyncio.run(registry.execute_one(call(1), ctx))
    assert cancelled and result.error_type == ToolErrorType.TRANSIENT_TIMEOUT


def test_interrupted_after_tool_commit():
    async def handler(args, ctx):
        return "done"

    session = SessionState("s")
    registry = ToolRegistry()
    register(registry, "write", handler, False)
    mock = MockLLMClient([make_tool_calls_response([call(1, "write")])])

    async def run():
        stream = AgentLoop(mock, registry).run_turn(session, "go", context())
        async for event in stream:
            if event.event_type == EventType.TOOL_END:
                await stream.aclose()
                break

    asyncio.run(run())
    assert session.turns[0].status == TurnStatus.PARTIAL_FAILED


def test_before_turn_hook_emits_compaction_event():
    session = SessionState("s")
    mock = MockLLMClient([make_text_response("ready")])
    events = collect(
        AgentLoop(mock, ToolRegistry(), before_turn_hook=lambda state: True), session
    )
    assert events[1].event_type == EventType.CONTEXT_COMPACTED
