import asyncio
import json
from pathlib import Path

import pytest

from mini_agent.context import ContextManager
from mini_agent.llm.mock import MockLLMClient, make_text_response
from mini_agent.session import FileSessionStore, InMemorySessionStore, SessionManager
from mini_agent.tools.builtin import create_default_registry
from mini_agent.types import (
    SessionState, StepRecord, ToolCall, ToolContext, ToolErrorType, ToolResult, Turn,
    TurnStatus,
)


def ctx(tmp_path, sid="window1"):
    docs = Path(__file__).parents[1] / "data" / "docs"
    return ToolContext(sid, tmp_path / "data", docs)


def run_tool(registry, name, args, context):
    return asyncio.run(registry.execute_one(ToolCall("c", name, args), context))


def test_todo_ids_receipts_and_session_isolation(tmp_path):
    registry = create_default_registry()
    c = ctx(tmp_path)
    first = run_tool(registry, "todo", {"action": "add", "title": "one"}, c)
    second = run_tool(registry, "todo", {"action": "add", "title": "two"}, c)
    deleted = run_tool(registry, "todo", {"action": "delete", "id": "T1"}, c)
    third = run_tool(registry, "todo", {"action": "add", "title": "three"}, c)
    assert "T1" in first.content and "T2" in second.content and "T3" in third.content
    assert "Deleted T1" in deleted.content and "T2 two" in deleted.content
    other = run_tool(registry, "todo", {"action": "list"}, ctx(tmp_path, "window2"))
    assert other.content.endswith("none")
    assert "session_id" not in json.dumps(registry.get_openai_schemas())


def test_calculator_safe_and_rejects_injection(tmp_path):
    reg = create_default_registry()
    c = ctx(tmp_path)
    assert run_tool(reg, "calculator", {"expression": "max(2, 3) ** 2 + round(1.2)"}, c).content == "10"
    assert "Division by zero" in run_tool(reg, "calculator", {"expression": "1/0"}, c).content
    assert "Unsupported" in run_tool(reg, "calculator", {"expression": "__import__('os')"}, c).content


def test_search_read_and_path_traversal(tmp_path):
    reg = create_default_registry()
    c = ctx(tmp_path)
    found = run_tool(reg, "search", {"query": "周报"}, c)
    assert "weekly_report_template.md" in found.content
    read = run_tool(reg, "read_docs", {"filename": "weekly_report_template.md"}, c)
    assert "本周完成" in read.content
    bad = run_tool(reg, "read_docs", {"filename": "../project_notes.md"}, c)
    assert not bad.ok and bad.error_type == ToolErrorType.EXECUTION


def test_session_file_round_trip_restart_and_lock_isolation(tmp_path):
    async def scenario():
        directory = tmp_path / "sessions"
        manager = SessionManager(FileSessionStore(directory))
        registry = create_default_registry()
        c1 = ctx(tmp_path, "window1")
        todo = await registry.execute_one(
            ToolCall("todo1", "todo", {"action": "add", "title": "拿外套"}), c1
        )
        assert todo.ok and "T1" in todo.content
        one = await manager.get_or_create("window1")
        two = await manager.get_or_create("window2")
        one.turns.append(Turn(1, "北京天气", final_answer="今天晴，3到12度"))
        two.turns.append(Turn(1, "周报", final_answer="模板已找到"))
        await manager.save(one)
        await manager.save(two)
        lock1, lock2 = manager.get_lock("window1"), manager.get_lock("window2")
        assert lock1 is manager.get_lock("window1") and lock1 is not lock2
        await lock1.acquire()
        try:
            await asyncio.wait_for(lock2.acquire(), 0.1)
            lock2.release()
        finally:
            lock1.release()
        restarted = SessionManager(FileSessionStore(directory))
        restored = await restarted.get_or_create("window1")
        other = await restarted.get_or_create("window2")
        assert restored.turns[0].final_answer == "今天晴，3到12度"
        assert other.turns[0].final_answer == "模板已找到"
        restored_todos = await registry.execute_one(
            ToolCall("list1", "todo", {"action": "list"}), ctx(tmp_path, "window1")
        )
        other_todos = await registry.execute_one(
            ToolCall("list2", "todo", {"action": "list"}), ctx(tmp_path, "window2")
        )
        assert "T1 拿外套" in restored_todos.content
        assert other_todos.content.endswith("none")
        assert await restarted.list_sessions() == ["window1", "window2"]
    asyncio.run(scenario())


def test_session_id_rejects_traversal(tmp_path):
    store = FileSessionStore(tmp_path)
    with pytest.raises(ValueError):
        store.save(SessionState("../escape"))


def test_weather_followup_and_tool_chain(tmp_path):
    registry = create_default_registry()
    weather = run_tool(registry, "weather", {"city": "北京", "date": "today"}, ctx(tmp_path))
    assert "3–12°C" in weather.content and "卫衣" in weather.content
    # The natural-language follow-up is answered from the exact returned weather detail.
    assert "建议穿卫衣" in weather.content
    template = run_tool(registry, "search", {"query": "周报"}, ctx(tmp_path))
    assert "weekly_report_template.md" in template.content
    todo = run_tool(registry, "todo", {"action": "add",
                    "title": "周报模板要点：本周完成、数据结果、问题风险、下周计划"}, ctx(tmp_path))
    assert "T1" in todo.content and "下周计划" in todo.content


def test_weather_detail_is_projected_for_pure_followup():
    manager = ContextManager()
    state = SessionState("s", [
        Turn(1, "查北京天气", final_answer="北京今天3–12°C，建议穿卫衣或外套。")
    ])
    messages = manager.build_messages(state, Turn(2, "穿卫衣够吗？"))
    assert messages[-2]["content"] == "北京今天3–12°C，建议穿卫衣或外套。"
    assert messages[-1]["content"] == "穿卫衣够吗？"


def test_context_projection_summary_and_partial_failure():
    manager = ContextManager()
    historical = Turn(1, "old", [StepRecord(1, "secret historical thought", [], [])],
                      final_answer="old answer", status=TurnStatus.PARTIAL_FAILED)
    current = Turn(2, "now", [StepRecord(1, "current reasoning", [], [])])
    state = SessionState("s", [historical], summary="background", compacted_until_turn=0)
    messages = manager.build_messages(state, current)
    assert messages[0]["role"] == "system"
    assert sum(m["role"] == "system" for m in messages) == 1
    assert "historical thought" not in json.dumps(messages)
    assert "current reasoning" in json.dumps(messages)
    assert any("already have succeeded" in m["content"] for m in messages
               if m["role"] == "assistant")
    assert historical.final_answer == "old answer"


class FixedEstimator:
    def __init__(self, value, compact_value=None):
        self.value = value
        self.compact_value = compact_value
    def estimate_messages(self, messages):
        return self.compact_value if self.compact_value is not None and len(messages) <= 5 else self.value


def test_watermarks_noop_then_compact_and_slide():
    manager = ContextManager(max_tokens=100, high_watermark_ratio=.75,
                             low_watermark_ratio=.4, keep_recent_k=1,
                             estimator=FixedEstimator(20))
    state = SessionState("s", [Turn(i, f"turn {i}") for i in range(1, 5)])
    before = (state.summary, state.compacted_until_turn, state.masked_until_turn)
    assert not asyncio.run(manager.maybe_compact(state))
    assert before == (state.summary, state.compacted_until_turn, state.masked_until_turn)
    manager.estimator = FixedEstimator(90, 20)
    assert asyncio.run(manager.maybe_compact(state))
    assert state.compacted_until_turn == 3 and state.masked_until_turn == 3
    assert state.summary and state.summary.count("用户偏好") == 1
    # Simulate projection dropping below low watermark during the slide window.
    manager.estimator = FixedEstimator(20)
    summary = state.summary
    assert not asyncio.run(manager.maybe_compact(state))
    assert state.summary == summary


def test_llm_summary_failure_fallback_and_empty_compactable():
    manager = ContextManager(max_tokens=50, high_watermark_ratio=.5,
                             low_watermark_ratio=.2, keep_recent_k=3,
                             estimator=FixedEstimator(100))
    state = SessionState("s", [Turn(1, "only huge recent turn")])
    broken = MockLLMClient([RuntimeError("offline")])
    assert asyncio.run(manager.maybe_compact(state, broken))
    assert state.compacted_until_turn == 1
    assert all(slot in state.summary for slot in
               ["用户偏好", "关键事实与实体ID", "已完成操作", "待跟进事项"])
    assert state.turns[0].user_input == "only huge recent turn"


def test_call_result_pairing_survives_projection_and_mask():
    call = ToolCall("id-1", "read", {"filename": "x"})
    result = ToolResult("id-1", "read", True, "x" * 500)
    turn = Turn(1, "read", [StepRecord(1, "thought", [call], [result])])
    manager = ContextManager()
    state = SessionState("s", [turn], compacted_until_turn=0, masked_until_turn=1)
    messages = manager.build_messages(state, Turn(2, "next"))
    assert messages[2]["tool_calls"][0]["id"] == "id-1"
    assert messages[3]["tool_call_id"] == "id-1"
    assert messages[3]["content"] == "[Older tool output masked]"
    assert manager.check_session_limit(SessionState("s", [Turn(i, "") for i in range(50)]))
