"""Interactive local CLI and deterministic no-key end-to-end demo."""

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .agent import MiniAgent
from .llm.mock import make_text_response, make_tool_calls_response
from .llm.openai_client import OpenAILLMClient
from .types import ToolCall


class DemoMockLLMClient:
    """Route a compact scripted demo by the current user turn."""

    def __init__(self) -> None:
        self.recorded_calls: list[dict[str, Any]] = []

    async def complete(self, messages: list[dict[str, Any]],
                       tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        self.recorded_calls.append({"messages": messages, "tools": tools})
        user_text = next((m["content"] for m in reversed(messages)
                          if m["role"] == "user" and isinstance(m.get("content"), str)), "")
        last_role = messages[-1]["role"] if messages else ""
        if last_role == "user" and "北京" in user_text and "明天" in user_text:
            return make_tool_calls_response([
                ToolCall("weather1", "weather", {"city": "北京", "date": "tomorrow"}),
                ToolCall("calc1", "calculator", {"expression": "120 + 80"}),
                ToolCall("todo1", "todo", {"action": "add", "title": "明天带外套，预算200元"}),
            ])
        if last_role == "user" and "周报" in user_text and ("模板" in user_text or "搜" in user_text):
            return make_tool_calls_response([
                ToolCall("search1", "search", {"query": "周报"}),
                ToolCall("read1", "read_docs", {"filename": "weekly_report_template.md"}),
                ToolCall("todo2", "todo", {"action": "add", "title": "按周报模板整理本周完成、数据、风险和计划"}),
            ])
        if last_role == "user" and "待办" in user_text and ("列表" in user_text or "查看" in user_text):
            return make_tool_calls_response([ToolCall("list1", "todo", {"action": "list"})])
        if last_role == "user" and "计算" in user_text:
            expression = user_text.split("计算", 1)[1].strip() or "1+1"
            return make_tool_calls_response([ToolCall("calc", "calculator", {"expression": expression})])
        if last_role == "user" and ("天气" in user_text or "搜索" in user_text):
            return make_text_response("请指定城市，或告诉我你想搜索的关键词。")
        if "穿卫衣" in user_text:
            return make_text_response("北京明天约4–13°C，卫衣加一件轻外套更稳妥。")
        if "周报模板" in user_text:
            return make_text_response("我已找到模板，包含完成事项、数据结果、问题风险和下周计划。")
        if "tool_call_id" in json.dumps(messages[-3:], ensure_ascii=False):
            return make_text_response("已完成。需要时我可以继续查看结果。")
        return make_text_response("收到。我可以帮你查天气、计算、搜索文档或管理待办。")


def _print_trace(agent: MiniAgent, session_id: str) -> None:
    events = [e for e in agent.trace.events if e.session_id == session_id]
    for event in events[-12:]:
        print(f"  {event.timestamp} {event.event_type.value} {event.payload}")


async def _demo(root: Path) -> int:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    demo_root = root / "data" / "demo_runs" / run_id
    agent = MiniAgent(DemoMockLLMClient(), demo_root)
    start = time.perf_counter()
    def show_tools(turn) -> None:
        for step in turn.steps:
            for result in step.tool_results:
                print(f"  [{result.tool_name}] {result.content}")

    print("[win1] 查北京明天天气、计算预算并记待办")
    first = await agent.chat("win1", "查北京明天天气，计算120+80并记为待办")
    show_tools(first)
    print(f"  {first.final_answer or '工具步骤已执行'}")
    print("[win2] 搜索并读取周报模板，再记待办")
    second = await agent.chat("win2", "搜索周报模板并读取内容，记到待办")
    show_tools(second)
    print(f"  {second.final_answer or '工具步骤已执行'}")
    print("[win1] 穿卫衣够吗？")
    followup = await agent.chat("win1", "穿卫衣够吗？")
    print(f"  {followup.final_answer}")
    print("[win1] 查看待办列表")
    todos = await agent.chat("win1", "查看待办列表")
    show_tools(todos)
    print(f"  {todos.final_answer or '待办工具已执行'}")
    state1 = await agent.sessions.get_or_create("win1")
    state2 = await agent.sessions.get_or_create("win2")
    list1 = next(r.content for s in reversed(state1.turns) for r in reversed(
        [r for step in s.steps for r in step.tool_results]) if r.tool_name == "todo")
    list2 = next(r.content for s in state2.turns for step in s.steps
                 for r in step.tool_results if r.tool_name == "todo")
    print(f"  隔离检查 win1={list1!r} win2={list2!r}")
    elapsed = time.perf_counter() - start
    events = agent.trace.events
    origin = datetime.fromisoformat(events[0].timestamp) if events else None
    print(f"Trace: {len(events)} events, {elapsed:.2f}s total")
    if origin:
        for event in events[-10:]:
            offset = (datetime.fromisoformat(event.timestamp) - origin).total_seconds()
            print(f"  +{offset:.3f}s {event.event_type.value} turn={event.turn_id}")
    print(f"Sessions: {agent.data_dir / 'sessions'}")
    print(f"Traces: {agent.data_dir / 'traces'}")
    return 0


async def _interactive(agent: MiniAgent, initial: str) -> int:
    current = initial
    print(f"当前窗口：{current}（/switch ID /sessions /trace /exit）")
    while True:
        try:
            user_input = input(f"[{current}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user_input:
            continue
        if user_input == "/exit":
            return 0
        if user_input.startswith("/switch "):
            current = user_input.split(maxsplit=1)[1].strip()
            print(f"已切换到 {current}")
            continue
        if user_input == "/sessions":
            print("\n".join(await agent.sessions.list_sessions()) or "暂无会话")
            continue
        if user_input == "/trace":
            _print_trace(agent, current)
            continue
        async for event in agent.stream_chat(current, user_input):
            if event.event_type.value == "final_answer":
                print(event.payload.get("final_answer", ""))
            elif event.event_type.value == "error":
                print(f"错误：{event.payload.get('error', '')}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Minimal Python Agent")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="Use a deterministic no-key mock")
    mode.add_argument("--demo", action="store_true", help="Run the scripted multi-session demo")
    parser.add_argument("--session", default="main")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.demo:
        return asyncio.run(_demo(args.root))
    client = DemoMockLLMClient() if args.mock else OpenAILLMClient()
    return asyncio.run(_interactive(MiniAgent(client, args.root), args.session))


if __name__ == "__main__":
    raise SystemExit(main())
