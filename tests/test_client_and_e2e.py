import asyncio
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from openai import APITimeoutError, AuthenticationError, RateLimitError

from mini_agent.agent import MiniAgent
from mini_agent.cli import DemoMockLLMClient
from mini_agent.context import ContextManager
from mini_agent.llm.openai_client import OpenAILLMClient
from mini_agent.llm.mock import make_text_response, make_tool_calls_response
from mini_agent.session import FileSessionStore, SessionManager
from mini_agent.types import ToolCall, Turn


def assert_system_prefixes(calls):
    for call in calls:
        messages = call["messages"]
        systems = [i for i, message in enumerate(messages)
                   if message.get("role") == "system"]
        assert len(systems) <= 1
        assert not systems or systems == [0]


def test_openai_retries_rate_limit_and_timeout(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-only")
    response = httpx.Response(429, request=httpx.Request("POST", "https://unit.test"))
    rate_error = RateLimitError("limited", response=response, body={})
    timeout = APITimeoutError(request=httpx.Request("POST", "https://unit.test"))

    class Endpoint:
        def __init__(self):
            self.items = [rate_error, timeout]
            self.calls = 0
        async def create(self, **kwargs):
            self.calls += 1
            if self.items:
                raise self.items.pop(0)
            return type("Response", (), {"model_dump": lambda self: {
                "choices": [{"message": {"reasoning_content": "reason"}}]
            }})()

    endpoint = Endpoint()
    fake = type("Client", (), {})()
    fake.chat = type("Chat", (), {})()
    fake.chat.completions = endpoint
    sleeps = []
    async def sleep(delay):
        sleeps.append(delay)
    monkeypatch.setattr("mini_agent.llm.openai_client.asyncio.sleep", sleep)
    client = OpenAILLMClient(max_retries=2, client=fake)
    result = asyncio.run(client.complete([{"role": "user", "content": "hi"}]))
    assert endpoint.calls == 3 and sleeps == [0.5, 1.0]
    assert result["choices"][0]["message"]["reasoning_content"] == "reason"


def test_openai_auth_failure_is_not_retried(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-only")
    response = httpx.Response(401, request=httpx.Request("POST", "https://unit.test"))
    error = AuthenticationError("unauthorized", response=response, body={})

    class Endpoint:
        calls = 0
        async def create(self, **kwargs):
            self.calls += 1
            raise error
    endpoint = Endpoint()
    fake = type("Client", (), {})()
    fake.chat = type("Chat", (), {})()
    fake.chat.completions = endpoint
    client = OpenAILLMClient(max_retries=3, client=fake)
    with pytest.raises(AuthenticationError):
        asyncio.run(client.complete([]))
    assert endpoint.calls == 1


def test_openai_missing_key_is_clear(monkeypatch):
    monkeypatch.setattr("mini_agent.llm.openai_client.load_dotenv", lambda: False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        OpenAILLMClient()


def test_system_messages_stay_at_prefix_for_retries_and_step_limit():
    system = {"role": "system", "content": "static"}
    tools = ToolCall("c", "unknown", {})
    class Script:
        def __init__(self):
            self.recorded_calls = []
        async def complete(self, messages, tools=None):
            self.recorded_calls.append({"messages": messages, "tools": tools})
            return {} if len(self.recorded_calls) == 1 else make_text_response("ok")
    script = Script()
    async def parse_case():
        from mini_agent.loop import AgentLoop
        from mini_agent.types import SessionState, ToolContext
        from mini_agent.tools.registry import ToolRegistry
        state = SessionState("parse")
        async for _ in AgentLoop(script, ToolRegistry()).run_turn(
            state, "hi", ToolContext("parse", Path("."), Path(".")),
            lambda s, t: [system, {"role": "user", "content": t.user_input}],
        ):
            pass
    asyncio.run(parse_case())
    assert_system_prefixes(script.recorded_calls)

    responses = [make_tool_calls_response([tools]), make_tool_calls_response([tools]),
                 make_text_response("summary")]
    class Steps:
        def __init__(self):
            self.recorded_calls = []
        async def complete(self, messages, tools=None):
            self.recorded_calls.append({"messages": messages, "tools": tools})
            return responses.pop(0)
    steps = Steps()
    async def step_case():
        from mini_agent.loop import AgentLoop
        from mini_agent.types import SessionState, ToolContext
        from mini_agent.tools.registry import ToolRegistry
        async for _ in AgentLoop(steps, ToolRegistry(), max_steps_per_turn=2).run_turn(
            SessionState("limit"), "go", ToolContext("limit", Path("."), Path(".")),
            lambda s, t: [system, {"role": "user", "content": t.user_input}],
        ):
            pass
    asyncio.run(step_case())
    assert_system_prefixes(steps.recorded_calls)


def test_mini_agent_persists_complete_turn_and_serializes_same_session(tmp_path):
    class Client:
        async def complete(self, messages, tools=None):
            await asyncio.sleep(0.005)
            return make_text_response(messages[-1]["content"] + " done")
    agent = MiniAgent(Client(), tmp_path)
    async def scenario():
        first, second = await asyncio.gather(
            agent.chat("same", "one"), agent.chat("same", "two")
        )
        assert {first.user_input, second.user_input} == {"one", "two"}
        state = await agent.sessions.get_or_create("same")
        assert len(state.turns) == 2
        restarted = MiniAgent(Client(), tmp_path)
        restored = await restarted.sessions.get_or_create("same")
        assert len(restored.turns) == 2
    asyncio.run(scenario())


def test_mini_agent_compaction_is_traced(tmp_path):
    class Estimator:
        def estimate_messages(self, messages):
            return 100
    class Client:
        async def complete(self, messages, tools=None):
            return make_text_response("ok")
    sessions = SessionManager(FileSessionStore(tmp_path / "data" / "sessions"))
    context = ContextManager(max_tokens=100, high_watermark_ratio=.5,
                             low_watermark_ratio=.2, keep_recent_k=1,
                             estimator=Estimator())
    async def scenario():
        state = await sessions.get_or_create("s")
        state.turns = [Turn(i, "old") for i in range(1, 4)]
        await sessions.save(state)
        agent = MiniAgent(Client(), tmp_path, sessions=sessions, context_manager=context)
        await agent.chat("s", "new")
        assert any(e.event_type.value == "context_compacted" for e in agent.trace.events)
    asyncio.run(scenario())


def test_demo_mock_routes_full_tool_workflow(tmp_path):
    client = DemoMockLLMClient()
    agent = MiniAgent(client, tmp_path)
    async def scenario():
        await agent.chat("win1", "查北京明天天气，计算120+80并记为待办")
        await agent.chat("win2", "搜索周报模板并读取内容，记到待办")
        await agent.chat("win1", "穿卫衣够吗？")
        await agent.chat("win1", "查看待办列表")
        one = await agent.sessions.get_or_create("win1")
        two = await agent.sessions.get_or_create("win2")
        text1 = "\n".join(r.content for t in one.turns for s in t.steps for r in s.tool_results)
        text2 = "\n".join(r.content for t in two.turns for s in t.steps for r in s.tool_results)
        assert "T1" in text1 and "明天带外套" in text1
        assert "T1" in text2 and "周报模板" in text2 and "本周完成" in text2
        assert "拿外套" not in text2
    asyncio.run(scenario())


def test_demo_cli_subprocess(tmp_path):
    root = Path(__file__).parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    result = subprocess.run(
        [sys.executable, "-m", "mini_agent.cli", "--demo", "--root", str(tmp_path)],
        cwd=root, env=env, text=True, encoding="utf-8", capture_output=True, timeout=3,
    )
    assert result.returncode == 0, result.stderr
    assert "[win1]" in result.stdout and "[win2]" in result.stdout
    assert "隔离检查" in result.stdout and "Trace:" in result.stdout


@pytest.mark.skipif(not os.getenv("LLM_API_KEY"), reason="LLM_API_KEY not set")
def test_real_api_smoke():
    async def scenario():
        response = await OpenAILLMClient().complete([
            {"role": "user", "content": "Reply with the single word OK."}
        ])
        assert response["choices"]
    asyncio.run(scenario())
