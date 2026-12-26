"""Small application facade assembling runtime, storage, tools, and tracing."""

from pathlib import Path
from typing import Any, AsyncIterator

from .context import ContextManager
from .loop import AgentLoop
from .session import FileSessionStore, SessionManager, SessionStore
from .tools.builtin import create_default_registry
from .tracer import TraceListener
from .types import AgentEvent, EventListener, EventType, LLMClient, ToolContext, Turn, TurnStatus


class MiniAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        root_dir: Path = Path("."),
        *,
        sessions: SessionManager | None = None,
        context_manager: ContextManager | None = None,
        registry=None,
        trace_listener: TraceListener | None = None,
        extra_listeners: list[EventListener] | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.data_dir = root_dir / "data"
        self.docs_dir = self.data_dir / "docs"
        if not self.docs_dir.exists():
            self.docs_dir = Path(__file__).resolve().parents[2] / "data" / "docs"
        self.sessions = sessions or SessionManager(FileSessionStore(self.data_dir / "sessions"))
        self.context = context_manager or ContextManager()
        self.registry = registry or create_default_registry()
        self.trace = trace_listener or TraceListener(self.data_dir / "traces")
        self.llm_client = llm_client
        self.loop = AgentLoop(
            llm_client, self.registry, listeners=[self.trace, *(extra_listeners or [])],
            before_turn_hook=lambda state: self.context.maybe_compact(state, self.llm_client),
        )

    async def stream_chat(self, session_id: str, user_input: str) -> AsyncIterator[AgentEvent]:
        async with self.sessions.get_lock(session_id):
            state = await self.sessions.get_or_create(session_id)
            limit = self.context.check_session_limit(state)
            if limit:
                turn_id = state.turns[-1].turn_id + 1 if state.turns else 1
                turn = Turn(turn_id, user_input, status=TurnStatus.FAILED,
                            error_message=limit)
                state.turns.append(turn)
                error = AgentEvent(EventType.ERROR, session_id, turn_id, payload={"error": limit})
                end = AgentEvent(EventType.TURN_END, session_id, turn_id,
                                 payload={"status": turn.status.value,
                                          "error_message": limit})
                self.trace.on_event(error)
                self.trace.on_event(end)
                try:
                    yield error
                    yield end
                finally:
                    await self.sessions.save(state)
                return
            tool_ctx = ToolContext(session_id, self.data_dir, self.docs_dir)
            try:
                async for event in self.loop.run_turn(
                    state, user_input, tool_ctx,
                    message_builder=self.context.build_messages,
                ):
                    yield event
            finally:
                await self.sessions.save(state)

    async def chat(self, session_id: str, user_input: str) -> Turn:
        turn_id: int | None = None
        async for _ in self.stream_chat(session_id, user_input):
            event = _
            if event.event_type == EventType.TURN_END:
                turn_id = event.turn_id
        state = await self.sessions.get_or_create(session_id)
        turn = next((item for item in state.turns if item.turn_id == turn_id), None)
        if turn is None:
            raise RuntimeError("Turn did not produce a result")
        return turn
