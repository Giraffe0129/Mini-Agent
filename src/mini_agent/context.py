"""Stable model projection and bounded, turn-aligned history compaction."""

import json
from typing import Any

from .types import LLMClient, SessionState, StepRecord, TokenEstimator, Turn, TurnStatus


SYSTEM_PROMPT = (
    "You are a helpful assistant. Memory authority, highest first: live tool results "
    "override recent raw conversation, which overrides historical summaries. For live "
    "state such as todos, always query tools. Never infer current state from a summary."
)


class Utf8TokenEstimator:
    def estimate_messages(self, messages: list[dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            text = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
            total += len(text.encode("utf-8")) // 3 + 4
        return total


class ContextManager:
    def __init__(
        self,
        max_tokens: int = 4000,
        high_watermark_ratio: float = 0.75,
        low_watermark_ratio: float = 0.40,
        keep_recent_k: int = 3,
        max_turns_per_session: int = 50,
        estimator: TokenEstimator | None = None,
    ) -> None:
        if not 0 <= low_watermark_ratio < high_watermark_ratio <= 1:
            raise ValueError("Watermarks must satisfy 0 <= low < high <= 1")
        self.max_tokens = max_tokens
        self.high = max_tokens * high_watermark_ratio
        self.low = max_tokens * low_watermark_ratio
        self.keep_recent_k = max(1, keep_recent_k)
        self.max_turns_per_session = max_turns_per_session
        self.estimator = estimator or Utf8TokenEstimator()

    def _turn_messages(self, turn: Turn, masked: bool, current: bool) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "user", "content": turn.user_input}]
        for step in turn.steps:
            thought = step.thought if current else None
            calls = [{
                "id": call.id, "type": "function",
                "function": {"name": call.name,
                             "arguments": call.raw_arguments or json.dumps(
                                 call.arguments, ensure_ascii=False)},
            } for call in step.tool_calls]
            if calls:
                messages.append({"role": "assistant", "content": thought, "tool_calls": calls})
            elif thought:
                messages.append({"role": "assistant", "content": thought})
            for result in step.tool_results:
                text = result.content
                if masked and len(text) > 100:
                    text = "[Older tool output masked]"
                if not result.ok:
                    text = f"{result.error_type.value}: {text}"
                messages.append({"role": "tool", "tool_call_id": result.tool_call_id,
                                 "content": text})
        if turn.final_answer:
            answer = turn.final_answer
            if turn.status == TurnStatus.PARTIAL_FAILED:
                answer += " (Some tool actions may already have succeeded. Check live state before repeating.)"
            messages.append({"role": "assistant", "content": answer})
        elif turn.status == TurnStatus.PARTIAL_FAILED:
            messages.append({"role": "assistant", "content":
                             "Some tool actions may already have succeeded. Check live state before repeating."})
        return messages

    def build_messages(self, state: SessionState, current_turn: Turn) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if state.summary:
            messages.extend([
                {"role": "user", "content":
                 "[历史对话摘要（仅作背景参考，实时待办等状态以工具返回为准）]\n" + state.summary},
                {"role": "assistant", "content": "明白，我将基于上述背景继续为你服务。"},
            ])
        for turn in state.turns:
            if turn.turn_id > state.compacted_until_turn:
                messages.extend(self._turn_messages(
                    turn, turn.turn_id <= state.masked_until_turn, current=False))
        messages.extend(self._turn_messages(current_turn, False, current=True))
        return messages

    def check_session_limit(self, state: SessionState) -> str | None:
        if len(state.turns) >= self.max_turns_per_session:
            return f"Session reached the {self.max_turns_per_session}-turn limit."
        return None

    def _rule_summary(self, old: str, turns: list[Turn]) -> str:
        facts = ([f"既有摘要：{old}"] if old else [])
        facts.extend(f"用户事项：{t.user_input}" for t in turns)
        answers = [f"结果：{t.final_answer}" for t in turns if t.final_answer]
        return (
            f"用户偏好：沿用已表达的偏好。\n"
            f"关键事实与实体ID：{'; '.join(facts) or '无新增'}\n"
            f"已完成操作：{'; '.join(answers) or '无明确记录'}\n"
            f"待跟进事项：检查历史中尚未完成的事项。"
        )

    async def _summarize(self, old: str, turns: list[Turn], client: LLMClient | None) -> str:
        if client is not None:
            try:
                payload = json.dumps([t.to_dict() for t in turns], ensure_ascii=False)
                response = await client.complete([
                    {"role": "system", "content":
                     "Merge the old summary and supplied turns into concise Chinese with exactly these slots: 用户偏好 / 关键事实与实体ID / 已完成操作 / 待跟进事项."},
                    {"role": "user", "content": f"旧摘要：{old}\n新增回合：{payload}"},
                ], tools=None)
                text = response["choices"][0]["message"]["content"]
                if isinstance(text, str) and text.strip():
                    return text.strip()
            except Exception:
                pass
        return self._rule_summary(old, turns)

    async def maybe_compact(
        self, state: SessionState, llm_client: LLMClient | None = None
    ) -> bool:
        empty = Turn(0, "")
        estimate = self.estimator.estimate_messages(self.build_messages(state, empty))
        uncompacted = [t for t in state.turns if t.turn_id > state.compacted_until_turn]
        if estimate < self.high and len(uncompacted) < self.max_turns_per_session:
            return False
        changed = False
        while uncompacted and estimate > self.low:
            keep = self.keep_recent_k
            compactable = uncompacted[:-keep] if len(uncompacted) > keep else []
            if not compactable:
                compactable = uncompacted[:-1] if len(uncompacted) > 1 else list(uncompacted)
            if not compactable:
                break
            new_summary = await self._summarize(state.summary, compactable, llm_client)
            boundary = compactable[-1].turn_id
            state.summary = new_summary
            state.compacted_until_turn = boundary
            state.masked_until_turn = max(state.masked_until_turn, boundary)
            changed = True
            uncompacted = [t for t in state.turns if t.turn_id > boundary]
            estimate = self.estimator.estimate_messages(self.build_messages(state, empty))
        return changed
