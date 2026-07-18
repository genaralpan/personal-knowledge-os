"""对话记忆：滑动窗口，按 session 维护（CLI 单会话；API 多会话由外层 dict 管理）。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConversationMemory:
    max_turns: int = 6
    turns: list[tuple[str, str]] = field(default_factory=list)  # (question, answer)

    def append(self, question: str, answer: str) -> None:
        self.turns.append((question, answer))
        while len(self.turns) > self.max_turns:
            self.turns.pop(0)

    def render(self) -> str:
        if not self.turns:
            return ""
        lines = []
        for q, a in self.turns:
            lines.append(f"用户: {q}")
            lines.append(f"助手: {a}")
        return "\n".join(lines)

    def clear(self) -> None:
        self.turns.clear()
