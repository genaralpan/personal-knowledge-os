"""问题改写：结合历史做指代消解，输出独立可检索的查询。"""
from __future__ import annotations

from loguru import logger

from knowledge_base.llm.base import LLMProvider
from knowledge_base.llm.memory import ConversationMemory

_SYSTEM = (
    "你是查询改写助手。结合对话历史，把用户最新问题改写为一个独立、完整、可用于知识检索的中文查询："
    "补全省略的主语/实体、消解指代（如“他/那个/上次说的”）、保留时间等关键约束。"
    "只输出改写后的查询本身，不要任何解释、引号或前后缀。"
)


class QueryRewriter:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def rewrite(self, question: str, memory: ConversationMemory | None = None) -> str:
        history = memory.render() if memory and memory.turns else ""
        parts = []
        if history:
            parts.append(f"对话历史:\n{history}\n")
        parts.append(f"最新问题: {question}\n改写后的查询:")
        try:
            out = self.llm.chat(_SYSTEM, "\n".join(parts), temperature=0.0)
        except Exception as e:  # noqa: BLE001
            logger.warning("查询改写失败，使用原问题: {}", e)
            return question
        cleaned = out.strip().strip("\"'「」“”").splitlines()[0].strip() if out else ""
        return cleaned or question
