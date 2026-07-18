"""回答生成：基于检索上下文，要求只依据资料作答并标注来源编号。"""
from __future__ import annotations

from knowledge_base.llm.base import LLMProvider
from knowledge_base.llm.memory import ConversationMemory

_SYSTEM = (
    "你是企业知识中台的问答助手。请严格基于下方「参考资料」回答用户问题，"
    "并在引用到某段资料的句子末尾用 [编号] 标注来源（编号对应资料前的标号）。"
    "若参考资料不足以回答，请直接说明“根据现有资料无法确定”，不要编造。"
    "回答用中文，简洁、有条理。"
)


class AnswerGenerator:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def generate(
        self, question: str, context: str, memory: ConversationMemory | None = None
    ) -> str:
        history = memory.render() if memory and memory.turns else ""
        parts = [f"参考资料:\n{context}"]
        if history:
            parts.append(f"\n对话历史:\n{history}")
        parts.append(f"\n问题: {question}\n请回答:")
        return self.llm.chat(_SYSTEM, "\n".join(parts))
