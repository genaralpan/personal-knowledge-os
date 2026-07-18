"""端到端问答编排：改写 → 意图路由 → 混合检索 → 重排 → 上下文 → LLM → 引用。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from loguru import logger

from knowledge_base.llm.memory import ConversationMemory
from knowledge_base.models.chunk import Hit
from knowledge_base.runtime import Container

Intent = Literal["chat", "document", "both"]

# 意图路由关键词（规则版；命中不了走 both）
_CHAT_HINTS = ("群", "聊天", "谁说", "谁发", "说过", "讨论", "群里", "那天", "上周", "昨天", "私聊", "微信")
_DOC_HINTS = ("文档", "pdf", "PDF", "word", "excel", "第几页", "文件", "手册", "说明", "规范")


def classify(question: str) -> Intent:
    c = sum(1 for k in _CHAT_HINTS if k in question)
    d = sum(1 for k in _DOC_HINTS if k in question)
    if c > d and c > 0:
        return "chat"
    if d > c and d > 0:
        return "document"
    return "both"


@dataclass
class AnswerResult:
    answer: str
    rewritten_query: str
    citations: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    intent: Intent = "both"


def answer(
    container: Container,
    question: str,
    memory: ConversationMemory | None = None,
    intent: Intent | None = None,
) -> AnswerResult:
    """执行完整问答管线。"""
    memory = memory or ConversationMemory()

    # 1. 问题改写（指代消解）
    rewritten = container.rewriter.rewrite(question, memory)
    logger.info("改写: {} -> {}", question, rewritten)

    # 2. 意图路由
    route = intent or classify(question)
    logger.info("意图: {}", route)

    # 3. 检索
    hits: list[Hit] = []
    if route in ("chat", "both"):
        hits += container.chat_retriever.retrieve(rewritten)
    if route in ("document", "both"):
        hits += container.document_retriever.retrieve(rewritten)

    # 4. 重排
    top_k = container.cfg.reranker.top_k
    hits = container.reranker.rerank(rewritten, hits, top_k)

    # 5. 上下文构建
    context, used = container.context_builder.build(hits)

    # 6. 生成回答
    if not used:
        ans = "根据现有知识库未检索到相关内容，无法确定。请先导入对应数据后再试。"
    else:
        try:
            ans = container.generator.generate(rewritten, context, memory)
        except Exception as e:  # noqa: BLE001
            logger.warning("LLM 生成失败，优雅降级: {}", e)
            ans = (
                f"已检索到 {len(used)} 条相关内容，但 LLM 生成回答失败：{e}。"
                "请检查 LLM__API_KEY 配置与网络后重试。"
            )

    # 7. 引用
    citations = container.citation.format(used)

    # 8. 记忆
    memory.append(question, ans)

    return AnswerResult(
        answer=ans, rewritten_query=rewritten, citations=citations, hits=used, intent=route
    )
