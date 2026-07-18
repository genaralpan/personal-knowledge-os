"""摘要生成 stub（LLM 增强索引）。

未来：对长文档/长会话生成摘要 chunk（summary），与原文一并索引，提升宏观问题召回。
"""
from __future__ import annotations

from knowledge_base.models.chunk import Chunk


def summarize(chunk: Chunk, llm=None) -> str:
    """生成摘要（stub）。"""
    raise NotImplementedError(
        "摘要生成尚未实现。计划用 LLM 产出摘要，写入 chunk.summary 并额外索引。"
    )
