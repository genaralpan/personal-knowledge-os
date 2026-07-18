"""主题抽取 stub（LLM 增强索引）。

未来：对每个 chunk 调用 LLM 抽取 3-5 个主题标签，写入 chunk.topics，用于过滤与召回增强。
"""
from __future__ import annotations

from knowledge_base.models.chunk import Chunk


def extract_topics(chunk: Chunk, llm=None) -> list[str]:
    """抽取主题标签（stub）。"""
    raise NotImplementedError(
        "主题抽取尚未实现。计划用 LLM 产出主题标签写入 chunk.topics。"
    )
