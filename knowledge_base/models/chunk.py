"""Chunk：统一的检索单元，承载文档与聊天两种来源。"""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ChunkType(str, Enum):
    DOCUMENT = "document"
    CONVERSATION = "conversation"


def estimate_tokens(text: str) -> int:
    """粗略 token 估计：中文按字符数，英文按 ~1.6 字符/token 折中。"""
    if not text:
        return 0
    # 简单启发：CJK 字符按 1 计，其余按 0.4
    cjk = sum(1 for c in text if "一" <= c <= "鿿")
    other = len(text) - cjk
    return max(1, int(cjk + other * 0.4))


class Chunk(BaseModel):
    """检索/索引的最小单元。

    meta 用作元数据过滤载体：
      - 聊天 chunk：{chat_id, chat_type, chat_name, start_ts, end_ts, sender_names, msg_ids}
      - 文档 chunk：{doc_id, source_type, title, page, tags}
    """

    id: str
    parent_type: ChunkType
    parent_id: str
    content: str
    tokens: int = 0
    summary: str | None = None  # LLM 增强索引产物（首版留空）
    keywords: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    checksum: str = ""

    def model_post_init(self, __context: Any) -> None:  # noqa: D401
        if not self.tokens:
            self.tokens = estimate_tokens(self.content)


class Hit(BaseModel):
    """统一检索命中结果（向量/BM25 通用）。"""

    chunk_id: str
    content: str
    score: float = 0.0
    meta: dict[str, Any] = Field(default_factory=dict)
    rank: int | None = None  # 在单个召回器内的排名
    source: str = ""  # "vector" | "bm25"
