"""聊天检索器：复用 HybridRetriever，固定 collection=chat，默认开启时间衰减。"""
from __future__ import annotations

from knowledge_base.models.chunk import Hit
from knowledge_base.retriever.hybrid_retriever import HybridRetriever
from knowledge_base.retriever.metadata_filter import ChatFilter, build_chat_where


class ChatRetriever:
    def __init__(self, hybrid: HybridRetriever):
        self.hybrid = hybrid

    def retrieve(self, query: str, filters: ChatFilter | None = None) -> list[Hit]:
        where = build_chat_where(filters)
        return self.hybrid.retrieve(query, "chat", where, apply_decay=True)
