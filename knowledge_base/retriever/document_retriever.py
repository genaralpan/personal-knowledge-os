"""文档检索器：复用 HybridRetriever，固定 collection=document（首版复用混合检索）。"""
from __future__ import annotations

from knowledge_base.models.chunk import Hit
from knowledge_base.retriever.hybrid_retriever import HybridRetriever
from knowledge_base.retriever.metadata_filter import DocFilter, build_doc_where


class DocumentRetriever:
    def __init__(self, hybrid: HybridRetriever):
        self.hybrid = hybrid

    def retrieve(self, query: str, filters: DocFilter | None = None) -> list[Hit]:
        where = build_doc_where(filters)
        # 文档无时间衰减
        return self.hybrid.retrieve(query, "document", where, apply_decay=False)
