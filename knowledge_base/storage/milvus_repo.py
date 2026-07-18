"""Milvus 向量库 stub（生产切换）。

未来用 pymilvus 实现 ``VectorStore``，替换 ``ChromaVectorStore``。
collection 命名、metadata 过滤语义保持一致。
"""
from __future__ import annotations

from knowledge_base.embedding.vector_store import VectorStore

_MSG = "MilvusVectorStore 尚未实现，当前使用 ChromaVectorStore。"


class MilvusVectorStore(VectorStore):
    def __init__(self, uri: str, token: str | None = None):
        raise NotImplementedError(_MSG)

    def add(self, collection, ids, embeddings, documents, metadatas): raise NotImplementedError(_MSG)
    def delete(self, collection, ids): raise NotImplementedError(_MSG)
    def search(self, collection, query_embedding, where=None, top_k=10): raise NotImplementedError(_MSG)
    def count(self, collection): raise NotImplementedError(_MSG)
    def get_or_create_collection(self, name): raise NotImplementedError(_MSG)
