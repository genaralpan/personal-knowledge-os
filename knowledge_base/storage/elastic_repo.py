"""Elasticsearch BM25 stub（生产切换）。

未来用 elasticsearch-py 实现 ``BM25Store``，替换 ``BM25LocalStore``，
复用 evaluate_where 的过滤语义。
"""
from __future__ import annotations

from knowledge_base.embedding.bm25_store import BM25Store

_MSG = "ElasticBM25Store 尚未实现，当前使用 BM25LocalStore。"


class ElasticBM25Store(BM25Store):
    def __init__(self, hosts: list[str], api_key: str | None = None):
        raise NotImplementedError(_MSG)

    def add(self, collection, ids, documents, metadatas): raise NotImplementedError(_MSG)
    def search(self, collection, query, where=None, top_k=10): raise NotImplementedError(_MSG)
    def delete(self, collection, ids): raise NotImplementedError(_MSG)
    def rebuild(self, collection): raise NotImplementedError(_MSG)
    def count(self, collection): raise NotImplementedError(_MSG)
