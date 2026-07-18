"""BM25 关键词索引抽象与本地实现（rank_bm25 + jieba 中文分词）。

语料持久化到 SQLite（经 MetadataRepo.bm25_corpus_*），启动时按 collection 重建内存索引。
where 预过滤：先按 meta 筛候选 id 集合，再在该子集上打分。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from loguru import logger

from knowledge_base.models.chunk import Hit
from knowledge_base.storage.base import MetadataRepo


def evaluate_where(meta: dict[str, Any], where: dict | None) -> bool:
    """评估 chroma 风格 where 子句对单条 meta 是否成立。

    支持：
      {"field": value}                      等值
      {"field": {"$gte": n, "$lte": n}}     范围
      {"field": {"$in": [..]}}              包含
      {"$and": [...]} / {"$or": [...]}      组合
    """
    if not where:
        return True

    for key, cond in where.items():
        if key == "$and":
            if not all(evaluate_where(meta, c) for c in cond):
                return False
        elif key == "$or":
            if not any(evaluate_where(meta, c) for c in cond):
                return False
        else:
            val = meta.get(key)
            if isinstance(cond, dict):
                if "$gte" in cond and not (val is not None and val >= cond["$gte"]):
                    return False
                if "$lte" in cond and not (val is not None and val <= cond["$lte"]):
                    return False
                if "$in" in cond and val not in cond["$in"]:
                    return False
            else:
                if val != cond:
                    return False
    return True


def _tokenize(text: str) -> list[str]:
    import jieba

    return [w for w in jieba.cut_for_search(text or "") if w.strip()]


class BM25Store(ABC):
    @abstractmethod
    def add(self, collection: str, ids: list[str], documents: list[str], metadatas: list[dict]) -> None: ...

    @abstractmethod
    def search(
        self, collection: str, query: str, where: dict | None = None, top_k: int = 10
    ) -> list[Hit]: ...

    @abstractmethod
    def delete(self, collection: str, ids: list[str]) -> None: ...

    @abstractmethod
    def rebuild(self, collection: str) -> None: ...

    @abstractmethod
    def count(self, collection: str) -> int: ...


class BM25LocalStore(BM25Store):
    def __init__(self, repo: MetadataRepo):
        self._repo = repo
        self._corpus: dict[str, list[tuple[str, str, dict]]] = {}
        self._index: dict[str, Any] = {}  # collection -> BM25Okapi
        for c in ("chat", "document"):
            self.rebuild(c)
        logger.info("BM25 本地索引已重建: chat / document")

    def rebuild(self, collection: str) -> None:
        rows = self._repo.bm25_corpus_get(collection)
        self._corpus[collection] = rows
        if rows:
            from rank_bm25 import BM25Okapi

            tokenized = [_tokenize(doc) for _, doc, _ in rows]
            self._index[collection] = BM25Okapi(tokenized)
        else:
            self._index[collection] = None

    def add(
        self, collection: str, ids: list[str], documents: list[str], metadatas: list[dict]
    ) -> None:
        cur = {cid: (doc, meta) for cid, doc, meta in self._corpus.get(collection, [])}
        for cid, doc, meta in zip(ids, documents, metadatas):
            cur[cid] = (doc, meta)
        rows = [(cid, doc, meta) for cid, (doc, meta) in cur.items()]
        self._repo.bm25_corpus_set(collection, rows)
        self.rebuild(collection)

    def delete(self, collection: str, ids: list[str]) -> None:
        if not ids:
            return
        self._repo.bm25_corpus_delete(collection, ids)
        self.rebuild(collection)

    def count(self, collection: str) -> int:
        return len(self._corpus.get(collection, []))

    def search(
        self, collection: str, query: str, where: dict | None = None, top_k: int = 10
    ) -> list[Hit]:
        idx = self._index.get(collection)
        corpus = self._corpus.get(collection, [])
        if not idx or not corpus:
            return []
        # 候选索引（满足 where 的）
        cand = [
            (i, cid, doc, meta)
            for i, (cid, doc, meta) in enumerate(corpus)
            if evaluate_where(meta, where)
        ]
        if not cand:
            return []
        scores = idx.get_scores(_tokenize(query))
        scored = sorted(
            ((float(scores[i]), cid, doc, meta) for i, cid, doc, meta in cand),
            key=lambda x: -x[0],
        )
        hits = [
            Hit(chunk_id=cid, content=doc, score=s, meta=dict(meta), source="bm25")
            for s, cid, doc, meta in scored[:top_k]
            if s > 0
        ]
        for r, h in enumerate(hits):
            h.rank = r + 1
        return hits
