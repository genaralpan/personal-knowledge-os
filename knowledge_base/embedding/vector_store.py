"""向量库抽象与本地 ChromaDB 实现。

两个 collection：``chat``、``document``，天然实现意图路由的物理隔离。
collection 使用 cosine 距离（embedding 已 L2 归一化）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from knowledge_base.models.chunk import Hit


def _to_scalar(v: Any) -> Any:
    """把任意值转为 chroma metadata 可接受的标量（str/int/float/bool）。"""
    if v is None:
        return ""
    if isinstance(v, datetime):
        return v.timestamp()
    if isinstance(v, (list, tuple, set)):
        return "||".join(str(x) for x in v)
    if isinstance(v, dict):
        return "||".join(f"{k}={x}" for k, x in v.items())
    return v


def sanitize_meta_for_index(meta: dict[str, Any]) -> dict[str, Any]:
    """清洗 meta 使其符合 chroma metadata 约束（仅标量）。"""
    return {k: _to_scalar(v) for k, v in (meta or {}).items()}


class VectorStore(ABC):
    @abstractmethod
    def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None: ...

    @abstractmethod
    def delete(self, collection: str, ids: list[str]) -> None: ...

    @abstractmethod
    def search(
        self,
        collection: str,
        query_embedding: list[float],
        where: dict | None = None,
        top_k: int = 10,
    ) -> list[Hit]: ...

    @abstractmethod
    def count(self, collection: str) -> int: ...

    @abstractmethod
    def get_or_create_collection(self, name: str) -> None: ...


class ChromaVectorStore(VectorStore):
    def __init__(self, path: str):
        import chromadb

        Path(path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=path)
        # 预创建两个 collection，cosine 距离
        self._collections: dict[str, Any] = {}
        for name in ("chat", "document"):
            self._collections[name] = self._client.get_or_create_collection(
                name=name, metadata={"hnsw:space": "cosine"}
            )
        logger.info("ChromaDB 已就绪: {}", path)

    def get_or_create_collection(self, name: str) -> None:
        if name not in self._collections:
            self._collections[name] = self._client.get_or_create_collection(
                name=name, metadata={"hnsw:space": "cosine"}
            )

    def _col(self, name: str):
        self.get_or_create_collection(name)
        return self._collections[name]

    def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        if not ids:
            return
        col = self._col(collection)
        col.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=[sanitize_meta_for_index(m) for m in metadatas],
        )

    def delete(self, collection: str, ids: list[str]) -> None:
        if not ids:
            return
        self._col(collection).delete(ids=ids)

    def search(
        self,
        collection: str,
        query_embedding: list[float],
        where: dict | None = None,
        top_k: int = 10,
    ) -> list[Hit]:
        col = self._col(collection)
        if col.count() == 0:
            return []
        res = col.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where or None,
        )
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        hits: list[Hit] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            # cosine 距离 = 1 - 相似度；转为 score（越大越好）
            score = max(0.0, 1.0 - float(dist))
            hits.append(
                Hit(chunk_id=cid, content=doc, score=score, meta=dict(meta or {}), source="vector")
            )
        for r, h in enumerate(hits):
            h.rank = r + 1
        return hits

    def count(self, collection: str) -> int:
        return self._col(collection).count()
