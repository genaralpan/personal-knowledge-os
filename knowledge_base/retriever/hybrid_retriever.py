"""混合检索：向量 + BM25 双路召回，RRF 倒数排名融合，可选聊天时间衰减。"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Iterable

from loguru import logger

from knowledge_base.embedding.bm25_store import BM25Store
from knowledge_base.embedding.embedder import Embedder
from knowledge_base.embedding.vector_store import VectorStore
from knowledge_base.models.chunk import Hit


def rrf_fusion(hit_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion: score(d) = Σ 1/(k + rank_r(d))。

    输入多路召回结果（每路已按相关性排好、含 rank），输出融合后的 Hit 列表（按融合分降序）。
    """
    scores: dict[str, float] = {}
    content: dict[str, str] = {}
    meta: dict[str, dict] = {}
    for hits in hit_lists:
        for h in hits:
            rank = h.rank if h.rank else 99
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + 1.0 / (k + rank)
            content[h.chunk_id] = h.content
            meta[h.chunk_id] = h.meta
    fused = [
        Hit(chunk_id=cid, content=content[cid], score=s, meta=meta[cid], source="hybrid")
        for cid, s in scores.items()
    ]
    fused.sort(key=lambda h: -h.score)
    return fused


def apply_time_decay(hits: list[Hit], lam: float, now: datetime | None = None) -> list[Hit]:
    """对聊天 chunk 施加时间衰减：score *= exp(-λ·age_days)，近期会话加权。

    age 取自 meta.end_ts（epoch 秒）。无该字段的 hit 不衰减。
    """
    if lam <= 0:
        return hits
    now_ts = (now or datetime.now()).timestamp()
    for h in hits:
        end = h.meta.get("end_ts")
        if isinstance(end, (int, float)) and end > 0:
            age_days = max(0.0, (now_ts - end) / 86400.0)
            h.score *= math.exp(-lam * age_days)
    hits.sort(key=lambda h: -h.score)
    return hits


class HybridRetriever:
    """向量 + BM25 混合检索器。"""

    def __init__(self, embedder: Embedder, vector_store: VectorStore, bm25_store: BM25Store, cfg):
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.vector_top_k = cfg.vector_top_k
        self.bm25_top_k = cfg.bm25_top_k
        self.final_top_k = cfg.final_top_k
        self.rrf_k = cfg.rrf_k
        self.time_decay_lambda = cfg.time_decay_lambda

    def retrieve(
        self,
        query: str,
        collection: str,
        where: dict | None = None,
        apply_decay: bool = False,
        now: datetime | None = None,
    ) -> list[Hit]:
        q_emb = self.embedder.embed_query(query)
        v_hits = self.vector_store.search(collection, q_emb, where, self.vector_top_k)
        b_hits = self.bm25_store.search(collection, query, where, self.bm25_top_k)
        logger.debug("召回 {} | vector={} bm25={}", collection, len(v_hits), len(b_hits))
        fused = rrf_fusion([v_hits, b_hits], k=self.rrf_k)
        if apply_decay:
            fused = apply_time_decay(fused, self.time_decay_lambda, now)
        return fused[: self.final_top_k]
