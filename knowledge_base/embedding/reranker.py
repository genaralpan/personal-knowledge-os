"""Reranker：重排抽象与实现。

- ``BGECrossEncoderReranker``：本地 BGE cross-encoder（默认，torch 已引入）。
- ``NoopReranker``：关闭重排，按既有 score 返回。
- ``APIReranker``：调用 OpenAI 兼容 /rerank 服务（如硅基流动）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from loguru import logger

from knowledge_base.models.chunk import Hit


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]: ...


class NoopReranker(Reranker):
    """不重排，按当前 score 降序返回 top_k。"""

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        ranked = sorted(hits, key=lambda h: -h.score)
        out = ranked[:top_k]
        for r, h in enumerate(out):
            h.rank = r + 1
        return out


class BGECrossEncoderReranker(Reranker):
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        logger.info("加载本地 reranker 模型: {}", model_name)
        self._ce = CrossEncoder(model_name)

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if not hits:
            return []
        pairs = [(query, h.content) for h in hits]
        scores = self._ce.predict(pairs)
        for h, s in zip(hits, scores):
            h.score = float(s)
        ranked = sorted(hits, key=lambda h: -h.score)
        out = ranked[:top_k]
        for r, h in enumerate(out):
            h.rank = r + 1
        return out


class APIReranker(Reranker):
    """调用兼容 /rerank 的服务（请求体：{model, query, documents, top_n}）。"""

    def __init__(self, base_url: str, api_key: str, model: str):
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        import httpx

        url = f"{self._base_url}/rerank"
        docs = [h.content for h in hits]
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": self._model,
                "query": query,
                "documents": docs,
                "top_n": top_k,
                "return_documents": False,
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", data)
        out: list[Hit] = []
        for item in results:
            idx = item["index"]
            score = float(item.get("relevance_score", item.get("score", 0.0)))
            h = hits[idx]
            h.score = score
            out.append(h)
        out.sort(key=lambda h: -h.score)
        for r, h in enumerate(out):
            h.rank = r + 1
        return out[:top_k]


def build_reranker(cfg) -> Reranker:
    rc = cfg.reranker
    if rc.provider == "noop":
        return NoopReranker()
    if rc.provider == "local":
        return BGECrossEncoderReranker(rc.local_model)
    if rc.provider == "api":
        return APIReranker(rc.api_base_url, rc.api_key, rc.api_model)
    raise ValueError(f"未知 reranker provider: {rc.provider}")
