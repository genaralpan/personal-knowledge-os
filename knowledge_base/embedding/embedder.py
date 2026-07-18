"""Embedder：向量化抽象。

- ``LocalSentenceEmbedder``：本地 BGE（sentence-transformers），默认，离线零 key。
- ``OpenAICompatibleEmbedder``：任意 OpenAI 兼容 embedding 服务（硅基流动/OpenAI/通义）。
- ``build_embedder``：按配置工厂构造。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from loguru import logger


class Embedder(ABC):
    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


class LocalSentenceEmbedder(Embedder):
    """本地 sentence-transformers 模型（默认 BGE）。"""

    def __init__(self, model_name: str, dim: int | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        logger.info("加载本地 embedding 模型: {}", model_name)
        self._model = SentenceTransformer(model_name)
        # 兼容新旧 sentence-transformers 方法名
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension"
        )
        actual = get_dim()
        self._dim = dim or actual
        if dim and dim != actual:
            logger.warning(
                "配置 dim={} 与模型实际维度 {} 不一致，已采用配置值。请确认或重建索引。",
                dim,
                actual,
            )
        self._batch = batch_size

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embs = self._model.encode(
            texts,
            batch_size=self._batch,
            normalize_embeddings=True,  # BGE 推荐 L2 归一化后用点积/余弦
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embs.tolist()


class OpenAICompatibleEmbedder(Embedder):
    """OpenAI 兼容 embedding API。"""

    def __init__(self, base_url: str, api_key: str, model: str, dim: int, batch_size: int = 64):
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._model = model
        self._dim = dim
        self._batch = batch_size

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            batch = texts[i : i + self._batch]
            resp = self._client.embeddings.create(input=batch, model=self._model)
            # 按 index 排序，确保顺序与输入一致
            data = sorted(resp.data, key=lambda d: d.index)
            out.extend(d.embedding for d in data)
        return out


def build_embedder(cfg) -> Embedder:
    """根据 settings.embedding 选择实现。"""
    emb_cfg = cfg.embedding
    if emb_cfg.provider == "local":
        return LocalSentenceEmbedder(emb_cfg.local_model, emb_cfg.dim, emb_cfg.batch_size)
    if emb_cfg.provider == "api":
        if not emb_cfg.base_url or not emb_cfg.model:
            raise ValueError("EMBEDDING__PROVIDER=api 需配置 base_url 与 model")
        return OpenAICompatibleEmbedder(
            base_url=emb_cfg.base_url,
            api_key=emb_cfg.api_key,
            model=emb_cfg.model,
            dim=emb_cfg.dim,
            batch_size=emb_cfg.batch_size,
        )
    raise ValueError(f"未知 embedding provider: {emb_cfg.provider}")
