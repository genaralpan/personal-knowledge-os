"""全局配置：基于 pydantic-settings，从 .env 读取。

嵌套配置使用双下划线分隔，例如 ``LLM__API_KEY`` 映射到 ``settings.llm.api_key``。
启动时若配置了 ``hf_endpoint``，自动注入 ``HF_ENDPOINT`` 环境变量以加速模型下载。
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseModel):
    """对话 LLM（默认 DeepSeek，OpenAI 兼容协议）。"""

    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    chat_model: str = "deepseek-chat"
    temperature: float = 0.3
    request_timeout: float = 120.0
    max_tokens: int = 2048


class EmbeddingSettings(BaseModel):
    """向量化。provider=local 走本地 BGE（零 key）；provider=api 走任意 OpenAI 兼容 embedding 服务。"""

    provider: Literal["local", "api"] = "local"
    # provider=local
    local_model: str = "BAAI/bge-small-zh-v1.5"
    dim: int = 512
    # provider=api
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    batch_size: int = 64


class RerankerSettings(BaseModel):
    """重排。provider=local 本地 BGE；provider=noop 关闭；provider=api 走 API 重排。"""

    provider: Literal["local", "noop", "api"] = "local"
    # provider=local
    local_model: str = "BAAI/bge-reranker-base"
    top_k: int = 8
    # provider=api
    api_base_url: str = ""
    api_key: str = ""
    api_model: str = ""


class RetrievalSettings(BaseModel):
    """混合检索参数。"""

    vector_top_k: int = 20
    bm25_top_k: int = 20
    final_top_k: int = 8
    rrf_k: int = 60
    time_decay_lambda: float = 0.01  # 聊天时间衰减（每天）


class ConversationSettings(BaseModel):
    """会话语义重构参数。"""

    gap_minutes: int = 30  # 超过此间隔开新会话
    max_tokens: int = 800  # 单 chunk 上限，超出再切


class StorageSettings(BaseModel):
    """本地存储路径。"""

    chroma_path: str = "data/chroma"
    sqlite_path: str = "data/metadata.db"
    object_store_path: str = "data/objects"


class Settings(BaseSettings):
    """顶层配置。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    conversation: ConversationSettings = Field(default_factory=ConversationSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    hf_endpoint: str | None = None
    env: str = "dev"


@lru_cache
def get_settings() -> Settings:
    """返回单例 Settings，并按需注入 HF_ENDPOINT。"""
    s = Settings()
    if s.hf_endpoint:
        os.environ.setdefault("HF_ENDPOINT", s.hf_endpoint)
    return s
