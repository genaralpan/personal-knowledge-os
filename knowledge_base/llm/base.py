"""LLM provider 抽象与 OpenAI 兼容实现（默认 DeepSeek）。"""
from __future__ import annotations

from abc import ABC, abstractmethod

from loguru import logger


class LLMProvider(ABC):
    @abstractmethod
    def chat(self, system: str, user: str, temperature: float | None = None) -> str: ...


class OpenAICompatibleLLM(LLMProvider):
    """任意 OpenAI 兼容 chat 服务（DeepSeek / 通义 / OpenAI）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        timeout: float = 120.0,
        max_tokens: int = 2048,
    ):
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        logger.info("LLM 就绪: {} @ {}", model, base_url)

    def chat(self, system: str, user: str, temperature: float | None = None) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self._temperature if temperature is None else temperature,
            max_tokens=self._max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()


def build_llm(cfg) -> LLMProvider:
    lc = cfg.llm
    if not lc.api_key:
        logger.warning("LLM__API_KEY 未配置，调用将失败。请在 .env 设置 DeepSeek key。")
    return OpenAICompatibleLLM(
        base_url=lc.base_url,
        api_key=lc.api_key or "missing",
        model=lc.chat_model,
        temperature=lc.temperature,
        timeout=lc.request_timeout,
        max_tokens=lc.max_tokens,
    )
