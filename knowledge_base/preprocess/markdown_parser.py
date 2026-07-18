"""Markdown 解析 stub。

未来：把 Markdown 按标题层级切成结构化段落（H1/H2 作为分块边界），保留层级用于过滤。
"""
from __future__ import annotations


def parse_markdown(text: str) -> list[dict]:
    """解析 Markdown 为结构化段落（stub）。返回 [{heading, level, content}]。"""
    raise NotImplementedError(
        "Markdown 结构化解析尚未实现。当前文档加载走 chunker 的通用切块。"
    )
