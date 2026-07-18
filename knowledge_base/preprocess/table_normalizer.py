"""表格归一化 stub。

未来：把 Excel/Word 中的表格转为 Markdown 表格或行列结构，提升表格内容的检索与引用质量。
"""
from __future__ import annotations


def normalize_table(rows: list[list]) -> str:
    """把二维表格归一化为可检索文本（stub）。"""
    raise NotImplementedError("表格归一化尚未实现。当前 Excel loader 按行拼接为文本。")
