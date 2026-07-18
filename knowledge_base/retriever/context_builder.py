"""上下文构建：对命中去重、按 token 预算截断、注入引用编号 [n]。

返回 (context_text, used_hits)，used_hits 与编号一一对应，供 citation_formatter 使用。
"""
from __future__ import annotations

from knowledge_base.models.chunk import Hit, estimate_tokens


class ContextBuilder:
    def __init__(self, max_tokens: int = 3000):
        self.max_tokens = max_tokens

    def build(self, hits: list[Hit]) -> tuple[str, list[Hit]]:
        seen: set[str] = set()
        blocks: list[str] = []
        used: list[Hit] = []
        total = 0
        for h in hits:
            if h.chunk_id in seen:
                continue
            seen.add(h.chunk_id)
            idx = len(used) + 1
            block = f"[{idx}] {h.content}"
            t = estimate_tokens(block)
            if total + t > self.max_tokens and used:
                break
            blocks.append(block)
            used.append(h)
            total += t
        return "\n\n".join(blocks), used
