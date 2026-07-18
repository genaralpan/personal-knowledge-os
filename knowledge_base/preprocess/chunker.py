"""文档切块：递归式按段落聚合，超长段落硬切，支持重叠。"""
from __future__ import annotations

import math
import re

from knowledge_base.models.chunk import Chunk, ChunkType, estimate_tokens
from knowledge_base.utils import gen_id, sha256_text


def _make_chunk(text: str, doc_id: str, meta: dict) -> Chunk:
    return Chunk(
        id=gen_id(),
        parent_type=ChunkType.DOCUMENT,
        parent_id=doc_id,
        content=text,
        checksum=sha256_text(text),
        meta=meta,
    )


def _hard_split(text: str, max_tokens: int) -> list[str]:
    max_chars = max(64, int(max_tokens / 0.6))  # 大致按 CJK 折算
    if len(text) <= max_chars:
        return [text]
    n = math.ceil(len(text) / max_chars)
    return [text[i * max_chars : (i + 1) * max_chars] for i in range(n)]


def chunk_text(
    text: str,
    doc_id: str,
    source_type: str,
    title: str,
    meta_extra: dict | None = None,
    max_tokens: int = 800,
    overlap_tokens: int = 100,
) -> list[Chunk]:
    """把长文本切成 Chunk 列表（按段落聚合，超出 max_tokens 落块并保留尾部 overlap）。"""
    meta = {"doc_id": doc_id, "source_type": source_type, "title": title}
    if meta_extra:
        meta.update(meta_extra)

    paras = [p.strip() for p in re.split(r"\n{1,}", text) if p.strip()]
    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_tokens = 0

    def flush(buf: list[str]) -> None:
        if buf:
            chunks.append(_make_chunk("\n".join(buf), doc_id, meta))

    for p in paras:
        t = estimate_tokens(p)
        if t > max_tokens:
            flush(cur)
            cur, cur_tokens = [], 0
            for piece in _hard_split(p, max_tokens):
                chunks.append(_make_chunk(piece, doc_id, meta))
            continue
        if cur and cur_tokens + t > max_tokens:
            flush(cur)
            # overlap：保留尾部
            tail: list[str] = []
            tt = 0
            for x in reversed(cur):
                tx = estimate_tokens(x)
                if tt + tx > overlap_tokens:
                    break
                tail.insert(0, x)
                tt += tx
            cur, cur_tokens = tail, tt
        cur.append(p)
        cur_tokens += t

    flush(cur)
    return chunks
