"""元数据过滤：把友好的 filter 对象翻译成 chroma 风格 where 字典。

该字典同时被 ChromaVectorStore（原生）与 BM25LocalStore.evaluate_where 消费，
保证两个召回器过滤语义一致。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class ChatFilter:
    chat_id: str | None = None
    chat_type: str | None = None  # group / personal / filehelper
    chat_name: str | None = None
    time_start: datetime | None = None  # 会话与区间相交
    time_end: datetime | None = None


@dataclass
class DocFilter:
    source_type: str | None = None  # pdf / word / excel
    title: str | None = None
    tags: list[str] | None = None  # 任一命中


def build_chat_where(f: ChatFilter | None) -> dict | None:
    if not f:
        return None
    conds: list[dict] = []
    if f.chat_id:
        conds.append({"chat_id": f.chat_id})
    if f.chat_type:
        conds.append({"chat_type": f.chat_type})
    if f.chat_name:
        conds.append({"chat_name": f.chat_name})
    if f.time_start:
        conds.append({"end_ts": {"$gte": f.time_start.timestamp()}})
    if f.time_end:
        conds.append({"start_ts": {"$lte": f.time_end.timestamp()}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def build_doc_where(f: DocFilter | None) -> dict | None:
    if not f:
        return None
    conds: list[dict] = []
    if f.source_type:
        conds.append({"source_type": f.source_type})
    if f.title:
        conds.append({"title": f.title})
    if f.tags:
        # tags 以 "||" 连接存储；命中任一即取（用 $contains 近似，需 evaluate_where 支持）
        # 这里退化为按首个 tag 精确匹配整串较脆，故仅做 source_type/title 维度，tags 留待增强。
        pass
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}
