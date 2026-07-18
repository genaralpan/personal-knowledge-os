"""索引服务：把消息/文档构建为 chunk 并写入向量库 + BM25 + 元数据库（含增量去重）。"""
from __future__ import annotations

from pathlib import Path

from loguru import logger

from knowledge_base.embedding.vector_store import sanitize_meta_for_index
from knowledge_base.models.chunk import Chunk
from knowledge_base.models.conversation import ChatMessage
from knowledge_base.preprocess.conversation_builder import build_conversation_chunks
from knowledge_base.runtime import Container
from knowledge_base.utils import sha256_text


def ingest_wechat_messages(container: Container, messages: list[ChatMessage]) -> int:
    """增量索引微信消息：按 msg_id 去重 → 会话重构 → 向量化 → 双索引 + 元数据。返回新增 chunk 数。"""
    cfg = container.cfg
    repo = container.repo

    # 增量去重
    all_ids = [m.msg_id for m in messages]
    known = repo.known_msg_ids(all_ids)
    new_msgs = [m for m in messages if m.msg_id not in known]
    logger.info("微信消息: 总 {} 已索引 {} 新增 {}", len(messages), len(known), len(new_msgs))
    if not new_msgs:
        return 0

    repo.upsert_messages(new_msgs)

    # 会话重构
    conv_chunks = build_conversation_chunks(
        new_msgs,
        gap_minutes=cfg.conversation.gap_minutes,
        max_tokens=cfg.conversation.max_tokens,
    )

    # 落 conversation（去重）
    seen_conv: set[str] = set()
    for cc in conv_chunks:
        if cc.conversation.id in seen_conv:
            continue
        repo.upsert_conversation(cc.conversation)
        seen_conv.add(cc.conversation.id)

    chunks = [cc.chunk for cc in conv_chunks]
    _index_chunks(container, "chat", chunks)

    # 去重日志
    for m in new_msgs:
        repo.set_checksum("wechat_msg", m.msg_id, m.checksum, m.id)

    return len(chunks)


def ingest_document_chunks(container: Container, doc_id: str, chunks: list[Chunk]) -> int:
    """索引静态文档 chunk（增量：调用方应先按 doc_id 删旧）。"""
    if not chunks:
        return 0
    repo = container.repo
    repo.delete_chunks_by_parent(doc_id)
    repo.upsert_chunks(chunks)
    _index_chunks(container, "document", chunks)
    return len(chunks)


def _index_chunks(container: Container, collection: str, chunks: list[Chunk]) -> None:
    """向量化并写入向量库 + BM25，元数据先 sanitize。"""
    if not chunks:
        return
    texts = [c.content for c in chunks]
    ids = [c.id for c in chunks]
    metas = [sanitize_meta_for_index(c.meta) for c in chunks]

    logger.info("向量化 {} 个 chunk (collection={}) ...", len(chunks), collection)
    embeddings = container.embedder.embed(texts)

    container.vector_store.add(collection, ids, embeddings, texts, metas)
    container.bm25_store.add(collection, ids, texts, metas)
    logger.info("已写入向量库 + BM25: collection={} n={}", collection, len(chunks))


def file_checksum(path: str | Path) -> str:
    from knowledge_base.utils import sha256_file

    return sha256_file(path)
