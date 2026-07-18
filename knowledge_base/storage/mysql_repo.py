"""MySQL 元数据仓储 stub（生产切换）。

未来用 SQLAlchemy + PyMySQL 实现 ``MetadataRepo``，并在 ``runtime.Container`` 中
按配置注入，替换 ``SQLiteMetadataRepo``。
"""
from __future__ import annotations

from knowledge_base.storage.base import MetadataRepo

_MSG = (
    "MySQLMetadataRepo 尚未实现，当前使用 SQLiteMetadataRepo。"
    "生产切换时在此用 SQLAlchemy 实现同名方法。"
)


class MySQLMetadataRepo(MetadataRepo):
    def __init__(self, dsn: str):
        raise NotImplementedError(_MSG)

    # 以下方法仅为满足 ABC 契约占位
    def upsert_document(self, doc): raise NotImplementedError(_MSG)
    def get_document(self, doc_id): raise NotImplementedError(_MSG)
    def list_documents(self, source_type=None): raise NotImplementedError(_MSG)
    def upsert_conversation(self, conv): raise NotImplementedError(_MSG)
    def upsert_messages(self, messages): raise NotImplementedError(_MSG)
    def known_msg_ids(self, msg_ids): raise NotImplementedError(_MSG)
    def upsert_chunks(self, chunks): raise NotImplementedError(_MSG)
    def get_chunk(self, chunk_id): raise NotImplementedError(_MSG)
    def delete_chunks_by_parent(self, parent_id): raise NotImplementedError(_MSG)
    def list_chunks(self, parent_type=None): raise NotImplementedError(_MSG)
    def get_checksum(self, kind, key): raise NotImplementedError(_MSG)
    def set_checksum(self, kind, key, checksum, ref_id=""): raise NotImplementedError(_MSG)
    def bm25_corpus_set(self, collection, rows): raise NotImplementedError(_MSG)
    def bm25_corpus_get(self, collection): raise NotImplementedError(_MSG)
    def bm25_corpus_delete(self, collection, chunk_ids): raise NotImplementedError(_MSG)
    def bm25_corpus_clear(self, collection): raise NotImplementedError(_MSG)
