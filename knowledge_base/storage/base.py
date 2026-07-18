"""仓储抽象基类。

- ``MetadataRepo``：业务元数据（文档/会话/消息/chunk）+ 增量去重日志 + BM25 语料持久化。
- ``ObjectStore``：原始文件对象（PDF/Excel 等）。

与 ``embedding/vector_store.py``、``embedding/bm25_store.py`` 的职责边界：
后者管"检索索引"（向量/倒排），前者管"业务元数据 + 对象 + 去重日志"。
生产后端（MySQL/MinIO/ES/Milvus）实现同一组 ABC，通过依赖注入切换。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from knowledge_base.models.chunk import Chunk, ChunkType
from knowledge_base.models.conversation import ChatMessage, Conversation
from knowledge_base.models.document import Document


class MetadataRepo(ABC):
    """业务元数据仓储。"""

    # ---- 文档 ----
    @abstractmethod
    def upsert_document(self, doc: Document) -> None: ...

    @abstractmethod
    def get_document(self, doc_id: str) -> Document | None: ...

    @abstractmethod
    def list_documents(self, source_type: str | None = None) -> list[Document]: ...

    # ---- 会话 / 消息 ----
    @abstractmethod
    def upsert_conversation(self, conv: Conversation) -> None: ...

    @abstractmethod
    def upsert_messages(self, messages: list[ChatMessage]) -> int:
        """批量写入消息，返回实际新增条数（已存在则跳过）。"""

    @abstractmethod
    def known_msg_ids(self, msg_ids: list[str]) -> set[str]:
        """返回库中已存在的 msg_id 集合（用于增量去重）。"""

    # ---- chunk ----
    @abstractmethod
    def upsert_chunks(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def get_chunk(self, chunk_id: str) -> Chunk | None: ...

    @abstractmethod
    def delete_chunks_by_parent(self, parent_id: str) -> int: ...

    @abstractmethod
    def list_chunks(self, parent_type: ChunkType | None = None) -> list[Chunk]: ...

    # ---- 增量去重日志 ----
    @abstractmethod
    def get_checksum(self, kind: str, key: str) -> str | None: ...

    @abstractmethod
    def set_checksum(self, kind: str, key: str, checksum: str, ref_id: str = "") -> None: ...

    # ---- BM25 语料持久化（供本地 BM25Store 启动重建）----
    @abstractmethod
    def bm25_corpus_set(self, collection: str, rows: list[tuple[str, str, dict]]) -> None:
        """rows: [(chunk_id, document_text, meta_dict), ...]。整体替换该 collection 的语料。"""

    @abstractmethod
    def bm25_corpus_get(self, collection: str) -> list[tuple[str, str, dict]]:
        """返回 [(chunk_id, document_text, meta_dict), ...]。"""

    @abstractmethod
    def bm25_corpus_delete(self, collection: str, chunk_ids: list[str]) -> None: ...

    @abstractmethod
    def bm25_corpus_clear(self, collection: str) -> None: ...


class ObjectStore(ABC):
    """原始文件对象存储。"""

    @abstractmethod
    def put(self, key: str, data: bytes) -> str: ...

    @abstractmethod
    def get(self, key: str) -> bytes | None: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def uri(self, key: str) -> str: ...
