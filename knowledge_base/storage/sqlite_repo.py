"""SQLite 元数据仓储（本地优先实现）。

表：documents / conversations / chat_messages / chunks / ingestion_log / bm25_corpus。
datetime 以 ISO 字符串存储；list/dict 以 JSON 存储。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from knowledge_base.models.chunk import Chunk, ChunkType
from knowledge_base.models.conversation import ChatMessage, ChatType, Conversation
from knowledge_base.models.document import Document
from knowledge_base.storage.base import MetadataRepo

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    title       TEXT NOT NULL,
    path        TEXT NOT NULL,
    checksum    TEXT NOT NULL,
    meta        TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL,
    indexed_at  TEXT,
    status      TEXT NOT NULL DEFAULT 'pending'
);

CREATE TABLE IF NOT EXISTS conversations (
    id                TEXT PRIMARY KEY,
    chat_id           TEXT NOT NULL,
    chat_type         TEXT NOT NULL,
    chat_name         TEXT NOT NULL,
    start_ts          TEXT NOT NULL,
    end_ts            TEXT NOT NULL,
    message_ids       TEXT NOT NULL DEFAULT '[]',
    participant_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id          TEXT PRIMARY KEY,
    msg_id      TEXT UNIQUE NOT NULL,
    chat_id     TEXT NOT NULL,
    chat_type   TEXT NOT NULL,
    chat_name   TEXT NOT NULL,
    sender_id   TEXT NOT NULL DEFAULT '',
    sender_name TEXT NOT NULL,
    content     TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    checksum    TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON chat_messages(chat_id, timestamp);

CREATE TABLE IF NOT EXISTS chunks (
    id          TEXT PRIMARY KEY,
    parent_type TEXT NOT NULL,
    parent_id   TEXT NOT NULL,
    content     TEXT NOT NULL,
    tokens      INTEGER NOT NULL DEFAULT 0,
    summary     TEXT,
    keywords    TEXT NOT NULL DEFAULT '[]',
    topics      TEXT NOT NULL DEFAULT '[]',
    meta        TEXT NOT NULL DEFAULT '{}',
    checksum    TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks(parent_type, parent_id);

CREATE TABLE IF NOT EXISTS ingestion_log (
    kind     TEXT NOT NULL,
    key      TEXT NOT NULL,
    checksum TEXT NOT NULL,
    ref_id   TEXT NOT NULL DEFAULT '',
    ts       TEXT NOT NULL,
    PRIMARY KEY (kind, key)
);

CREATE TABLE IF NOT EXISTS bm25_corpus (
    collection TEXT NOT NULL,
    chunk_id   TEXT NOT NULL,
    document   TEXT NOT NULL,
    meta       TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (collection, chunk_id)
);
CREATE INDEX IF NOT EXISTS idx_bm25_collection ON bm25_corpus(collection);
"""


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def _from_iso(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


class SQLiteMetadataRepo(MetadataRepo):
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ---------- 内部工具 ----------
    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def _executemany(self, sql: str, seq) -> None:
        with self._lock:
            self._conn.executemany(sql, seq)
            self._conn.commit()

    # ---------- 文档 ----------
    def upsert_document(self, doc: Document) -> None:
        self._exec(
            """INSERT OR REPLACE INTO documents
               (id, source_type, title, path, checksum, meta, created_at, indexed_at, status)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                doc.id,
                doc.source_type,
                doc.title,
                doc.path,
                doc.checksum,
                json.dumps(doc.meta, ensure_ascii=False),
                _iso(doc.created_at),
                _iso(doc.indexed_at),
                doc.status,
            ),
        )

    def get_document(self, doc_id: str) -> Document | None:
        row = self._conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self, source_type: str | None = None) -> list[Document]:
        if source_type:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE source_type=?", (source_type,)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM documents").fetchall()
        return [self._row_to_document(r) for r in rows]

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> Document:
        return Document(
            id=row["id"],
            source_type=row["source_type"],
            title=row["title"],
            path=row["path"],
            checksum=row["checksum"],
            meta=json.loads(row["meta"]),
            created_at=_from_iso(row["created_at"]),
            indexed_at=_from_iso(row["indexed_at"]),
            status=row["status"],
        )

    # ---------- 会话 / 消息 ----------
    def upsert_conversation(self, conv: Conversation) -> None:
        self._exec(
            """INSERT OR REPLACE INTO conversations
               (id, chat_id, chat_type, chat_name, start_ts, end_ts, message_ids, participant_count)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                conv.id,
                conv.chat_id,
                conv.chat_type.value,
                conv.chat_name,
                _iso(conv.start_ts),
                _iso(conv.end_ts),
                json.dumps(conv.message_ids, ensure_ascii=False),
                conv.participant_count,
            ),
        )

    def upsert_messages(self, messages: list[ChatMessage]) -> int:
        if not messages:
            return 0
        rows = [
            (
                m.id,
                m.msg_id,
                m.chat_id,
                m.chat_type.value,
                m.chat_name,
                m.sender_id,
                m.sender_name,
                m.content,
                _iso(m.timestamp),
                m.checksum,
            )
            for m in messages
        ]
        cur = self._executemany_returning(
            """INSERT OR IGNORE INTO chat_messages
               (id, msg_id, chat_id, chat_type, chat_name, sender_id, sender_name, content, timestamp, checksum)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        return cur.rowcount if cur.rowcount != -1 else len(rows)

    def _executemany_returning(self, sql: str, seq) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.executemany(sql, seq)
            self._conn.commit()
            return cur

    def known_msg_ids(self, msg_ids: list[str]) -> set[str]:
        if not msg_ids:
            return set()
        # 分批避免 SQL 占位符过多
        out: set[str] = set()
        batch = 900
        for i in range(0, len(msg_ids), batch):
            chunk = msg_ids[i : i + batch]
            placeholders = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"SELECT msg_id FROM chat_messages WHERE msg_id IN ({placeholders})",
                chunk,
            ).fetchall()
            out.update(r["msg_id"] for r in rows)
        return out

    # ---------- chunk ----------
    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        rows = [
            (
                c.id,
                c.parent_type.value,
                c.parent_id,
                c.content,
                c.tokens,
                c.summary,
                json.dumps(c.keywords, ensure_ascii=False),
                json.dumps(c.topics, ensure_ascii=False),
                json.dumps(c.meta, ensure_ascii=False),
                c.checksum,
            )
            for c in chunks
        ]
        self._executemany(
            """INSERT OR REPLACE INTO chunks
               (id, parent_type, parent_id, content, tokens, summary, keywords, topics, meta, checksum)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        row = self._conn.execute("SELECT * FROM chunks WHERE id=?", (chunk_id,)).fetchone()
        return self._row_to_chunk(row) if row else None

    def delete_chunks_by_parent(self, parent_id: str) -> int:
        cur = self._exec("DELETE FROM chunks WHERE parent_id=?", (parent_id,))
        return cur.rowcount

    def list_chunks(self, parent_type: ChunkType | None = None) -> list[Chunk]:
        if parent_type:
            rows = self._conn.execute(
                "SELECT * FROM chunks WHERE parent_type=?", (parent_type.value,)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM chunks").fetchall()
        return [self._row_to_chunk(r) for r in rows]

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            id=row["id"],
            parent_type=ChunkType(row["parent_type"]),
            parent_id=row["parent_id"],
            content=row["content"],
            tokens=row["tokens"],
            summary=row["summary"],
            keywords=json.loads(row["keywords"]),
            topics=json.loads(row["topics"]),
            meta=json.loads(row["meta"]),
            checksum=row["checksum"],
        )

    # ---------- 增量去重日志 ----------
    def get_checksum(self, kind: str, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT checksum FROM ingestion_log WHERE kind=? AND key=?", (kind, key)
        ).fetchone()
        return row["checksum"] if row else None

    def set_checksum(self, kind: str, key: str, checksum: str, ref_id: str = "") -> None:
        self._exec(
            """INSERT OR REPLACE INTO ingestion_log (kind, key, checksum, ref_id, ts)
               VALUES (?,?,?,?,?)""",
            (kind, key, checksum, ref_id, _iso(datetime.now())),
        )

    # ---------- BM25 语料 ----------
    def bm25_corpus_set(self, collection: str, rows: list[tuple[str, str, dict]]) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM bm25_corpus WHERE collection=?", (collection,))
            self._conn.executemany(
                "INSERT OR REPLACE INTO bm25_corpus (collection, chunk_id, document, meta) VALUES (?,?,?,?)",
                [(collection, cid, doc, json.dumps(meta, ensure_ascii=False)) for cid, doc, meta in rows],
            )
            self._conn.commit()

    def bm25_corpus_get(self, collection: str) -> list[tuple[str, str, dict]]:
        rows = self._conn.execute(
            "SELECT chunk_id, document, meta FROM bm25_corpus WHERE collection=?", (collection,)
        ).fetchall()
        return [(r["chunk_id"], r["document"], json.loads(r["meta"])) for r in rows]

    def bm25_corpus_delete(self, collection: str, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        batch = 900
        for i in range(0, len(chunk_ids), batch):
            ids = chunk_ids[i : i + batch]
            placeholders = ",".join("?" * len(ids))
            self._exec(
                f"DELETE FROM bm25_corpus WHERE collection=? AND chunk_id IN ({placeholders})",
                (collection, *ids),
            )

    def bm25_corpus_clear(self, collection: str) -> None:
        self._exec("DELETE FROM bm25_corpus WHERE collection=?", (collection,))
