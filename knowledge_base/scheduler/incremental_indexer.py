"""增量索引：基于 checksum / msg_id 去重，仅索引新增或变更的内容。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from loguru import logger

from knowledge_base.ingest import ingest_document_chunks, ingest_wechat_messages
from knowledge_base.ingestion.excel_loader import load_excel
from knowledge_base.ingestion.pdf_loader import load_pdf
from knowledge_base.ingestion.wechat_loader import load_wechat_csv
from knowledge_base.ingestion.word_loader import load_word
from knowledge_base.runtime import Container

_DOC_LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_word,
    ".doc": load_word,
    ".xlsx": load_excel,
    ".xls": load_excel,
}


def index_document_file(container: Container, path: str | Path) -> int:
    """索引一个静态文档（PDF/Word/Excel），checksum 去重，变更则重建。返回 chunk 数。"""
    path = Path(path)
    ext = path.suffix.lower()
    loader = _DOC_LOADERS.get(ext)
    if not loader:
        raise ValueError(f"不支持的文档类型: {ext} ({path})")

    repo = container.repo
    doc, chunks = loader(path)
    existing = repo.get_checksum("document", doc.path)
    if existing == doc.checksum:
        logger.info("文档未变更，跳过: {} (checksum={})", path.name, doc.checksum[:12])
        return 0

    doc.status = "indexed"
    doc.indexed_at = datetime.now()
    repo.upsert_document(doc)
    n = ingest_document_chunks(container, doc.id, chunks)
    repo.set_checksum("document", doc.path, doc.checksum, doc.id)
    logger.info("文档已索引: {} -> {} chunk", path.name, n)
    return n


def index_wechat_file(container: Container, path: str | Path, encoding: str = "utf-8") -> int:
    """索引微信 CSV（msg_id 增量去重）。"""
    messages = load_wechat_csv(path, encoding=encoding)
    return ingest_wechat_messages(container, messages)
