"""PDF 加载器（pypdf）。按页提取文本并切块，保留页码用于引用。"""
from __future__ import annotations

from pathlib import Path

from loguru import logger

from knowledge_base.models.chunk import Chunk
from knowledge_base.models.document import Document
from knowledge_base.preprocess.chunker import chunk_text
from knowledge_base.utils import gen_id, sha256_file


def load_pdf(path: str | Path, doc_id: str | None = None) -> tuple[Document, list[Chunk]]:
    from pypdf import PdfReader

    path = Path(path)
    reader = PdfReader(str(path))
    doc = Document(
        id=doc_id or gen_id(),
        source_type="pdf",
        title=path.stem,
        path=str(path.resolve()),
        checksum=sha256_file(path),
    )
    chunks: list[Chunk] = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        chunks += chunk_text(
            text,
            doc_id=doc.id,
            source_type="pdf",
            title=doc.title,
            meta_extra={"page": i},
        )
    logger.info("PDF 加载: {} -> {} 页 {} chunk", path.name, len(reader.pages), len(chunks))
    return doc, chunks
