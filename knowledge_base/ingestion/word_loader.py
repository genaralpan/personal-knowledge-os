"""Word 加载器（python-docx）。提取段落文本并切块。"""
from __future__ import annotations

from pathlib import Path

from loguru import logger

from knowledge_base.models.chunk import Chunk
from knowledge_base.models.document import Document
from knowledge_base.preprocess.chunker import chunk_text
from knowledge_base.utils import gen_id, sha256_file


def load_word(path: str | Path, doc_id: str | None = None) -> tuple[Document, list[Chunk]]:
    import docx  # python-docx

    path = Path(path)
    document = docx.Document(str(path))
    text = "\n".join(p.text.strip() for p in document.paragraphs if p.text.strip())
    doc = Document(
        id=doc_id or gen_id(),
        source_type="word",
        title=path.stem,
        path=str(path.resolve()),
        checksum=sha256_file(path),
    )
    chunks = chunk_text(text, doc.id, "word", doc.title)
    logger.info("Word 加载: {} -> {} chunk", path.name, len(chunks))
    return doc, chunks
