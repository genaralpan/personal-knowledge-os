"""Excel 加载器（openpyxl）。按 sheet 转为文本并切块。"""
from __future__ import annotations

from pathlib import Path

from loguru import logger

from knowledge_base.models.chunk import Chunk
from knowledge_base.models.document import Document
from knowledge_base.preprocess.chunker import chunk_text
from knowledge_base.utils import gen_id, sha256_file


def _sheet_to_text(ws) -> str:
    lines = []
    for row in ws.iter_rows(values_only=True):
        cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def load_excel(path: str | Path, doc_id: str | None = None) -> tuple[Document, list[Chunk]]:
    from openpyxl import load_workbook

    path = Path(path)
    wb = load_workbook(str(path), read_only=True, data_only=True)
    doc = Document(
        id=doc_id or gen_id(),
        source_type="excel",
        title=path.stem,
        path=str(path.resolve()),
        checksum=sha256_file(path),
    )
    chunks: list[Chunk] = []
    for ws in wb.worksheets:
        text = _sheet_to_text(ws)
        if not text.strip():
            continue
        chunks += chunk_text(
            text,
            doc_id=doc.id,
            source_type="excel",
            title=f"{doc.title} / {ws.title}",
            meta_extra={"sheet": ws.title},
        )
    wb.close()
    logger.info("Excel 加载: {} -> {} chunk", path.name, len(chunks))
    return doc, chunks
