"""静态文档模型。"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

DocumentStatus = Literal["pending", "indexed", "failed"]
SourceType = Literal["pdf", "word", "excel"]


class Document(BaseModel):
    """静态文档（PDF/Word/Excel）。"""

    id: str
    source_type: SourceType
    title: str
    path: str
    checksum: str = ""  # sha256，增量去重
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)
    indexed_at: datetime | None = None
    status: DocumentStatus = "pending"
