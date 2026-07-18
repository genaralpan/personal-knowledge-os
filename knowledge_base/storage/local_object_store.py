"""本地文件对象存储。按 sha256 前两位分桶，避免单目录文件过多。"""
from __future__ import annotations

from pathlib import Path

from knowledge_base.storage.base import ObjectStore


class LocalObjectStore(ObjectStore):
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        # key 假定为 sha256 或安全名；按前两位分桶
        bucket = key[:2] if len(key) >= 2 else "00"
        return self.root / bucket / key

    def put(self, key: str, data: bytes) -> str:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return self.uri(key)

    def get(self, key: str) -> bytes | None:
        p = self._path(key)
        return p.read_bytes() if p.exists() else None

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete(self, key: str) -> None:
        p = self._path(key)
        if p.exists():
            p.unlink()

    def uri(self, key: str) -> str:
        return str(self._path(key).resolve())
