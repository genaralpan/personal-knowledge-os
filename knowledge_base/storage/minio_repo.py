"""MinIO 对象存储 stub（生产切换）。

未来用 minio-py 实现 ``ObjectStore``，替换 ``LocalObjectStore``。
"""
from __future__ import annotations

from knowledge_base.storage.base import ObjectStore

_MSG = "MinIOObjectStore 尚未实现，当前使用 LocalObjectStore。"


class MinIOObjectStore(ObjectStore):
    def __init__(self, endpoint: str, access_key: str, secret_key: str, bucket: str):
        raise NotImplementedError(_MSG)

    def put(self, key, data): raise NotImplementedError(_MSG)
    def get(self, key): raise NotImplementedError(_MSG)
    def exists(self, key): raise NotImplementedError(_MSG)
    def delete(self, key): raise NotImplementedError(_MSG)
    def uri(self, key): raise NotImplementedError(_MSG)
