"""存储层：业务元数据 + 对象存储。

抽象基类见 base.py；本地实现见 sqlite_repo.py / local_object_store.py；
生产实现（MySQL/MinIO/ES/Milvus）见同名 stub 文件。
"""
from knowledge_base.storage.base import MetadataRepo, ObjectStore
from knowledge_base.storage.local_object_store import LocalObjectStore
from knowledge_base.storage.sqlite_repo import SQLiteMetadataRepo

__all__ = [
    "MetadataRepo",
    "ObjectStore",
    "SQLiteMetadataRepo",
    "LocalObjectStore",
]
