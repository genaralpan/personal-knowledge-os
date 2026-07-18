"""调度与增量更新。"""
from knowledge_base.scheduler.incremental_indexer import (
    index_document_file,
    index_wechat_file,
)
from knowledge_base.scheduler.task_queue import TaskQueue

__all__ = ["index_document_file", "index_wechat_file", "TaskQueue"]
