"""文件监听 stub（watchdog）。

未来实现：监听 drop 目录，发现新 PDF/Word/Excel → 入队增量索引。
接口与 scheduler.task_queue 对接。当前仅占位。
"""
from __future__ import annotations


class FileMonitor:
    """监听目录变化并触发增量索引（stub）。"""

    def __init__(self, watch_dir: str, queue=None):
        self.watch_dir = watch_dir
        self.queue = queue
        raise NotImplementedError(
            "FileMonitor 尚未实现。计划用 watchdog 监听目录，新文件入 task_queue 增量索引。"
        )

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError
