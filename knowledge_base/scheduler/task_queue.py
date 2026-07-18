"""进程内任务队列 stub（未来可换 Celery / RQ，调用方不变）。"""
from __future__ import annotations

import queue
import threading
from typing import Callable

from loguru import logger


class TaskQueue:
    def __init__(self, max_workers: int = 1):
        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._workers = [
            threading.Thread(target=self._run, daemon=True, name=f"indexer-{i}")
            for i in range(max_workers)
        ]

    def start(self) -> None:
        for w in self._workers:
            w.start()

    def enqueue(self, fn: Callable[[], None]) -> None:
        self._q.put(fn)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                fn = self._q.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                logger.exception("任务执行失败: {}", e)

    def stop(self) -> None:
        self._stop.set()
