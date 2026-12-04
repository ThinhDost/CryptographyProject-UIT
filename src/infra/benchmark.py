"""Đo thời gian thực, thời gian CPU và bộ nhớ tiến trình tại hai đầu một công đoạn."""

import time
from contextlib import contextmanager
from typing import Iterator

import psutil


@contextmanager
def measure() -> Iterator[dict]:
    """Sau khối with, số đo đã sẵn sàng để ghi JSON. RSS là bộ nhớ tại thời điểm lấy mẫu."""
    process = psutil.Process()
    start = time.perf_counter()
    cpu = time.process_time()
    metrics = {"rss_before_bytes": process.memory_info().rss}
    try:
        yield metrics
    finally:
        metrics["wall_ms"] = (time.perf_counter() - start) * 1000
        metrics["cpu_ms"] = (time.process_time() - cpu) * 1000
        metrics["rss_after_bytes"] = process.memory_info().rss
