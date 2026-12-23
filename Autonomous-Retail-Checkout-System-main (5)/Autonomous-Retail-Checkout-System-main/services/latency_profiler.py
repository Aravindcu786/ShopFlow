"""Lightweight thread-safe nanosecond stage latency profiler for ShopFlow."""

from __future__ import annotations

import csv
import os
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional


class LatencyProfiler:
    """Collects per-stage perf_counter_ns() timings without affecting runtime behavior."""

    def __init__(self, max_records: int = 5000):
        self._lock = threading.Lock()
        self._enabled: bool = False
        self._records: deque[Dict[str, Any]] = deque(maxlen=max_records)
        self._stage_samples_ns: Dict[str, deque[int]] = {}

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def record_stage(self, stage: str, duration_ns: int, meta: Optional[Dict[str, Any]] = None) -> None:
        if not self._enabled:
            return
        with self._lock:
            buf = self._stage_samples_ns.setdefault(stage, deque(maxlen=5000))
            buf.append(int(duration_ns))
            if meta is not None:
                rec = {"stage": stage, "duration_ns": int(duration_ns), "duration_ms": duration_ns / 1e6}
                rec.update(meta)
                self._records.append(rec)

    def record_decision(self, record: Dict[str, Any]) -> None:
        if not self._enabled:
            return
        with self._lock:
            self._records.append(dict(record))

    def get_stage_samples_ns(self, stage: str) -> List[int]:
        with self._lock:
            return list(self._stage_samples_ns.get(stage, ()))

    def get_records(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._stage_samples_ns.clear()

    def export_csv(self, path: str) -> None:
        records = self.get_records()
        if not records:
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fieldnames = list(records[0].keys())
        for r in records[1:]:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)


_global_profiler = LatencyProfiler()


def get_latency_profiler() -> LatencyProfiler:
    """Return process-wide LatencyProfiler singleton."""
    return _global_profiler
