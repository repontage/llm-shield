from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

from llm_shield.core.models import Span


@dataclass
class RequestRecord:
    timestamp: float
    label_counts: dict[str, int]
    routed_to: str   # "upstream" | "ollama"
    span_count: int
    score: float


class StatsCollector:
    """
    Thread-safe, bounded in-memory stats store.
    Keeps the last `max_records` requests in a deque.
    """

    def __init__(self, max_records: int = 500):
        self._records: deque[RequestRecord] = deque(maxlen=max_records)
        self._lock = threading.Lock()

    def record(self, spans: list[Span], routed_to: str, score: float = 0.0) -> None:
        label_counts: dict[str, int] = {}
        for span in spans:
            label_counts[span.label] = label_counts.get(span.label, 0) + 1

        rec = RequestRecord(
            timestamp=time.time(),
            label_counts=label_counts,
            routed_to=routed_to,
            span_count=len(spans),
            score=score,
        )
        with self._lock:
            self._records.append(rec)

    def summary(self) -> dict:
        with self._lock:
            records = list(self._records)

        total_requests = len(records)
        total_spans = sum(r.span_count for r in records)
        ollama_count = sum(1 for r in records if r.routed_to == "ollama")
        upstream_count = total_requests - ollama_count

        label_counts: dict[str, int] = {}
        for r in records:
            for label, count in r.label_counts.items():
                label_counts[label] = label_counts.get(label, 0) + count

        recent = [
            {
                "timestamp": r.timestamp,
                "span_count": r.span_count,
                "labels": r.label_counts,
                "routed_to": r.routed_to,
                "score": round(r.score, 1),
            }
            for r in reversed(records)
        ][:20]

        return {
            "total_requests": total_requests,
            "total_spans": total_spans,
            "ollama_count": ollama_count,
            "upstream_count": upstream_count,
            "label_counts": label_counts,
            "recent": recent,
        }
