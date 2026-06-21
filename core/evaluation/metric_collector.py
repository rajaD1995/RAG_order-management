"""
Aggregates response-time, cache-hit, and retrieval-quality metrics for the
/api/v1/metrics endpoint and Prometheus scraping. In-memory ring buffer for
the scaffold; swap for a Prometheus client (prometheus_client) histogram
in production.
"""
from __future__ import annotations

import statistics
import time
from collections import deque
from typing import Deque, Dict, List


class MetricCollector:
    def __init__(self, max_samples: int = 2000):
        self._latencies_ms: Deque[float] = deque(maxlen=max_samples)
        self._cache_hits = 0
        self._cache_misses = 0
        self._ragas_scores: Deque[Dict[str, float]] = deque(maxlen=max_samples)
        self._started_at = time.time()

    def record_latency(self, latency_ms: float) -> None:
        self._latencies_ms.append(latency_ms)

    def record_cache_event(self, hit: bool) -> None:
        if hit:
            self._cache_hits += 1
        else:
            self._cache_misses += 1

    def record_ragas_scores(self, scores: Dict[str, float]) -> None:
        self._ragas_scores.append(scores)

    def snapshot(self) -> Dict:
        latencies = list(self._latencies_ms)
        total_cache_events = self._cache_hits + self._cache_misses
        return {
            "uptime_seconds": round(time.time() - self._started_at, 1),
            "latency_ms": {
                "p50": self._percentile(latencies, 50),
                "p95": self._percentile(latencies, 95),
                "p99": self._percentile(latencies, 99),
                "count": len(latencies),
            },
            "cache_hit_rate": round(self._cache_hits / total_cache_events, 3) if total_cache_events else None,
            "avg_ragas_scores": self._avg_ragas(),
        }

    @staticmethod
    def _percentile(values: List[float], pct: int) -> float | None:
        if not values:
            return None
        sorted_vals = sorted(values)
        idx = min(int(len(sorted_vals) * (pct / 100)), len(sorted_vals) - 1)
        return round(sorted_vals[idx], 2)

    def _avg_ragas(self) -> Dict[str, float]:
        if not self._ragas_scores:
            return {}
        keys = self._ragas_scores[0].keys()
        return {k: round(statistics.mean(s.get(k, 0) for s in self._ragas_scores), 3) for k in keys}


# Module-level singleton shared across the FastAPI app.
metric_collector = MetricCollector()
