"""Small, reusable utility functions."""
from __future__ import annotations

import hashlib
import re
import time
import uuid
from functools import wraps
from typing import Any, Callable, Iterable, List, TypeVar

T = TypeVar("T")


def generate_id(prefix: str = "") -> str:
    """Generate a short, prefixed unique id."""
    suffix = uuid.uuid4().hex[:12]
    return f"{prefix}_{suffix}" if prefix else suffix


def stable_hash(text: str) -> str:
    """Deterministic hash, useful for cache keys and chunk ids."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def chunked(iterable: Iterable[T], size: int) -> Iterable[List[T]]:
    """Yield successive chunks of `size` from `iterable`."""
    batch: List[T] = []
    for item in iterable:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def timer(func: Callable) -> Callable:
    """Decorator that logs execution time in milliseconds via return metadata."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        if isinstance(result, dict):
            result.setdefault("_timing_ms", elapsed_ms)
        return result

    return wrapper


async def async_timer(func: Callable) -> Callable:
    @wraps(func)
    async def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = await func(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        if isinstance(result, dict):
            result.setdefault("_timing_ms", elapsed_ms)
        return result

    return wrapper


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)
