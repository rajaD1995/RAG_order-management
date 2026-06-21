"""Thin convenience wrapper for emitting structured log events with extra fields."""
from __future__ import annotations

from typing import Any, Dict

from logger.logging_config import get_logger

_logger = get_logger("om_copilot")


def _log(level: str, message: str, **fields: Any) -> None:
    getattr(_logger, level)(message, extra={"extra_fields": fields})


def log_info(message: str, **fields: Any) -> None:
    _log("info", message, **fields)


def log_warning(message: str, **fields: Any) -> None:
    _log("warning", message, **fields)


def log_error(message: str, **fields: Any) -> None:
    _log("error", message, **fields)


def log_metric(name: str, value: float, **tags: Any) -> None:
    """Emit a metric as a structured log line; a real deployment would also
    push this to Prometheus via a pushgateway or /metrics scrape target."""
    _log("info", f"metric:{name}", metric_name=name, metric_value=value, **tags)
