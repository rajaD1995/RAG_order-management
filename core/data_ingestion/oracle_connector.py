"""
Oracle EBS connector for real-time order status, specifications, and
customer data. Uses httpx for async calls with basic retry/backoff.

TODO before production use:
  - Replace basic-auth with the OAuth2 / SOA Gateway flow your Oracle EBS
    instance actually exposes.
  - Confirm the real endpoint paths and response schema with the OMT/IT
    team and update `_BASE_PATHS` and the response parsing below.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE
# ============================================================================
# This class talks to Oracle EBS over HTTP using `httpx` (a modern,
# async-capable alternative to the `requests` library — `requests` can't
# be `await`ed, so an async codebase like this one needs `httpx` instead).
# It's used for LIVE data (current order status) as opposed to the
# document-based knowledge in core/data_ingestion/document_loader.py and
# excel_loader.py — that's the "dynamic vs. static data" distinction made
# throughout the project spec (different cache TTLs, separate vector_db
# collections, etc., all stem from this same dynamic-vs-static split).
#
# New concept: manual retry with exponential-ish backoff. `_request()`
# tries up to `retries + 1` times, sleeping a bit longer between each
# attempt (`0.5 * (attempt + 1)` seconds) before giving up. This protects
# against brief network blips without retrying forever.
#
# 🚀 PRODUCTION UPGRADE PATH — this file is written against GUESSED
#    endpoint paths/auth (flagged honestly, not hidden)
#   `_BASE_PATHS` and the basic-auth (`self._auth = (username, password)`)
#   are placeholders — they will almost certainly NOT match your real
#   Oracle EBS instance's actual API. Before using this for real:
#     1. Get the real REST endpoint paths and response JSON shape from
#        your Oracle EBS / IT team and update `_BASE_PATHS` and the
#        response-parsing code in `get_order_status` /
#        `get_customer_specification` / `search_orders` to match.
#     2. Confirm the real auth scheme. Oracle EBS integrations commonly
#        use OAuth2 client-credentials flow or Oracle's SOA Gateway
#        rather than plain HTTP basic-auth — if so, replace
#        `auth=self._auth` with a bearer token fetched once and cached
#        (refreshed when it expires), not re-sent as basic auth on every
#        call.
#     3. Add a circuit breaker if Oracle EBS becomes unavailable for an
#        extended period — right now every failed call retries the full
#        `retries` count and sleeps, which adds latency on top of an
#        already-down dependency; a circuit breaker would "trip" after N
#        consecutive failures and fail fast for a cooldown period instead.
#     4. This file is also where you'd eventually point your ESOR ingestion
#        once you move off the "someone downloads a daily Excel export"
#        approach (see tools/esor_order_tool.py and
#        core/data_ingestion/file_watcher.py) toward live Oracle data —
#        `search_orders()` already has roughly the right shape for that.
# ============================================================================


import asyncio
from typing import Any, Dict, Optional

import httpx

from utils.config_loader import get
from utils.exception_handler import OracleConnectionError
from logger.log_manager import log_error, log_info

_BASE_PATHS = {
    "order_status": "/orders/{order_id}/status",
    "customer_spec": "/customers/{customer_id}/specifications",
    "order_search": "/orders/search",
}


class OracleEBSConnector:
    def __init__(self, username: Optional[str] = None, password: Optional[str] = None):
        self.base_url = get("oracle_ebs.api_url", "").rstrip("/")
        self.timeout = get("oracle_ebs.timeout_seconds", 10)
        self.enabled = get("oracle_ebs.enabled", False)
        self._auth = (username, password) if username and password else None

    async def _request(self, path: str, params: Optional[Dict[str, Any]] = None, retries: int = 2) -> Dict[str, Any]:
        if not self.enabled:
            raise OracleConnectionError("Oracle EBS integration is disabled in settings.yaml")

        url = f"{self.base_url}{path}"
        last_exc: Optional[Exception] = None
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(retries + 1):
                try:
                    resp = await client.get(url, params=params, auth=self._auth)
                    resp.raise_for_status()
                    return resp.json()
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    log_error("oracle_request_failed", url=url, attempt=attempt, error=str(exc))
                    await asyncio.sleep(0.5 * (attempt + 1))
        raise OracleConnectionError(f"Oracle EBS request to {path} failed: {last_exc}")

    async def get_order_status(self, order_id: str) -> Dict[str, Any]:
        path = _BASE_PATHS["order_status"].format(order_id=order_id)
        data = await self._request(path)
        log_info("oracle_order_status_fetched", order_id=order_id)
        return data

    async def get_customer_specification(self, customer_id: str) -> Dict[str, Any]:
        path = _BASE_PATHS["customer_spec"].format(customer_id=customer_id)
        return await self._request(path)

    async def search_orders(self, **filters: Any) -> Dict[str, Any]:
        return await self._request(_BASE_PATHS["order_search"], params=filters)


# Module-level singleton for convenience; routes/agents can import this directly.
oracle_connector = OracleEBSConnector()
