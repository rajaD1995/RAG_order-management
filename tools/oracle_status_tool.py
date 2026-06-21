"""Single-purpose tool: fetch order status by ID, for direct use by the
chat route when a query is unambiguously an order-status lookup (skips the
supervisor agent's planning overhead)."""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from core.data_ingestion.oracle_connector import oracle_connector

_ORDER_ID_PATTERN = re.compile(r"\b(?:order\s*#?\s*)?(\d{5,})\b", re.I)


def extract_order_id(query: str) -> Optional[str]:
    match = _ORDER_ID_PATTERN.search(query)
    return match.group(1) if match else None


async def run(query: str) -> Dict[str, Any]:
    order_id = extract_order_id(query)
    if not order_id:
        return {"error": "No order ID found in query."}
    return await oracle_connector.get_order_status(order_id)
