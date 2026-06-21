"""Tool-agent wrapping the Oracle connector for the supervisor agent to call
when a query needs live order status rather than document knowledge."""
from __future__ import annotations

from typing import Any, Dict

from core.data_ingestion.oracle_connector import oracle_connector
from logger.log_manager import log_info

TOOL_NAME = "oracle_order_lookup"
TOOL_DESCRIPTION = (
    "Look up real-time order status or customer specifications directly "
    "from Oracle EBS. Use this when the user asks about CURRENT order "
    "status, not historical document content."
)


async def run(action: str, **kwargs: Any) -> Dict[str, Any]:
    """
    action: "order_status" | "customer_spec" | "search_orders"
    kwargs: order_id / customer_id / search filters, depending on action.
    """
    log_info("oracle_agent_tool_invoked", action=action, kwargs=kwargs)

    if action == "order_status":
        return await oracle_connector.get_order_status(kwargs["order_id"])
    if action == "customer_spec":
        return await oracle_connector.get_customer_specification(kwargs["customer_id"])
    if action == "search_orders":
        return await oracle_connector.search_orders(**kwargs)

    raise ValueError(f"Unknown Oracle agent action: {action}")
