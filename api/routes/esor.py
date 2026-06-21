"""
ESOR endpoints: order-status batch lookup and source-order matching.
Like /cds, this is a deterministic pandas-filter tool, not an LLM path —
no retrieval, no generation, no cache layer involved.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from api.dependencies import enforce_rate_limit, get_app_state

router = APIRouter(prefix="/api/v1/esor", tags=["esor"])


def _get_tool(request: Request):
    tool = get_app_state(request).esor_order_tool
    if tool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ESOR workbook is not configured or could not be loaded. Check document_ingestion.esor_file_path.",
        )
    return tool


class OrderStatusRequest(BaseModel):
    order_numbers: List[Any]
    fields: Optional[List[str]] = None


class SourceOrderRequest(BaseModel):
    criteria: Dict[str, Any]


class SourceOrderBatchRequest(BaseModel):
    criteria_rows: List[Dict[str, Any]]


@router.post("/order-status")
async def order_status(payload: OrderStatusRequest, request: Request, user: Dict = Depends(enforce_rate_limit)) -> Dict:
    tool = _get_tool(request)
    df = tool.get_order_status(payload.order_numbers, fields=payload.fields)
    return {"results": df.to_dict(orient="records"), "missing_order_numbers": df.attrs.get("missing_order_numbers", [])}


@router.post("/source-order-match")
async def source_order_match(payload: SourceOrderRequest, request: Request, user: Dict = Depends(enforce_rate_limit)) -> Dict:
    tool = _get_tool(request)
    return tool.find_source_order(payload.criteria)


@router.post("/source-order-match/batch")
async def source_order_match_batch(payload: SourceOrderBatchRequest, request: Request, user: Dict = Depends(enforce_rate_limit)) -> Dict:
    tool = _get_tool(request)
    criteria_table = pd.DataFrame(payload.criteria_rows)
    results = tool.find_source_orders_batch(criteria_table)
    return {"results": results.to_dict(orient="records")}
