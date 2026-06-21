"""
CDS dropdown lookup endpoints. Deliberately separate from /chat — this is
a deterministic menu-driven lookup, not an LLM Q&A path, so it has its own
lightweight router with no retrieval/generation/cache machinery involved.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from api.dependencies import enforce_rate_limit, get_app_state

router = APIRouter(prefix="/api/v1/cds", tags=["cds"])


def _get_tool(request: Request):
    tool = get_app_state(request).cds_lookup_tool
    if tool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CDS workbook is not configured or could not be loaded. Check document_ingestion.cds_file_path.",
        )
    return tool


class CDSLookupRequest(BaseModel):
    sheet: str
    customers: List[str]
    attributes: List[str]


class CDSLookupResponse(BaseModel):
    table: Dict[str, Dict[str, Optional[str]]]  # {customer: {attribute: value}}


@router.get("/sheets")
async def list_sheets(request: Request, user: Dict = Depends(enforce_rate_limit)) -> Dict[str, List[str]]:
    tool = _get_tool(request)
    return {"sheets": tool.list_sheets(), "unavailable": list(tool.unavailable_sheets.keys())}


@router.get("/customers")
async def list_customers(sheet: str, request: Request, user: Dict = Depends(enforce_rate_limit)) -> Dict[str, List[str]]:
    tool = _get_tool(request)
    if sheet not in tool.list_sheets():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown or unavailable sheet: {sheet}")
    return {"customers": tool.list_customers(sheet)}


@router.get("/attributes")
async def list_attributes(sheet: str, request: Request, user: Dict = Depends(enforce_rate_limit)) -> Dict[str, List[str]]:
    tool = _get_tool(request)
    if sheet not in tool.list_sheets():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown or unavailable sheet: {sheet}")
    return {"attributes": tool.list_attributes(sheet)}


@router.post("/lookup", response_model=CDSLookupResponse)
async def lookup(payload: CDSLookupRequest, request: Request, user: Dict = Depends(enforce_rate_limit)) -> CDSLookupResponse:
    tool = _get_tool(request)
    try:
        df = tool.lookup_table(payload.sheet, payload.customers, payload.attributes)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    return CDSLookupResponse(table=df.to_dict(orient="index"))
