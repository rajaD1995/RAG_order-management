"""Admin endpoints: trigger reindexing and check indexing status. Restricted
to UserRole.ADMIN via require_role."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from api.dependencies import get_app_state, require_role
from api.schemas import IndexingStatusResponse, ReindexRequest, ReindexResponse
from models.data_models import UserRole

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])
# Separate router (no /admin prefix) so this resolves to the spec's
# GET /api/v1/documents/status, while reindex stays admin-only under /admin.
documents_router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post("/reindex", response_model=ReindexResponse, dependencies=[Depends(require_role(UserRole.ADMIN))])
async def reindex(payload: ReindexRequest, request: Request) -> ReindexResponse:
    state = get_app_state(request)
    status_result = await state.indexing_pipeline.index_directory(payload.source_dir)
    return ReindexResponse(
        total_documents=status_result.total_documents,
        indexed_documents=status_result.indexed_documents,
        failed_documents=status_result.failed_documents,
    )


@documents_router.get(
    "/status",
    response_model=IndexingStatusResponse,
    dependencies=[Depends(require_role(UserRole.ADMIN, UserRole.OMT))],
)
async def documents_status(request: Request) -> IndexingStatusResponse:
    state = get_app_state(request)
    status_result = state.indexing_pipeline.get_status()
    return IndexingStatusResponse(
        total_documents=status_result.total_documents,
        indexed_documents=status_result.indexed_documents,
        failed_documents=status_result.failed_documents,
        in_progress=status_result.in_progress,
    )
