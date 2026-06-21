"""GET /api/v1/metrics - system performance metrics for Grafana/Prometheus
dashboards or the Streamlit admin panel."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from api.dependencies import get_app_state, require_role
from api.schemas import MetricsResponse
from models.data_models import UserRole

router = APIRouter(prefix="/api/v1/metrics", tags=["metrics"])


@router.get("", response_model=MetricsResponse, dependencies=[Depends(require_role(UserRole.ADMIN, UserRole.STAKEHOLDER))])
async def get_metrics(request: Request) -> MetricsResponse:
    state = get_app_state(request)
    snapshot = state.metric_collector.snapshot()
    return MetricsResponse(**snapshot)
