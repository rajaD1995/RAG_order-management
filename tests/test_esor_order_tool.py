"""Unit tests for tools/esor_order_tool.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tools.esor_order_tool import ESOROrderTool


@pytest.fixture
def esor_workbook(tmp_path: Path) -> Path:
    rows = [
        ["Order Number", "cutomer name", "Order creation date", "Order line status",
         "specification selection", "Coil ID", "Gauge", "width"],
        [1001, "Nextech", pd.Timestamp("2024-01-10"), "Shipped", "ASTM A653", "dff", 0.50, 24],
        [1002, "Nextech", pd.Timestamp("2025-02-01"), "In Production", "ASTM A653", "dff", 0.65, 30],
        [1003, "Acme", pd.Timestamp("2024-09-01"), "Shipped", "ASTM A1011", "x12", 18, 36],
    ]
    path = tmp_path / "esor.xlsx"
    pd.DataFrame(rows).to_excel(path, header=False, index=False)
    return path


def test_get_order_status_returns_requested_orders(esor_workbook: Path):
    tool = ESOROrderTool(esor_workbook)
    result = tool.get_order_status([1001, 9999])
    assert len(result) == 1
    assert result.attrs["missing_order_numbers"] == ["9999"]


def test_find_source_order_repeat_part_when_gauge_and_width_match(esor_workbook: Path):
    tool = ESOROrderTool(esor_workbook)
    result = tool.find_source_order(
        {"specification": "ASTM A653", "coil id": "dff", "gauge": 0.65, "width": 30}
    )
    assert result["match_type"] == "repeat_part"
    assert result["source_order"]["Order Number"] == 1002


def test_find_source_order_new_part_when_gauge_or_width_differ(esor_workbook: Path):
    tool = ESOROrderTool(esor_workbook)
    result = tool.find_source_order(
        {"specification": "ASTM A653", "coil id": "dff", "gauge": 1.0, "width": 99}
    )
    assert result["match_type"] == "new_part"


def test_find_source_order_undetermined_without_gauge_and_width(esor_workbook: Path):
    tool = ESOROrderTool(esor_workbook)
    result = tool.find_source_order({"specification": "ASTM A653"})
    assert result["match_type"] == "undetermined"


def test_unresolved_field_reported_not_silently_dropped(esor_workbook: Path):
    tool = ESOROrderTool(esor_workbook)
    result = tool.find_source_order({"specification": "ASTM A653", "weld type": "TIG"})
    assert "weld type" in result["unresolved_fields"]
    assert "weld type" not in [c for c in result["matched_fields"]]


def test_batch_matching_handles_variable_fields_per_row(esor_workbook: Path):
    tool = ESOROrderTool(esor_workbook)
    criteria_table = pd.DataFrame(
        [
            {"specification": "ASTM A653", "coil id": "dff", "gauge": 0.65, "width": 30},
            {"specification": "ASTM A1011"},  # this row intentionally has far fewer fields
        ]
    )
    results = tool.find_source_orders_batch(criteria_table)
    assert results.loc[0, "match_type"] == "repeat_part"
    assert results.loc[1, "match_type"] == "undetermined"


def test_export_marks_repeat_part_rows_green(esor_workbook: Path, tmp_path: Path):
    from openpyxl import load_workbook

    tool = ESOROrderTool(esor_workbook)
    results = tool.find_source_orders_batch(
        pd.DataFrame([{"specification": "ASTM A653", "coil id": "dff", "gauge": 0.65, "width": 30}])
    )
    out_path = tool.export_results_to_excel(results, tmp_path / "out.xlsx")

    wb = load_workbook(out_path)
    ws = wb.active
    assert ws.cell(row=2, column=1).fill.start_color.rgb == "00C6EFCE"
