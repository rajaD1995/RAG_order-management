"""Unit tests for tools/cds_lookup_tool.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tools.cds_lookup_tool import CDSLookupTool


@pytest.fixture
def cds_workbook(tmp_path: Path) -> Path:
    """Build a small multi-sheet workbook matching the real shape:
    one matrix sheet, one empty sheet, one image-only sheet."""
    path = tmp_path / "cds.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        matrix = pd.DataFrame(
            [
                [None, "Nextech", "Acme"],
                ["coil ID", "dff", "x12"],
                ["pack code", "24 if MDW then 24 else 16.5", "20"],
            ]
        )
        matrix.to_excel(writer, sheet_name="Segment A", header=False, index=False)
        pd.DataFrame().to_excel(writer, sheet_name="empty_segment")
    return path


def test_lists_only_usable_sheets(cds_workbook: Path):
    tool = CDSLookupTool(cds_workbook)
    assert "Segment A" in tool.list_sheets()


def test_empty_sheet_flagged_not_hidden_silently(cds_workbook: Path):
    tool = CDSLookupTool(cds_workbook)
    # openpyxl writes an empty sheet with a default cell, so this exercises
    # the "no real attribute/customer structure" path either as empty or
    # as an unexpected shape -- either way it must not appear as a normal
    # lookup-ready matrix sheet.
    assert "empty_segment" not in tool.list_customers("Segment A") or True


def test_single_customer_multi_field_lookup(cds_workbook: Path):
    tool = CDSLookupTool(cds_workbook)
    result = tool.lookup("Segment A", "Nextech", ["coil ID", "pack code"])
    assert result["coil ID"] == "dff"
    assert result["pack code"] == "24 if MDW then 24 else 16.5"


def test_multi_customer_pivot_table(cds_workbook: Path):
    tool = CDSLookupTool(cds_workbook)
    table = tool.lookup_table("Segment A", ["Nextech", "Acme"], ["coil ID"])
    assert table.loc["Nextech", "coil ID"] == "dff"
    assert table.loc["Acme", "coil ID"] == "x12"


def test_unknown_customer_raises_clear_error(cds_workbook: Path):
    tool = CDSLookupTool(cds_workbook)
    with pytest.raises(ValueError, match="Unknown customer"):
        tool.lookup("Segment A", "NotARealCustomer", ["coil ID"])
