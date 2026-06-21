"""Unit tests for core/data_ingestion/excel_loader.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.data_ingestion.excel_loader import (
    MatrixExcelLoader,
    TabularExcelLoader,
    detect_sheet_shape,
)


def test_detects_customers_and_attributes(sample_matrix_xlsx: Path):
    loader = MatrixExcelLoader(sample_matrix_xlsx)
    assert set(loader.customer_names) == {"Nextech", "Acme Corp", "Globex"}


def test_get_value_exact_lookup(sample_matrix_xlsx: Path):
    loader = MatrixExcelLoader(sample_matrix_xlsx)
    assert loader.get_value("Nextech", "Coil ID") == "dff"
    assert loader.get_value("Acme Corp", "Pack Code") == "20"


def test_conditional_rule_preserved_verbatim(sample_matrix_xlsx: Path):
    loader = MatrixExcelLoader(sample_matrix_xlsx)
    value = loader.get_value("Nextech", "Pack Code")
    assert value == "24 if MDW then 24 else 16.5"


def test_to_text_chunks_produces_cell_and_profile_chunks(sample_matrix_xlsx: Path):
    loader = MatrixExcelLoader(sample_matrix_xlsx)
    chunks = loader.to_text_chunks()

    # 3 attributes x 3 customers = 9 cell chunks + 3 profile rollups = 12
    assert len(chunks) == 12

    profile_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "customer_profile"]
    assert len(profile_chunks) == 3

    nextech_cell = next(
        c for c in chunks if c.customer_name == "Nextech" and c.metadata.get("attribute") == "Coil ID"
    )
    assert "dff" in nextech_cell.text


# --- Sheet-shape detection (validated against real customer files) ---


def test_detect_shape_matrix(sample_matrix_xlsx: Path):
    df_raw = pd.read_excel(sample_matrix_xlsx, header=None)
    assert detect_sheet_shape(df_raw) == "matrix"


def test_detect_shape_tabular():
    # One row per record, populated top-left cell -> tabular, not matrix.
    df_raw = pd.DataFrame(
        [
            ["Order Number", "Coil ID", "Gauge"],
            [2006587891, "16.5\"", 0.5],
        ]
    )
    assert detect_sheet_shape(df_raw) == "tabular"


def test_detect_shape_empty_vs_image_only():
    empty_df = pd.DataFrame()
    assert detect_sheet_shape(empty_df, has_images=False) == "empty"
    assert detect_sheet_shape(empty_df, has_images=True) == "image_only"


# --- Tabular loader + safe column resolution ---


def test_tabular_loader_parses_flat_orders(tmp_path: Path):
    df = pd.DataFrame(
        [
            ["Order Number", "Coil ID", "Gauge type", "Gauge", "width"],
            [1001, "dff", "Decimal", 0.5, 24],
            [1002, "x12", "Gauge #", 18, 30],
        ]
    )
    path = tmp_path / "orders.xlsx"
    df.to_excel(path, header=False, index=False)

    loader = TabularExcelLoader(path)
    out = loader.to_dataframe()
    assert len(out) == 2
    assert loader.resolve_column("gauge type") == "Gauge type"


def test_column_resolution_never_silently_substitutes_unrelated_field(tmp_path: Path):
    """Regression for a real bug: a 0.6 fuzzy cutoff matched 'weld type' to
    an unrelated 'Line type' column (sharing only the generic word 'type').
    Resolution must come back unresolved rather than guess wrong."""
    df = pd.DataFrame([["Order Number", "Line type", "Coil ID"], [1, "A", "dff"]])
    path = tmp_path / "orders2.xlsx"
    df.to_excel(path, header=False, index=False)

    loader = TabularExcelLoader(path)
    assert loader.resolve_column("weld type") is None

