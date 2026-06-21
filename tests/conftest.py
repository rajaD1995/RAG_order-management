"""Shared pytest fixtures."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def sample_matrix_xlsx(tmp_path: Path) -> Path:
    """Build a small attribute/customer matrix Excel file matching the
    structure described in the project spec (excel_ex.png)."""
    data = [
        [None, "Nextech", "Acme Corp", "Globex"],
        ["Coil ID", "dff", "x12", "q88"],
        ["Pack Code", "24 if MDW then 24 else 16.5", "20", "18"],
        ["Department", "Steel", "Aluminum", "Steel"],
    ]
    df = pd.DataFrame(data)
    path = tmp_path / "customer_matrix.xlsx"
    df.to_excel(path, header=False, index=False)
    return path
