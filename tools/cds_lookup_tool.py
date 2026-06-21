"""
Deterministic, dropdown-driven lookup over the Customer Data Sheet (CDS)
matrix workbook — e.g. NonAuto_Consolidated_Customer_Data_Sheet.xlsx.

This is intentionally NOT a RAG/embedding path. When the user is selecting
sheet -> customer -> field(s) from menus rather than typing a question,
the answer is an exact cell lookup, not a retrieval problem: no
embeddings, no LLM, no hallucination risk, sub-millisecond response.

Handles the real-world shape this workbook actually has, confirmed
against the uploaded file:
  - Multiple sheets, one per business segment, each its own matrix.
  - Sheets that are empty placeholders ('industrial') or contain only an
    embedded image with no real text ('common rule') — both are skipped
    for lookup purposes and reported via `unavailable_sheets`, not
    silently treated as "no data found".
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — why is this NOT part of the RAG/chat pipeline?
# ============================================================================
# When the UI lets someone SELECT a sheet, customer, and field from
# dropdown menus (see frontend/components/cds_lookup_ui.py) instead of
# typing a free-text question, there's no ambiguity to resolve — we
# already know EXACTLY which cell they want. Running that through
# embeddings + an LLM would be slower, more expensive, AND riskier (an LLM
# could theoretically paraphrase or misstate the value). A plain dict/
# DataFrame lookup is faster, free, and 100% accurate by construction.
# This is a useful general lesson: not every "ask the system something"
# feature needs AI — use AI for the parts that genuinely need language
# understanding (open-ended chat questions), and plain code for the parts
# that are really just structured queries wearing a chat-shaped UI.
#
# 💼 INTERVIEW ANGLE — "When would you NOT use RAG/an LLM?"
#   This file is a concrete answer: whenever the "query" is actually a
#   fully-specified lookup (known sheet + known customer + known field),
#   skip retrieval and generation entirely and just look the value up
#   directly. Reach for RAG only when the input is genuinely open-ended
#   natural language that could match many different documents in ways
#   you can't predict in advance.
# ============================================================================


from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from core.data_ingestion.excel_loader import MatrixParser, detect_sheet_shape


class CDSLookupTool:
    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        self._sheet_parsers: Dict[str, MatrixParser] = {}
        self.unavailable_sheets: Dict[str, str] = {}  # sheet -> reason
        self._load()

    def _load(self) -> None:
        xls = pd.ExcelFile(self.file_path)
        for sheet_name in xls.sheet_names:
            df_raw = pd.read_excel(xls, sheet_name=sheet_name, header=None)
            has_images = self._sheet_has_images(sheet_name)
            shape = detect_sheet_shape(df_raw, has_images=has_images)

            if shape == "matrix":
                self._sheet_parsers[sheet_name] = MatrixParser(df_raw)
            elif shape == "empty":
                self.unavailable_sheets[sheet_name] = "Sheet is empty — no data entered yet."
            elif shape == "image_only":
                self.unavailable_sheets[sheet_name] = (
                    "Sheet contains only an embedded image, no extractable text. "
                    "Verify manually before relying on this sheet."
                )
            else:  # tabular shape under a CDS-style workbook is unexpected
                self.unavailable_sheets[sheet_name] = "Sheet is shaped like a flat table, not a customer matrix."

    def _sheet_has_images(self, sheet_name: str) -> bool:
        from openpyxl import load_workbook

        wb = load_workbook(self.file_path, data_only=True)
        return sheet_name in wb.sheetnames and len(getattr(wb[sheet_name], "_images", [])) > 0

    # ------------------------------------------------------------------ #
    # Dropdown population — what the UI shows the user, in order
    # ------------------------------------------------------------------ #
    def list_sheets(self) -> List[str]:
        return list(self._sheet_parsers.keys())

    def list_customers(self, sheet: str) -> List[str]:
        parser = self._sheet_parsers.get(sheet)
        return parser.customer_names if parser else []

    def list_attributes(self, sheet: str) -> List[str]:
        parser = self._sheet_parsers.get(sheet)
        return parser.list_attributes() if parser else []

    # ------------------------------------------------------------------ #
    # Lookup
    # ------------------------------------------------------------------ #
    def lookup(self, sheet: str, customer: str, attributes: List[str]) -> Dict[str, Optional[str]]:
        """Single customer, one or more attributes -> {attribute: value}."""
        if sheet in self.unavailable_sheets:
            raise ValueError(f"Sheet '{sheet}' is unavailable: {self.unavailable_sheets[sheet]}")
        parser = self._sheet_parsers.get(sheet)
        if parser is None:
            raise ValueError(f"Unknown sheet: {sheet}")
        if customer not in parser.customer_names:
            raise ValueError(f"Unknown customer '{customer}' in sheet '{sheet}'. Available: {parser.customer_names}")

        return {attr: parser.get_value(customer, attr) for attr in attributes}

    def lookup_table(self, sheet: str, customers: List[str], attributes: List[str]) -> pd.DataFrame:
        """Multiple customers x multiple attributes -> a pivot table, for
        the 'select several customers and fields' menu case."""
        if sheet in self.unavailable_sheets:
            raise ValueError(f"Sheet '{sheet}' is unavailable: {self.unavailable_sheets[sheet]}")
        parser = self._sheet_parsers.get(sheet)
        if parser is None:
            raise ValueError(f"Unknown sheet: {sheet}")

        data = {
            customer: {attr: parser.get_value(customer, attr) for attr in attributes} for customer in customers
        }
        return pd.DataFrame(data).T  # rows=customers, cols=attributes
