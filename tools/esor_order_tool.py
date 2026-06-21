"""
Deterministic tools over the ESOR daily order export (e.g.
ESOR-Daily_report.xlsx) — order status batch lookup, and source-order
matching for new orders.

Neither operation is a retrieval/RAG problem: "give me status for these
order numbers" and "find the most recent order matching these fields" are
exact pandas filters, not semantic search, so this module never touches
embeddings or an LLM. That also means it's fast and its answers are
exact, not probabilistic.

Source-order matching is explicitly field-flexible per the real
requirement: the caller supplies whichever fields they have for a new
order (specification, coil ID, test report, surface finish, gauge type,
weld type, ... or any other real ESOR column) — not a fixed schema. Only
the fields actually provided are used to filter; anything that can't be
resolved to a real column is reported back, never silently dropped or
mismapped (see `excel_loader.TabularParser.resolve_column_detailed` for
why that distinction matters — a loose fuzzy match once silently mapped
'weld type' to an unrelated 'Line type' column against this exact file).
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — the most important lesson in this whole file
# ============================================================================
# A real bug happened while building this: a "fuzzy string matching"
# fallback (using Python's `difflib`, which scores how similar two strings
# LOOK character-by-character) silently matched the field name "weld type"
# to a totally unrelated real column called "Line type" — because both
# strings happen to share the word "type" and difflib's similarity ratio
# (0.667) cleared the original, too-loose cutoff (0.6).
#
# Why that's dangerous here specifically: this tool feeds a MANUFACTURING
# matching decision (is this a repeat part or a new part?). A silent wrong
# field substitution wouldn't crash anything or throw an error — it would
# just confidently produce a WRONG answer that looks correct. That's worse
# than an error, because nobody would know to double-check it.
#
# The fix (in core/data_ingestion/excel_loader.py's `resolve_column_detailed`)
# wasn't "make the fuzzy matching smarter" — it was to raise the cutoff to
# 0.85 (separating real typos like "cutomer name"~"customer name" at 0.96
# from false semantic matches like "weld type"~"Line type" at 0.667), AND
# to make every resolution return a CONFIDENCE level ("exact"/"alias"/
# "fuzzy"/"unresolved") so callers can treat "fuzzy" as needs-review rather
# than ground truth, instead of silently trusting any match that clears
# some threshold.
#
# 💼 INTERVIEW ANGLE — "How do you handle messy/inconsistent real-world data?"
#   Tell this exact story. The general lesson: when an automated match
#   could be WRONG in a way that's expensive or hard to detect later
#   (manufacturing specs, financial data, medical data, ...), prefer
#   "fail loudly / report uncertainty" over "silently guess your best
#   match" — even if that means more `None`/"unresolved" results that a
#   human has to handle. A wrong-but-confident answer is usually worse
#   than an honest "I don't know."
#
# 🎓 Also note: `find_source_orders_batch()` accepts a DataFrame where
#   each ROW can have a totally different set of populated fields (some
#   rows might have gauge+width, others might not) — that's the "fields
#   may vary based on user input" requirement implemented directly: we
#   never assume a fixed schema, we just use whatever's actually present
#   in each row (`pd.notna(val)` filters out blanks per row, per call).
# ============================================================================


from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from core.data_ingestion.excel_loader import TabularExcelLoader, normalize_cell_text


def _try_float(value: Any) -> Optional[float]:
    try:
        return float(str(value).strip().rstrip('"').rstrip("'"))
    except (TypeError, ValueError):
        return None


def _values_match(a: Any, b: Any, numeric_tolerance: float = 1e-6) -> bool:
    """Case/whitespace-insensitive string match, with a numeric-aware
    fallback so '24' matches '24.0' or '24"'."""
    a_norm, b_norm = normalize_cell_text(a).lower(), normalize_cell_text(b).lower()
    if a_norm == b_norm:
        return True
    a_num, b_num = _try_float(a), _try_float(b)
    if a_num is not None and b_num is not None:
        return abs(a_num - b_num) <= numeric_tolerance
    return False


class ESOROrderTool:
    def __init__(self, file_path: str | Path, date_column: str = "Order creation date"):
        self.file_path = Path(file_path)
        self._loader = TabularExcelLoader(self.file_path)
        self.df = self._loader.to_dataframe()
        self.date_column = self._loader.resolve_column(date_column) or date_column
        self.order_number_column = self._loader.resolve_column("order_number") or "Order Number"

    # ------------------------------------------------------------------ #
    # Order status batch lookup
    # ------------------------------------------------------------------ #
    def get_order_status(self, order_numbers: List[Any], fields: Optional[List[str]] = None) -> pd.DataFrame:
        """Return a tabular subset for the given order numbers. `fields`
        (real or aliased names) limits the returned columns; defaults to
        order number, status, customer, and date for a compact view."""
        wanted_numbers = {normalize_cell_text(n) for n in order_numbers}
        mask = self.df[self.order_number_column].apply(lambda v: normalize_cell_text(v) in wanted_numbers)
        subset = self.df[mask].copy()

        found = set(subset[self.order_number_column].apply(normalize_cell_text))
        missing = wanted_numbers - found
        if missing:
            subset.attrs["missing_order_numbers"] = sorted(missing)

        if fields:
            resolved = [self._loader.resolve_column(f) for f in fields]
            resolved = [c for c in resolved if c and c in subset.columns]
            if resolved:
                subset = subset[resolved]

        return subset

    # ------------------------------------------------------------------ #
    # Source-order matching (flexible fields)
    # ------------------------------------------------------------------ #
    def find_source_order(self, criteria: Dict[str, Any]) -> Dict[str, Any]:
        """
        criteria: arbitrary {field_name: value} for a NEW order spec — any
        subset of real ESOR fields (or their aliases), not a fixed schema.

        Returns a dict:
          matched_fields:    fields actually used to filter (resolved column -> value)
          unresolved_fields: criteria keys that didn't map to a real column
          num_candidates:    how many historical orders matched all matched_fields
          source_order:      the most recent matching order (dict), or None
          match_type:        "repeat_part" | "new_part" | "undetermined" | "no_match"
        """
        matched_fields: Dict[str, Any] = {}
        unresolved_fields: List[str] = []

        for field, value in criteria.items():
            if value is None or normalize_cell_text(value) == "":
                continue
            column = self._loader.resolve_column(field)
            if column is None:
                unresolved_fields.append(field)
                continue
            matched_fields[column] = value

        if not matched_fields:
            return {
                "matched_fields": {},
                "unresolved_fields": unresolved_fields,
                "num_candidates": 0,
                "source_order": None,
                "match_type": "no_match",
            }

        mask = pd.Series(True, index=self.df.index)
        for column, value in matched_fields.items():
            mask &= self.df[column].apply(lambda v: _values_match(v, value))
        candidates = self.df[mask]

        if candidates.empty:
            return {
                "matched_fields": matched_fields,
                "unresolved_fields": unresolved_fields,
                "num_candidates": 0,
                "source_order": None,
                "match_type": "new_part",
            }

        if self.date_column in candidates.columns:
            candidates = candidates.sort_values(self.date_column, ascending=False)
        source_order = candidates.iloc[0].to_dict()

        match_type = self._classify_repeat_vs_new(criteria, source_order)

        return {
            "matched_fields": matched_fields,
            "unresolved_fields": unresolved_fields,
            "num_candidates": len(candidates),
            "source_order": source_order,
            "match_type": match_type,
        }

    def _classify_repeat_vs_new(self, criteria: Dict[str, Any], source_order: Dict[str, Any]) -> str:
        """Final check per the spec: compare gauge AND width between the
        new-order criteria and the matched source order. Both must be
        BOTH provided and BOTH equal for 'repeat_part'; if either field
        wasn't supplied at all, we can't determine repeat-vs-new honestly
        and say so rather than guessing."""
        gauge_col = self._loader.resolve_column("gauge")
        width_col = self._loader.resolve_column("width")

        criteria_gauge = self._get_criteria_value(criteria, "gauge")
        criteria_width = self._get_criteria_value(criteria, "width")

        if criteria_gauge is None or criteria_width is None or not gauge_col or not width_col:
            return "undetermined"

        gauge_match = _values_match(criteria_gauge, source_order.get(gauge_col))
        width_match = _values_match(criteria_width, source_order.get(width_col))
        return "repeat_part" if (gauge_match and width_match) else "new_part"

    @staticmethod
    def _get_criteria_value(criteria: Dict[str, Any], canonical_field: str) -> Optional[Any]:
        """criteria keys are whatever the caller typed; canonical_field is
        e.g. 'gauge' — match case-insensitively against criteria keys."""
        for key, value in criteria.items():
            if key.strip().lower() == canonical_field:
                return value
        return None

    def find_source_orders_batch(self, criteria_table: pd.DataFrame) -> pd.DataFrame:
        """
        criteria_table: one row per NEW order to match, columns are
        whatever fields the user happened to supply for that batch (may
        include blanks per row — those are simply not used as filters for
        that row). Returns the original criteria plus match_type,
        source_order_number, and num_candidates columns.
        """
        results = []
        for _, row in criteria_table.iterrows():
            criteria = {col: val for col, val in row.items() if pd.notna(val) and str(val).strip()}
            result = self.find_source_order(criteria)
            source = result["source_order"] or {}
            results.append(
                {
                    **row.to_dict(),
                    "match_type": result["match_type"],
                    "source_order_number": source.get(self.order_number_column),
                    "num_candidates": result["num_candidates"],
                    "unresolved_fields": ", ".join(result["unresolved_fields"]) or None,
                }
            )
        return pd.DataFrame(results)

    # ------------------------------------------------------------------ #
    # Export with the requested green/no-color marking
    # ------------------------------------------------------------------ #
    @staticmethod
    def export_results_to_excel(results_df: pd.DataFrame, output_path: str | Path) -> Path:
        """Write results to xlsx with repeat_part rows filled green, per
        the spec's 'mark it with green color' requirement."""
        from openpyxl import Workbook
        from openpyxl.styles import PatternFill
        from openpyxl.utils.dataframe import dataframe_to_rows

        wb = Workbook()
        ws = wb.active
        ws.title = "Source Order Matches"
        green_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")

        match_type_col_idx = None
        for row_idx, row in enumerate(dataframe_to_rows(results_df, index=False, header=True), start=1):
            ws.append(row)
            if row_idx == 1:
                match_type_col_idx = row.index("match_type") + 1 if "match_type" in row else None
                continue
            if match_type_col_idx:
                match_type_value = ws.cell(row=row_idx, column=match_type_col_idx).value
                if match_type_value == "repeat_part":
                    for col_idx in range(1, len(row) + 1):
                        ws.cell(row=row_idx, column=col_idx).fill = green_fill

        output_path = Path(output_path)
        wb.save(output_path)
        return output_path
