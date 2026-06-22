"""
Excel ingestion for the order-management RAG pipeline.

Real-world Excel files in this domain come in (at least) two incompatible
shapes, confirmed against actual customer files:

1. MATRIX  (e.g. NonAuto_Consolidated_Customer_Data_Sheet.xlsx)
   Attribute names down column A, customer names across the header row,
   one matrix per sheet, often with multiple sheets per workbook (one per
   business segment). Top-left cell is blank because attribute labels
   start on row 2 and customer names start on column 2.

        [blank]   Whirlpool   Metaltech   Nextech
        coil ID   ...         ...         24
        pack code ...         WDPOR       ...

2. TABULAR (e.g. ESOR-Daily_report.xlsx)
   One row per record (one order), column headers are field names, no
   blank top-left cell. Wide (many columns) relative to its row count in
   a daily export.

Real files also surprised us with two more cases that must NOT be treated
as parsing failures:
   - EMPTY placeholder sheets (no cells, no images) — log and skip.
   - IMAGE_ONLY sheets (zero text cells, one or more embedded images) —
     these may or may not contain real data; we OCR them but flag the
     result as low-confidence rather than indexing it silently as fact.

`detect_sheet_shape()` classifies a sheet automatically; `ExcelWorkbookLoader`
dispatches every sheet in a workbook to the right parser. The parsing
primitives (`MatrixParser`, `TabularParser`) are deliberately free of any
Chunk/pydantic dependency so they can be reused directly by exact-lookup
tools (CDS dropdown lookup, ESOR order tools) that have no business going
through embeddings at all.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — why this file has 3 different classes
# ============================================================================
# Two real customer files (NonAuto_Consolidated_Customer_Data_Sheet.xlsx,
# ESOR-Daily_report.xlsx) turned out to need genuinely different parsing
# logic — one is an "attribute x customer" grid, the other is "one row per
# order." Rather than write one giant function with lots of if/else
# branches, this file uses a few small, focused classes that each do ONE
# job and can be tested/reused independently:
#   - `detect_sheet_shape()`      — a plain function: "what KIND of sheet is this?"
#   - `MatrixParser` / `TabularParser` — pure parsing logic, NO dependency
#     on the Chunk/pydantic model. This matters: tools/cds_lookup_tool.py
#     and tools/esor_order_tool.py need this exact same parsing logic for
#     EXACT lookups (no embeddings involved at all), so keeping the parsing
#     separate from "turn it into RAG chunks" lets both use-cases share
#     one tested implementation instead of duplicating parsing logic.
#   - `MatrixExcelLoader` / `TabularExcelLoader` — wrap a parser AND add
#     the "turn this into Chunk objects for the vector DB" step on top.
#   - `ExcelWorkbookLoader` — the top-level "given a whole workbook file,
#     figure out what's in every sheet and route each one correctly" entry
#     point used by the indexing pipeline.
#
# New OOP concept: `@property`. Methods marked `@property` (see
# `MatrixExcelLoader.customer_names` etc.) let you write
# `loader.customer_names` (looks like reading a plain attribute) instead
# of `loader.customer_names()` (a method call) — useful when a value is
# CALCULATED from internal state but you want callers to use it like a
# simple attribute. Several properties here just forward to the internal
# `self._parser` object — that's called DELEGATION: `MatrixExcelLoader`
# doesn't reimplement parsing itself, it owns a `MatrixParser` and exposes
# pieces of it through its own clean public interface.
#
# 💼 INTERVIEW ANGLE — "How would you design ingestion for very
#    inconsistent real-world Excel files?"
#   Tell this exact story: assumed one matrix shape from a written spec,
#   then got the REAL files and found a flat order table, an image-only
#   sheet (a literally unrelated screenshot, not data), and an empty
#   placeholder sheet — none of which the original design handled. The
#   fix wasn't a smarter single parser, it was SHAPE DETECTION first,
#   dispatching to the right specialized parser per sheet, and explicitly
#   reporting (not silently swallowing) sheets that don't fit any known
#   shape. That "detect, then dispatch, then report failures honestly"
#   pattern generalizes well beyond Excel files.
# ============================================================================


import io
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from models.data_models import Chunk, DocumentType
from utils.exception_handler import DocumentParsingError
from utils.helpers import generate_id, stable_hash
from logger.log_manager import log_error, log_info, log_warning

def load_dataframe(
    file_path,
    header=None,
    sheet_name=0,
):
    suffix = Path(file_path).suffix.lower()

    if suffix == ".csv":
        try:
            return pd.read_csv(
                file_path,
                header=header,
                encoding="utf-8"
            )
        except UnicodeDecodeError:
            return pd.read_csv(
                file_path,
                header=header,
                encoding="latin1"
            )

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(
            file_path,
            header=header,
            sheet_name=sheet_name
        )

    raise ValueError(
        f"Unsupported file type: {suffix}"
    )

SheetShape = str  # "matrix" | "tabular" | "image_only" | "empty"


# ---------------------------------------------------------------------- #
# Shared helpers
# ---------------------------------------------------------------------- #
def normalize_cell_text(value: Any) -> str:
    """Collapse the multi-line free text real CDS cells contain (e.g.
    'Entering unit 978\\nCUSTOMER CIX CODE 0245674\\n...') into a single
    clean line, while leaving conditional rules like
    '24 if MDW then 24 else 16.5' untouched."""
    if pd.isna(value):
        return ""
    text = str(value)
    return re.sub(r"\s+", " ", text).strip()


def _count_embedded_images(path: Path, sheet_name: str) -> int:
    from openpyxl import load_workbook

    wb = load_workbook(path, data_only=True)
    if sheet_name not in wb.sheetnames:
        return 0
    return len(getattr(wb[sheet_name], "_images", []))


def detect_sheet_shape(df_raw: pd.DataFrame, has_images: bool = False) -> SheetShape:
    """
    Classify a raw (header=None) sheet DataFrame.

    Heuristic, validated against real files:
      - No text at all, but has an embedded image -> "image_only"
      - No text at all, no image                  -> "empty"
      - Top-left cell blank AND rows >= cols        -> "matrix"
      - Otherwise                                   -> "tabular"
    """
    if df_raw.empty or df_raw.notna().sum().sum() == 0:
        return "image_only" if has_images else "empty"

    n_rows, n_cols = df_raw.shape
    top_left = df_raw.iat[0, 0]
    top_left_blank = pd.isna(top_left) or not str(top_left).strip()

    if top_left_blank and n_rows >= n_cols:
        return "matrix"
    return "tabular"


# ---------------------------------------------------------------------- #
# Pure parsers (no Chunk / pydantic dependency — reusable by exact-lookup
# tools that should never go through embeddings)
# ---------------------------------------------------------------------- #
class MatrixParser:
    """Parses one attribute x customer matrix sheet into plain data
    structures. No I/O, no Chunk objects — just structure."""

    def __init__(self, df_raw: pd.DataFrame, header_row: Optional[int] = None):
        self.df_raw = df_raw
        self.attribute_col_idx = 0
        self.header_row_idx = header_row if header_row is not None else self._detect_header_row()
        self.customer_col_map: Dict[str, int] = {}
        self.data_rows: pd.DataFrame = pd.DataFrame()
        self._parse()

    def _detect_header_row(self) -> int:
        for idx, row in self.df_raw.iterrows():
            if row.notna().sum() >= 2:
                return idx
        return 0

    def _parse(self) -> None:
        header = self.df_raw.iloc[self.header_row_idx]
        self.customer_col_map = {
            normalize_cell_text(val): col_idx
            for col_idx, val in header.items()
            if col_idx != self.attribute_col_idx and pd.notna(val) and normalize_cell_text(val)
        }
        self.data_rows = self.df_raw.iloc[self.header_row_idx + 1 :].reset_index(drop=True)

    @property
    def customer_names(self) -> List[str]:
        return list(self.customer_col_map.keys())

    def get_value(self, customer_name: str, attribute_name: str) -> Optional[str]:
        col_idx = self.customer_col_map.get(customer_name)
        if col_idx is None:
            return None
        attr_col = self.data_rows[self.attribute_col_idx].apply(normalize_cell_text)
        matches = self.data_rows[attr_col.str.lower() == attribute_name.strip().lower()]
        if matches.empty:
            return None
        value = matches.iloc[0].get(col_idx)
        text = normalize_cell_text(value)
        return text or None

    def list_attributes(self) -> List[str]:
        attrs = self.data_rows[self.attribute_col_idx].apply(normalize_cell_text)
        return [a for a in attrs.tolist() if a]

    def iter_cells(self):
        """Yield (row_idx, attribute_name, customer_name, value_text) for
        every non-blank cell."""
        for row_idx, row in self.data_rows.iterrows():
            attribute_name = normalize_cell_text(row.get(self.attribute_col_idx))
            if not attribute_name:
                continue
            for customer_name, col_idx in self.customer_col_map.items():
                value_text = normalize_cell_text(row.get(col_idx))
                if value_text:
                    yield row_idx, attribute_name, customer_name, value_text


class TabularParser:
    """Parses a flat, one-row-per-record sheet (e.g. ESOR daily export)
    into a clean DataFrame with normalized column names, plus an alias map
    so callers can refer to columns by a human-friendly name even when the
    real header has typos/trailing spaces (seen in production: 'cutomer
    name', 'account anager', 'temper rolling ')."""

    # canonical_name -> regex-ish substrings to match against normalized headers
    _ALIASES: Dict[str, List[str]] = {
        "order_number": ["order number"],
        "order_status": ["order line status", "order status"],
        "order_date": ["order creation date"],
        "customer_name": ["cutomer name", "customer name"],
        "customer_number": ["customer number"],
        "coil_id": ["coil id"],
        "specification": ["specification selection", "spec"],
        "test_report": ["test reports", "test report"],
        "surface_finish": ["surface type/surface finish", "surface finish"],
        "gauge": ["gauge"],
        "gauge_type": ["gauge type"],
        "width": ["width"],
        "weld_type": ["weld type"],
    }

    def __init__(self, df_raw: pd.DataFrame):
        header = df_raw.iloc[0]
        self.raw_columns = [normalize_cell_text(v) for v in header.tolist()]
        self.df = df_raw.iloc[1:].reset_index(drop=True)
        self.df.columns = self.raw_columns
        self._normalized_lookup = {self._norm(c): c for c in self.raw_columns}
        # Flat index: every alias *variant* phrase AND the canonical name
        # itself (underscored or spaced) all resolve to the real column.
        self._alias_index: Dict[str, str] = {}
        for canonical, variants in self._ALIASES.items():
            resolved_column = next((self._normalized_lookup[v] for v in variants if v in self._normalized_lookup), None)
            if not resolved_column:
                continue
            self._alias_index[self._norm(canonical.replace("_", " "))] = resolved_column
            for variant in variants:
                self._alias_index[self._norm(variant)] = resolved_column

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().lower()

    def resolve_column(self, field_name: str) -> Optional[str]:
        """Resolve a user-supplied field name to the actual DataFrame
        column name, preferring exact/curated matches. Convenience wrapper
        around `resolve_column_detailed` for callers that don't need the
        confidence level."""
        column, _confidence = self.resolve_column_detailed(field_name)
        return column

    def resolve_column_detailed(self, field_name: str) -> "tuple[Optional[str], str]":
        """
        Returns (resolved_column_or_None, confidence) where confidence is
        one of "exact" | "alias" | "fuzzy" | "unresolved".

        Deliberately conservative: a 0.6 cutoff let 'weld type' silently
        match 'Line type' (ratio 0.667, sharing only the generic word
        'type') against a real ESOR export — exactly the kind of wrong
        substitution that could misroute an order spec. 0.85 keeps real
        typos ('cutomer name' vs 'customer name' = 0.96) while rejecting
        that case. Callers should treat "fuzzy" results as needs-review,
        not as confirmed.
        """
        norm = self._norm(field_name)
        if norm in self._normalized_lookup:
            return self._normalized_lookup[norm], "exact"
        if norm in self._alias_index:
            return self._alias_index[norm], "alias"

        import difflib

        search_space = {**self._normalized_lookup, **self._alias_index}
        candidates = difflib.get_close_matches(norm, list(search_space.keys()), n=1, cutoff=0.85)
        if candidates:
            return search_space[candidates[0]], "fuzzy"
        return None, "unresolved"

    def to_dataframe(self) -> pd.DataFrame:
        return self.df

    def to_record_dicts(self) -> List[Dict[str, str]]:
        records = []
        for _, row in self.df.iterrows():
            record = {col: normalize_cell_text(val) for col, val in row.items() if normalize_cell_text(val)}
            if record:
                records.append(record)
        return records


# ---------------------------------------------------------------------- #
# Chunk-producing loaders (feed the RAG indexing pipeline)
# ---------------------------------------------------------------------- #
class MatrixExcelLoader:
    """Handle Excel files with attribute-value matrix structure. Public
    API kept stable for existing callers/tests: customer_names,
    get_value(), to_text_chunks()."""

    def __init__(self, file_path: Path, header_row: Optional[int] = None, sheet_name: Optional[str] = None):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise DocumentParsingError(f"File not found: {file_path}")

        try:
            self.sheet_name = sheet_name if sheet_name is not None else 0
            df_raw = load_dataframe(self.file_path, header=None, sheet_name=self.sheet_name)
        except Exception as exc:  # noqa: BLE001
            raise DocumentParsingError(f"Failed to read Excel file {self.file_path.name}: {exc}") from exc

        self._parser = MatrixParser(df_raw, header_row=header_row)
        log_info(
            "matrix_structure_parsed",
            file=self.file_path.name,
            sheet=str(self.sheet_name),
            num_customers=len(self._parser.customer_names),
            num_attribute_rows=len(self._parser.data_rows),
        )
        log_info(
            "sheet_debug",
            sheet=sheet_name,
            rows=len(df_raw),
            header_row=header_row,
        )

    @property
    def customer_names(self) -> List[str]:
        return self._parser.customer_names

    @property
    def customer_col_map(self) -> Dict[str, int]:
        return self._parser.customer_col_map

    @property
    def data_rows(self) -> pd.DataFrame:
        return self._parser.data_rows

    @property
    def attribute_col_idx(self) -> int:
        return self._parser.attribute_col_idx

    @property
    def header_row_idx(self) -> int:
        return self._parser.header_row_idx

    def get_value(self, customer_name: str, attribute_name: str) -> Optional[str]:
        return self._parser.get_value(customer_name, attribute_name)

    def to_text_chunks(self) -> List[Chunk]:
        """Convert the matrix into structured Chunk objects, one per
        (attribute, customer) cell plus one rollup chunk per customer."""
        chunks: List[Chunk] = []
        customer_profiles: Dict[str, List[str]] = {name: [] for name in self._parser.customer_names}

        for row_idx, attribute_name, customer_name, value_text in self._parser.iter_cells():
            text = f"{customer_name} | {attribute_name}: {value_text}"
            chunks.append(
                Chunk(
                    chunk_id=generate_id(f"xlsx_{stable_hash(text)}"),
                    text=text,
                    source_document=self.file_path.name,
                    source_path=str(self.file_path),
                    document_type=DocumentType.XLSX,
                    customer_name=customer_name,
                    sheet_name=str(self.sheet_name),
                    row_reference=f"row {row_idx + self._parser.header_row_idx + 2}",
                    metadata={"attribute": attribute_name, "value": value_text},
                )
            )
            customer_profiles[customer_name].append(f"{attribute_name}: {value_text}")

        for customer_name, lines in customer_profiles.items():
            if not lines:
                continue
            profile_text = f"Full profile for {customer_name}:\n" + "\n".join(lines)
            chunks.append(
                Chunk(
                    chunk_id=generate_id(f"xlsx_profile_{stable_hash(profile_text)}"),
                    text=profile_text,
                    source_document=self.file_path.name,
                    source_path=str(self.file_path),
                    document_type=DocumentType.XLSX,
                    customer_name=customer_name,
                    sheet_name=str(self.sheet_name),
                    metadata={"chunk_type": "customer_profile"},
                )
            )

        log_info("matrix_chunks_built", file=self.file_path.name, num_chunks=len(chunks))
        return chunks


class TabularExcelLoader:
    """Handle Excel files shaped as a flat record table (e.g. ESOR daily
    export: one row = one order). Produces one Chunk per record for the
    RAG fallback path, and exposes the raw, alias-resolved DataFrame for
    exact-match tools (order status lookup, source-order matching) that
    should bypass embeddings entirely."""

    def __init__(self, file_path: Path, sheet_name: Optional[str] = None):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise DocumentParsingError(f"File not found: {file_path}")

        try:
            self.sheet_name = sheet_name if sheet_name is not None else 0

            df_raw = load_dataframe(
                self.file_path,
                header=None,
                sheet_name=self.sheet_name
            )

        except Exception as exc:
            raise DocumentParsingError(
                f"Failed to read file {self.file_path.name}: {exc}"
            ) from exc

        self._parser = TabularParser(df_raw)
        log_info(
            "tabular_structure_parsed",
            file=self.file_path.name,
            sheet=str(self.sheet_name),
            num_records=len(self._parser.df),
            num_fields=len(self._parser.raw_columns),
        )

    def to_dataframe(self) -> pd.DataFrame:
        return self._parser.to_dataframe()

    def resolve_column(self, field_name: str) -> Optional[str]:
        return self._parser.resolve_column(field_name)

    def to_text_chunks(self, key_fields: Optional[List[str]] = None) -> List[Chunk]:
        """One chunk per record, formatted as 'field: value | field: value'.
        Pass `key_fields` (real or aliased column names) to put the most
        query-relevant fields first in the chunk text."""
        chunks: List[Chunk] = []
        ordered_cols = list(self._parser.raw_columns)
        if key_fields:
            resolved = [self.resolve_column(f) for f in key_fields]
            resolved = [c for c in resolved if c]
            ordered_cols = resolved + [c for c in ordered_cols if c not in resolved]

        for record in self._parser.to_record_dicts():
            ordered_items = [(c, record[c]) for c in ordered_cols if c in record]
            text = " | ".join(f"{field}: {value}" for field, value in ordered_items)
            order_number = record.get(self.resolve_column("order_number") or "", "")
            chunks.append(
                Chunk(
                    chunk_id=generate_id(f"xlsx_record_{stable_hash(text)}"),
                    text=text,
                    source_document=self.file_path.name,
                    source_path=str(self.file_path),
                    document_type=DocumentType.XLSX,
                    sheet_name=str(self.sheet_name),
                    metadata={"chunk_type": "tabular_record", "order_number": str(order_number)},
                )
            )
        log_info("tabular_chunks_built", file=self.file_path.name, num_chunks=len(chunks))
        return chunks


# ---------------------------------------------------------------------- #
# Workbook-level orchestrator
# ---------------------------------------------------------------------- #
class ExcelWorkbookLoader:
    """
    Top-level entry point used by the indexing pipeline: classifies every
    sheet in a workbook and dispatches it to the right loader. Sheets that
    are genuinely empty or image-only are skipped for the RAG index (with
    a logged reason) rather than silently mis-parsed as a matrix/table.

    `ocr_image_only_sheets=True` runs OCR on embedded images as a best
    effort, but tags the resulting chunks `low_confidence=True` so
    downstream guardrails/UI can surface that distinction — OCR'd image
    text in this domain may turn out to be unrelated filler (confirmed: a
    real customer sheet had a stock screenshot embedded, not data).
    """

    def __init__(self, file_path: Path, ocr_image_only_sheets: bool = False):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise DocumentParsingError(f"File not found: {file_path}")
        self.ocr_image_only_sheets = ocr_image_only_sheets

    def classify_sheets(self) -> Dict[str, SheetShape]:
        suffix = self.file_path.suffix.lower()

        # CSV has only one logical sheet
        if suffix == ".csv":
            df_raw = pd.read_csv(
                self.file_path,
                header=None
            )

            return {
                "CSV_DATA": detect_sheet_shape(
                    df_raw,
                    has_images=False,
                )
            }

        xls = pd.ExcelFile(self.file_path)

        result: Dict[str, SheetShape] = {}

        for sheet_name in xls.sheet_names:

            df_raw = pd.read_excel(
                xls,
                sheet_name=sheet_name,
                header=None,
            )

            has_images = (
                _count_embedded_images(
                    self.file_path,
                    sheet_name,
                ) > 0
            )

            result[sheet_name] = detect_sheet_shape(
                df_raw,
                has_images=has_images,
            )

        return result

    def load_all_chunks(self) -> List[Chunk]:
        chunks: List[Chunk] = []
        shapes = self.classify_sheets()

        for sheet_name, shape in shapes.items():
            try:
                if shape == "matrix":
                    chunks.extend(MatrixExcelLoader(self.file_path, sheet_name=sheet_name).to_text_chunks())
                elif shape == "tabular":
                    chunks.extend(TabularExcelLoader(self.file_path, sheet_name=sheet_name).to_text_chunks())
                elif shape == "image_only":
                    if self.ocr_image_only_sheets:
                        chunks.extend(self._ocr_sheet(sheet_name))
                    else:
                        log_warning("image_only_sheet_skipped", file=self.file_path.name, sheet=sheet_name)
                else:  # "empty"
                    log_info("empty_sheet_skipped", file=self.file_path.name, sheet=sheet_name)
            except Exception as exc:
                log_error(
                    "sheet_parsing_failed",
                    file=self.file_path.name,
                    sheet=sheet_name,
                    error=str(exc)
                )

        return chunks

    def _ocr_sheet(self, sheet_name: str) -> List[Chunk]:
        from openpyxl import load_workbook
        from PIL import Image
        import pytesseract

        wb = load_workbook(self.file_path, data_only=True)
        ws = wb[sheet_name]
        chunks: List[Chunk] = []
        for idx, img in enumerate(getattr(ws, "_images", [])):
            data = img._data() if callable(img._data) else img._data
            pil_image = Image.open(io.BytesIO(data) if isinstance(data, bytes) else data)
            text = normalize_cell_text(pytesseract.image_to_string(pil_image))
            if not text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=generate_id(f"xlsx_ocr_{stable_hash(text)}"),
                    text=text,
                    source_document=self.file_path.name,
                    source_path=str(self.file_path),
                    document_type=DocumentType.XLSX,
                    sheet_name=sheet_name,
                    metadata={"chunk_type": "ocr_image", "image_index": idx, "low_confidence": True},
                )
            )
        log_info("ocr_sheet_processed", file=self.file_path.name, sheet=sheet_name, num_chunks=len(chunks))
        return chunks
