"""General-purpose structured table grid, Markdown, JSON, and FinancialFact converter.

Works across arbitrary financial report tables without requiring Circular 200 / Circular 99 line codes.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

from .extraction import is_noise_metric
from .models import Chunk, FinancialFact, StructuredTable, TableCell

_ROMAN_OR_CODE = re.compile(r"^(?:[IVXLC]+|[A-Z]|\d{1,4}(?:\.\d+)*)\.?$", re.IGNORECASE)
_NUM_CELL = re.compile(r"^\(?\s*[-+]?\s*\d[\d.,\s]*\)?\s*%?$")
_DATE_DMY = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-]((?:19|20)\d{2})\b")
_DATE_YMD = re.compile(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b")
_QUARTER = re.compile(
    r"(?:Q|quý|quy)\s*(IV|III|II|I|[1-4])\s*[/\-\s]?\s*((?:19|20)\d{2})", re.IGNORECASE
)
_HALF_YEAR = re.compile(
    r"(?:6T|6\s*tháng|6\s*thang|bán niên|ban nien)\D{0,12}((?:19|20)\d{2})", re.IGNORECASE
)
_NINE_MONTHS = re.compile(
    r"(?:9T|9\s*tháng|9\s*thang)\D{0,12}((?:19|20)\d{2})", re.IGNORECASE
)
_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")


def _fold(text: str) -> str:
    norm = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in norm if unicodedata.category(c) != "Mn")


def _parse_vi_number(raw: str) -> float:
    cleaned = raw.replace(" ", "")
    if "." in cleaned and "," in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    elif cleaned.count(".") > 1 or ("." in cleaned and len(cleaned.rsplit(".", 1)[1]) == 3):
        cleaned = cleaned.replace(".", "")
    else:
        cleaned = cleaned.replace(",", ".")
    return float(cleaned)


def parse_table_number(raw: str) -> float | None:
    text = (raw or "").strip()
    if not text or text in {"-", "–", "—", "..."}:
        return None
    if _DATE_DMY.search(text) or _DATE_YMD.search(text):
        return None
    if not _NUM_CELL.fullmatch(text):
        return None
    negative = text.startswith("(") and text.endswith(")")
    inner = text.strip("() %").strip()
    if not inner or not any(ch.isdigit() for ch in inner):
        return None
    if re.search(r"\s", inner):
        normalized_ws = re.sub(r"\s+", " ", inner)
        if not re.fullmatch(r"[-+]?\d{1,3}(?: \d{3})+(?:,\d+)?", normalized_ws):
            return None
        inner = normalized_ws
    try:
        val = _parse_vi_number(inner)
    except ValueError:
        return None
    return -abs(val) if negative else val


def detect_table_unit(text: str) -> str | None:
    if not text:
        return None
    lower = text.lower()
    if re.search(r"nghìn\s*tỷ|ngàn\s*tỷ", lower):
        return "nghìn tỷ VND"
    if re.search(r"\btỷ(?:\s+đồng|\s+vnd)?\b", lower):
        return "tỷ VND"
    if re.search(r"\btriệu(?:\s+đồng|\s+vnd)?\b", lower):
        return "triệu VND"
    if re.search(r"\b(?:nghìn|ngàn)(?:\s+đồng|\s+vnd)?\b", lower):
        return "nghìn VND"
    if re.search(r"\busd\b", lower):
        return "USD"
    if re.search(r"\b(?:vnd|đồng)\b", lower):
        return "VND"
    if "%" in text:
        return "%"
    return None


def table_cells_to_grid(cells: list[TableCell]) -> list[list[str]]:
    if not cells:
        return []
    num_rows = max(c.row + c.row_span for c in cells)
    num_cols = max(c.col + c.col_span for c in cells)
    grid = [["" for _ in range(num_cols)] for _ in range(num_rows)]
    for cell in sorted(cells, key=lambda item: (item.row, item.col)):
        text = re.sub(r"\s+", " ", cell.text or "").strip()
        if not text:
            continue
        existing = grid[cell.row][cell.col]
        grid[cell.row][cell.col] = f"{existing} {text}".strip() if existing else text
    return grid


def grid_to_markdown(grid: list[list[str]]) -> str:
    if not grid:
        return ""

    def fmt_row(row: list[str]) -> str:
        escaped = [re.sub(r"\s+", " ", cell or "").strip().replace("|", "\\|") for cell in row]
        return "| " + " | ".join(escaped) + " |"

    lines = [fmt_row(grid[0])]
    if len(grid) > 1:
        lines.append("| " + " | ".join("---" for _ in grid[0]) + " |")
        for row in grid[1:]:
            if any((cell or "").strip() for cell in row):
                lines.append(fmt_row(row))
    return "\n".join(lines)


def _is_non_metric_header(header_text: str) -> bool:
    folded = re.sub(r"\s+", " ", _fold(header_text)).strip(" .:-")
    if not folded:
        return True
    return folded in {
        "stt",
        "so thu tu",
        "tt",
        "ma",
        "ma so",
        "code",
        "thuyet minh",
        "minh",
        "tm",
        "note",
        "notes",
        "chi tieu",
        "khoan muc",
        "noi dung",
        "don vi",
        "don vi tinh",
        "dvt",
    }


def _detect_header_row_count(grid: list[list[str]]) -> int:
    if not grid:
        return 0
    if len(grid) == 1:
        return 1
    first_row = grid[0]
    first_has_numbers = sum(parse_table_number(c) is not None for c in first_row[1:])
    if first_has_numbers > 0 and not any(_YEAR.search(c or "") for c in first_row):
        return 0
    header_rows = 1
    if len(grid) >= 3:
        second_row = grid[1]
        second_has_numbers = sum(
            parse_table_number(c) is not None
            and not re.fullmatch(r"(?:19|20)\d{2}", (c or "").strip())
            for c in second_row[1:]
        )
        second_has_period = any(
            _YEAR.search(c or "") or _DATE_DMY.search(c or "") or _QUARTER.search(c or "")
            for c in second_row
        )
        if second_has_numbers == 0 and second_has_period:
            header_rows = 2
    return header_rows


def _detect_metric_col(grid: list[list[str]], start_row: int) -> int:
    if not grid or len(grid[0]) < 3:
        return 0
    data_rows = grid[start_row:]
    if not data_rows:
        return 0
    col0_codes = 0
    col1_texts = 0
    for row in data_rows:
        c0 = (row[0] if len(row) > 0 else "").strip()
        c1 = (row[1] if len(row) > 1 else "").strip()
        if not c0 or _ROMAN_OR_CODE.fullmatch(c0):
            col0_codes += 1
        if len(c1) >= 3 and any(ch.isalpha() for ch in c1) and parse_table_number(c1) is None:
            col1_texts += 1
    if col0_codes >= max(2, int(len(data_rows) * 0.6)) and col1_texts >= max(
        2, int(len(data_rows) * 0.5)
    ):
        return 1
    return 0


def _parse_column_period(
    header_text: str, default_year: int | None
) -> tuple[str | None, int | None, str | None]:
    text = re.sub(r"\s+", " ", header_text or "").strip()
    if not text or _is_non_metric_header(text):
        return None, None, None

    if m := _DATE_YMD.search(text):
        year = int(m.group(1))
        return f"{year}-{m.group(2)}-{m.group(3)}", year, "instant"
    if m := _DATE_DMY.search(text):
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year}-{month:02d}-{day:02d}", year, "instant"
    if m := _QUARTER.search(text):
        raw_q = m.group(1).upper()
        q = {"I": "1", "II": "2", "III": "3", "IV": "4"}.get(raw_q, raw_q)
        year = int(m.group(2))
        return f"{year}-Q{q}", year, "quarter"
    if m := _HALF_YEAR.search(text):
        year = int(m.group(1))
        return f"{year}-H1", year, "half_year"
    if m := _NINE_MONTHS.search(text):
        year = int(m.group(1))
        return f"{year}-9M", year, "nine_months"
    if m := _YEAR.search(text):
        year = int(m.group(1))
        return str(year), year, "year"
    return text, default_year, None


def _build_column_headers(
    grid: list[list[str]],
    header_rows: int,
    cells: list[TableCell] | None = None,
) -> list[str]:
    num_cols = len(grid[0]) if grid else 0
    if not num_cols:
        return []
    header_matrix = [
        [grid[r][c].strip() if c < len(grid[r]) else "" for c in range(num_cols)]
        for r in range(min(header_rows, len(grid)))
    ]
    if cells:
        for cell in cells:
            text = re.sub(r"\s+", " ", cell.text or "").strip()
            if cell.row < len(header_matrix) and cell.col_span > 1 and text:
                for cc in range(cell.col, min(num_cols, cell.col + cell.col_span)):
                    if not header_matrix[cell.row][cc]:
                        header_matrix[cell.row][cc] = text
    columns: list[str] = []
    for col_idx in range(num_cols):
        parts = [header_matrix[r][col_idx] for r in range(len(header_matrix)) if header_matrix[r][col_idx]]
        columns.append(" ".join(parts) if parts else f"col_{col_idx + 1}")
    return columns


def structured_table_to_json(
    table: StructuredTable,
    *,
    page: int,
    table_index: int,
    page_text: str = "",
) -> dict[str, Any]:
    grid = table_cells_to_grid(table.cells)
    header_rows = _detect_header_row_count(grid)
    columns = _build_column_headers(grid, header_rows, table.cells)

    metric_col = _detect_metric_col(grid, header_rows)
    header_text = " ".join(columns)
    unit = detect_table_unit(header_text) or detect_table_unit(page_text)

    data_rows: list[dict[str, Any]] = []
    for row_idx, row in enumerate(grid[header_rows:], start=header_rows):
        if not any((c or "").strip() for c in row):
            continue
        metric_name = (row[metric_col] if metric_col < len(row) else "").strip()
        values: dict[str, Any] = {}
        for col_idx, col_name in enumerate(columns):
            if col_idx == metric_col or col_idx >= len(row):
                continue
            raw_val = row[col_idx].strip()
            if not raw_val:
                continue
            parsed_num = parse_table_number(raw_val)
            values[col_name] = {
                "raw": raw_val,
                "value": parsed_num,
            }
        data_rows.append(
            {
                "row_index": row_idx,
                "metric": metric_name,
                "cells": row,
                "values": values,
            }
        )

    return {
        "page": page,
        "table_index": table_index,
        "bbox": table.bbox,
        "engine": table.engine,
        "region_source": table.region_source,
        "unit": unit,
        "columns": columns,
        "rows": data_rows,
        "grid": grid,
        "warnings": list(table.warnings),
    }


def extract_facts_from_structured_table(chunk: Chunk) -> list[FinancialFact]:
    """Extract general-purpose FinancialFacts from structured table cells or grid."""
    if chunk.table_cells:
        grid = table_cells_to_grid(chunk.table_cells)
        cell_lookup = {(c.row, c.col): c for c in chunk.table_cells}
    elif chunk.table:
        grid = [[(cell or "").strip() for cell in row] for row in chunk.table]
        cell_lookup = {}
    else:
        return []

    if not grid:
        return []

    header_rows = _detect_header_row_count(grid)
    num_cols = len(grid[0])
    columns = _build_column_headers(grid, header_rows, chunk.table_cells or None)

    metric_col = _detect_metric_col(grid, header_rows)
    unit = chunk.table_unit or detect_table_unit(" ".join(columns) + " " + chunk.text[:300])

    col_numeric_values: dict[int, list[tuple[str, float]]] = {}
    for col_idx in range(num_cols):
        if col_idx == metric_col:
            continue
        vals: list[tuple[str, float]] = []
        for row in grid[header_rows:]:
            if col_idx < len(row):
                raw_cell = (row[col_idx] or "").strip()
                parsed = parse_table_number(raw_cell)
                if parsed is not None:
                    vals.append((raw_cell, parsed))
        col_numeric_values[col_idx] = vals

    has_large_value_col = any(
        any(abs(val) >= 10_000 for _, val in vals)
        for vals in col_numeric_values.values()
    )
    code_like_cols: set[int] = set()
    if has_large_value_col:
        for col_idx, col_name in enumerate(columns):
            if not re.fullmatch(r"col_\d+", col_name):
                continue
            vals = col_numeric_values.get(col_idx, [])
            if vals and all(
                abs(v) < 1000 and ("." in raw or "," not in raw) for raw, v in vals
            ):
                code_like_cols.add(col_idx)

    col_periods: dict[int, tuple[str, int | None, str | None]] = {}
    for col_idx, col_name in enumerate(columns):
        if col_idx == metric_col or col_idx in code_like_cols:
            continue
        if header_rows == 0:
            col_periods[col_idx] = (
                f"Cột {col_idx + 1}",
                chunk.year,
                "year" if chunk.year else None,
            )
            continue
        p_label, p_year, p_kind = _parse_column_period(col_name, chunk.year)
        if p_label is not None:
            col_periods[col_idx] = (p_label, p_year, p_kind)

    facts: list[FinancialFact] = []
    quality = "ocr_unverified" if chunk.extraction_method == "ocr" else "unverified"
    for row_idx, row in enumerate(grid[header_rows:], start=header_rows):
        metric = (row[metric_col] if metric_col < len(row) else "").strip()
        if (
            not metric
            or parse_table_number(metric) is not None
            or _is_non_metric_header(metric)
            or is_noise_metric(metric)
        ):
            continue
        for col_idx, (period_label, period_year, period_kind) in col_periods.items():
            if col_idx >= len(row):
                continue
            raw_val = (row[col_idx] or "").strip()
            value = parse_table_number(raw_val)
            if value is None:
                continue
            cell_obj = cell_lookup.get((row_idx, col_idx))
            fact_id = hashlib.sha1(f"{chunk.id}|st|{row_idx}|{col_idx}".encode()).hexdigest()[:16]
            facts.append(
                FinancialFact(
                    id=fact_id,
                    document_id=chunk.document_id,
                    chunk_id=chunk.id,
                    source=chunk.source,
                    ticker=chunk.ticker,
                    page=chunk.page,
                    metric=metric,
                    value=value,
                    raw_value=raw_val,
                    unit=unit,
                    period=period_year,
                    period_label=period_label,
                    period_kind=period_kind,
                    scope=chunk.scope,
                    statement="table",
                    bbox=cell_obj.bbox
                    if (cell_obj is not None and cell_obj.bbox is not None)
                    else chunk.bbox,
                    extraction_method="structured_table",
                    confidence=float(cell_obj.confidence)
                    if cell_obj is not None and cell_obj.confidence is not None
                    else 0.72,
                    quality=quality,
                    accounting_standard=chunk.accounting_standard,
                )
            )
    return facts
