"""Dependency-light OTSL & HTML table parsers and conservative bbox line alignment.

Shared by both the local RAG package and the Google Colab GPU worker without requiring PyMuPDF.
"""

from __future__ import annotations

import html
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from bs4 import BeautifulSoup

_OTSL_CELL_TAG_RE = re.compile(r"<(?:fcel|ecel|lcel|ucel|xcel)>", re.IGNORECASE)
_OTSL_TOKEN_RE = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|nl)>", re.IGNORECASE)
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)


def _clean_cell_text(raw: str) -> str:
    text = _BR_RE.sub(" ", raw or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_match_text(raw: str) -> str:
    return re.sub(r"\s+", " ", str(raw or "")).strip()


def _box_inside_fraction(inner: Sequence[float], outer: Sequence[float]) -> float:
    ix0 = max(float(inner[0]), float(outer[0]))
    iy0 = max(float(inner[1]), float(outer[1]))
    ix1 = min(float(inner[2]), float(outer[2]))
    iy1 = min(float(inner[3]), float(outer[3]))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    area = (float(inner[2]) - float(inner[0])) * (float(inner[3]) - float(inner[1]))
    if area <= 0:
        return 0.0
    return ((ix1 - ix0) * (iy1 - iy0)) / area


def _split_otsl_rows(markup: str) -> list[list[tuple[str, str]]]:
    cleaned = re.sub(r"</?otsl>", "", markup or "", flags=re.IGNORECASE).strip()
    if not cleaned:
        return []
    matches = list(_OTSL_TOKEN_RE.finditer(cleaned))
    if not matches:
        return []

    rows: list[list[tuple[str, str]]] = []
    current_row: list[tuple[str, str]] = []
    for idx, m in enumerate(matches):
        tag = m.group(1).lower()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        payload = cleaned[start:end]
        if tag == "nl":
            if current_row:
                rows.append(current_row)
                current_row = []
            continue
        # Handle fallback models emitting bare newline between rows without <nl>.
        if current_row and "\n" in payload and not _clean_cell_text(payload):
            current_row.append((tag, ""))
            rows.append(current_row)
            current_row = []
            continue
        current_row.append((tag, _clean_cell_text(payload) if tag == "fcel" else ""))
    if current_row:
        rows.append(current_row)
    return rows


def parse_otsl_table(markup: str) -> list[dict[str, Any]]:
    """Parse OTSL (<fcel>, <ecel>, <lcel>, <ucel>, <xcel>, <nl>) into cell dicts."""
    raw_rows = _split_otsl_rows(markup)
    if not raw_rows:
        return []

    cells_by_anchor: dict[tuple[int, int], dict[str, Any]] = {}
    owner: dict[tuple[int, int], tuple[int, int]] = {}
    order: list[tuple[int, int]] = []

    for r_idx, row_tokens in enumerate(raw_rows):
        for c_idx, (tag, text) in enumerate(row_tokens):
            if tag in {"fcel", "ecel"}:
                anchor = (r_idx, c_idx)
                owner[anchor] = anchor
                cells_by_anchor[anchor] = {
                    "row": r_idx,
                    "col": c_idx,
                    "row_span": 1,
                    "col_span": 1,
                    "text": text if tag == "fcel" else "",
                    "bbox": None,
                    "confidence": None,
                }
                order.append(anchor)
            elif tag == "lcel":
                anchor = owner.get((r_idx, c_idx - 1))
                if anchor is not None:
                    owner[(r_idx, c_idx)] = anchor
                    ar, ac = anchor
                    if r_idx == ar:
                        cells_by_anchor[anchor]["col_span"] = max(
                            cells_by_anchor[anchor]["col_span"], c_idx - ac + 1
                        )
                else:
                    anchor = (r_idx, c_idx)
                    owner[anchor] = anchor
                    cells_by_anchor[anchor] = {
                        "row": r_idx,
                        "col": c_idx,
                        "row_span": 1,
                        "col_span": 1,
                        "text": "",
                        "bbox": None,
                        "confidence": None,
                    }
                    order.append(anchor)
            elif tag == "ucel":
                anchor = owner.get((r_idx - 1, c_idx))
                if anchor is not None:
                    owner[(r_idx, c_idx)] = anchor
                    ar, _ = anchor
                    cells_by_anchor[anchor]["row_span"] = max(
                        cells_by_anchor[anchor]["row_span"], r_idx - ar + 1
                    )
                else:
                    anchor = (r_idx, c_idx)
                    owner[anchor] = anchor
                    cells_by_anchor[anchor] = {
                        "row": r_idx,
                        "col": c_idx,
                        "row_span": 1,
                        "col_span": 1,
                        "text": "",
                        "bbox": None,
                        "confidence": None,
                    }
                    order.append(anchor)
            elif tag == "xcel":
                anchor = owner.get((r_idx - 1, c_idx)) or owner.get((r_idx, c_idx - 1))
                if anchor is not None:
                    owner[(r_idx, c_idx)] = anchor
                    ar, ac = anchor
                    cells_by_anchor[anchor]["row_span"] = max(
                        cells_by_anchor[anchor]["row_span"], r_idx - ar + 1
                    )
                    cells_by_anchor[anchor]["col_span"] = max(
                        cells_by_anchor[anchor]["col_span"], c_idx - ac + 1
                    )
                else:
                    anchor = (r_idx, c_idx)
                    owner[anchor] = anchor
                    cells_by_anchor[anchor] = {
                        "row": r_idx,
                        "col": c_idx,
                        "row_span": 1,
                        "col_span": 1,
                        "text": "",
                        "bbox": None,
                        "confidence": None,
                    }
                    order.append(anchor)

    return [cells_by_anchor[anchor] for anchor in order]


def _parse_span_attr(raw: Any) -> int:
    try:
        val = int(str(raw).strip())
        return max(1, min(val, 200))
    except (ValueError, TypeError):
        return 1


def parse_html_table(markup: str) -> list[dict[str, Any]]:
    """Parse an HTML <table> fragment (with rowspan/colspan) into cell dicts."""
    if not markup or "<tr" not in markup.lower():
        return []
    soup = BeautifulSoup(markup, "html.parser")
    table_el = soup.find("table")
    trs = table_el.find_all("tr") if table_el is not None else soup.find_all("tr")
    if not trs:
        return []

    cells: list[dict[str, Any]] = []
    occupied: set[tuple[int, int]] = set()
    for r_idx, tr in enumerate(trs):
        cell_tags = tr.find_all(["th", "td"], recursive=False)
        if not cell_tags:
            cell_tags = tr.find_all(["th", "td"])
        c_idx = 0
        for tag in cell_tags:
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            r_span = _parse_span_attr(tag.get("rowspan"))
            c_span = _parse_span_attr(tag.get("colspan"))
            for rr in range(r_idx, r_idx + r_span):
                for cc in range(c_idx, c_idx + c_span):
                    occupied.add((rr, cc))
            text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
            cells.append(
                {
                    "row": r_idx,
                    "col": c_idx,
                    "row_span": r_span,
                    "col_span": c_span,
                    "text": text,
                    "bbox": None,
                    "confidence": None,
                }
            )
            c_idx += c_span
    return cells


def parse_table_markup(markup: str) -> list[dict[str, Any]]:
    """Auto-detect OTSL or HTML table markup and convert into TableCell-compatible dicts."""
    raw = (markup or "").strip()
    if not raw:
        return []
    if _OTSL_CELL_TAG_RE.search(raw):
        return parse_otsl_table(raw)
    if "<table" in raw.lower() or "<tr" in raw.lower() or "<td" in raw.lower() or "<th" in raw.lower():
        return parse_html_table(raw)
    return []


def align_cells_to_lines(
    cells: Sequence[Any],
    lines: Sequence[Any],
    table_bbox: Sequence[float] | None = None,
) -> list[Any]:
    """Conservatively attach OCR line bboxes to cells only on an unambiguous 1-to-1 text match."""
    if not cells or not lines:
        return list(cells)

    lines_by_text: dict[str, list[tuple[list[float], float | None]]] = {}
    for line in lines:
        if isinstance(line, dict):
            raw_text, raw_bbox, raw_conf = line.get("text"), line.get("bbox"), line.get("confidence")
        else:
            raw_text = getattr(line, "text", None)
            raw_bbox = getattr(line, "bbox", None)
            raw_conf = getattr(line, "confidence", None)
        norm = _normalize_match_text(raw_text or "")
        if not norm or not raw_bbox or len(raw_bbox) != 4:
            continue
        coords = [float(v) for v in raw_bbox]
        if table_bbox is not None and _box_inside_fraction(coords, table_bbox) < 0.5:
            continue
        conf = float(raw_conf) if raw_conf is not None else None
        lines_by_text.setdefault(norm, []).append((coords, conf))

    cell_text_counts: Counter[str] = Counter()
    for cell in cells:
        raw_text = cell.get("text") if isinstance(cell, dict) else getattr(cell, "text", "")
        norm = _normalize_match_text(raw_text or "")
        if norm:
            cell_text_counts[norm] += 1

    aligned: list[Any] = []
    for cell in cells:
        is_dict = isinstance(cell, dict)
        cur_bbox = cell.get("bbox") if is_dict else getattr(cell, "bbox", None)
        raw_text = cell.get("text") if is_dict else getattr(cell, "text", "")
        cur_conf = cell.get("confidence") if is_dict else getattr(cell, "confidence", None)
        norm = _normalize_match_text(raw_text or "")
        if cur_bbox is None and norm and cell_text_counts.get(norm) == 1:
            matches = lines_by_text.get(norm, [])
            if len(matches) == 1:
                matched_box, matched_conf = matches[0]
                if is_dict:
                    cell = {
                        **cell,
                        "bbox": list(matched_box),
                        "confidence": matched_conf if cur_conf is None else cur_conf,
                    }
                else:
                    updates: dict[str, Any] = {"bbox": list(matched_box)}
                    if cur_conf is None and matched_conf is not None:
                        updates["confidence"] = matched_conf
                    cell = cell.model_copy(update=updates)
        aligned.append(cell)
    return aligned
