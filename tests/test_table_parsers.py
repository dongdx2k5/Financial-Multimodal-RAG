from __future__ import annotations

import pymupdf
import pytest
from pydantic import ValidationError

from financial_rag.config import Settings
from financial_rag.ingestion import DocumentLoader
from financial_rag.models import Chunk, StructuredTable, TableCell
from financial_rag.table_facts import extract_facts_from_structured_table, table_cells_to_grid
from financial_rag.table_parsers import (
    align_cells_to_lines,
    parse_html_table,
    parse_otsl_table,
    parse_table_markup,
)


def test_table_cell_allows_none_and_validates_coordinates():
    cell_no_box = TableCell(row=0, col=0, text="Chỉ tiêu")
    assert cell_no_box.bbox is None

    cell_ok = TableCell(row=0, col=1, text="2026", bbox=[10, 20, 100, 40])
    assert cell_ok.bbox == [10.0, 20.0, 100.0, 40.0]

    with pytest.raises(ValidationError):
        TableCell(row=0, col=2, text="bad", bbox=[1.0, 2.0, float("nan"), 4.0])
    with pytest.raises(ValidationError):
        TableCell(row=0, col=2, text="short", bbox=[1.0, 2.0, 3.0])


def test_parse_otsl_table_handles_horizontal_vertical_block_merges_and_empty_cells():
    otsl = (
        "<otsl>"
        "<fcel>Chỉ tiêu<fcel>Giai đoạn<lcel><fcel>Ghi chú<nl>"
        "<ucel><fcel>2026<fcel>2025<ucel><nl>"
        "<fcel>Khối gộp<lcel><fcel>Doanh thu<fcel>1.000.000<nl>"
        "<ucel><xcel><ecel><fcel>900.000<nl>"
        "</otsl>"
    )
    cells = parse_otsl_table(otsl)
    by_pos = {(c["row"], c["col"]): c for c in cells}

    assert by_pos[(0, 0)]["text"] == "Chỉ tiêu"
    assert by_pos[(0, 0)]["row_span"] == 2
    assert by_pos[(0, 0)]["col_span"] == 1

    assert by_pos[(0, 1)]["text"] == "Giai đoạn"
    assert by_pos[(0, 1)]["row_span"] == 1
    assert by_pos[(0, 1)]["col_span"] == 2

    assert by_pos[(0, 3)]["text"] == "Ghi chú"
    assert by_pos[(0, 3)]["row_span"] == 2

    assert by_pos[(2, 0)]["text"] == "Khối gộp"
    assert by_pos[(2, 0)]["row_span"] == 2
    assert by_pos[(2, 0)]["col_span"] == 2

    assert by_pos[(3, 2)]["text"] == ""
    assert by_pos[(3, 3)]["text"] == "900.000"
    assert all(c["bbox"] is None for c in cells)

    # Ensure grid conversion works seamlessly without bbox
    model_cells = [TableCell.model_validate(c) for c in cells]
    grid = table_cells_to_grid(model_cells)
    assert len(grid) == 4 and len(grid[0]) == 4
    assert grid[1][1] == "2026" and grid[3][3] == "900.000"


def test_parse_html_table_and_auto_detect():
    html_tbl = """
    <table>
      <thead>
        <tr><th rowspan="2">Chỉ tiêu</th><th colspan="2">Năm tài chính</th></tr>
        <tr><th>2026</th><th>2025</th></tr>
      </thead>
      <tbody>
        <tr><td>Doanh thu thuần</td><td>5.200</td><td>4.800</td></tr>
      </tbody>
    </table>
    """
    assert parse_table_markup(html_tbl) == parse_html_table(html_tbl)
    cells = [TableCell.model_validate(c) for c in parse_table_markup(html_tbl)]
    by_pos = {(c.row, c.col): c for c in cells}
    assert by_pos[(0, 0)].row_span == 2 and by_pos[(0, 0)].text == "Chỉ tiêu"
    assert by_pos[(0, 1)].col_span == 2 and by_pos[(0, 1)].text == "Năm tài chính"
    assert by_pos[(1, 1)].text == "2026"
    assert by_pos[(1, 2)].text == "2025"
    assert by_pos[(2, 1)].text == "5.200"

    assert parse_table_markup("<fcel>A<fcel>B<nl><fcel>1<fcel>2<nl>")[2]["text"] == "1"


def test_align_cells_to_lines_only_on_unique_in_table_match():
    table_bbox = [20.0, 50.0, 500.0, 200.0]
    cells = [
        {"row": 0, "col": 0, "text": "Chỉ   tiêu", "bbox": None, "confidence": None},
        {"row": 0, "col": 1, "text": "1.000", "bbox": None, "confidence": None},
        {"row": 1, "col": 0, "text": "Ngoài bảng", "bbox": None, "confidence": None},
        {"row": 1, "col": 1, "text": "Trùng ô", "bbox": None, "confidence": None},
        {"row": 1, "col": 2, "text": "Trùng ô", "bbox": None, "confidence": None},
    ]
    lines = [
        {"text": "Chỉ tiêu", "bbox": [30.0, 60.0, 140.0, 80.0], "confidence": 0.96},
        {"text": "1.000", "bbox": [200.0, 60.0, 260.0, 80.0], "confidence": 0.90},
        {"text": "1.000", "bbox": [320.0, 60.0, 380.0, 80.0], "confidence": 0.91},
        {"text": "Ngoài bảng", "bbox": [30.0, 300.0, 140.0, 320.0], "confidence": 0.95},
        {"text": "Trùng ô", "bbox": [30.0, 100.0, 140.0, 120.0], "confidence": 0.92},
    ]
    aligned = align_cells_to_lines(cells, lines, table_bbox=table_bbox)
    assert aligned[0]["bbox"] == [30.0, 60.0, 140.0, 80.0]
    assert aligned[0]["confidence"] == 0.96
    # Ambiguous (2 lines matching "1.000"), outside table_bbox, and duplicate cell text -> None
    assert aligned[1]["bbox"] is None
    assert aligned[2]["bbox"] is None
    assert aligned[3]["bbox"] is None
    assert aligned[4]["bbox"] is None


def test_decode_colab_payload_keeps_none_cell_bboxes_and_falls_back_in_facts():
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=700)
        payload = {
            "lines": [],
            "tables": [[20, 40, 480, 160]],
            "charts": [],
            "structured_tables": [
                {
                    "bbox": [20, 40, 480, 160],
                    "engine": "paddleocr_vl_1.8",
                    "cells": [
                        {"row": 0, "col": 0, "text": "Chỉ tiêu", "bbox": None},
                        {"row": 0, "col": 1, "text": "2026 (tỷ đồng)", "bbox": None},
                        {"row": 1, "col": 0, "text": "Doanh thu thuần", "bbox": None},
                        {"row": 1, "col": 1, "text": "1.250", "bbox": None},
                    ],
                }
            ],
            "warnings": [],
        }
        _, _, _, st_tables, warnings = DocumentLoader._decode_colab_page_payload(
            page, payload, 1.0, (0, 0)
        )
    assert len(st_tables) == 1
    assert len(st_tables[0].cells) == 4
    assert warnings == []
    assert st_tables[0].cells[3].text == "1.250" and st_tables[0].cells[3].bbox is None

    st = st_tables[0]
    assert isinstance(st, StructuredTable)
    chunk = Chunk(
        id="chk-none-bbox",
        document_id="doc-1",
        source="scan.pdf",
        page=1,
        text="Doanh thu thuần 1.250",
        table=table_cells_to_grid(st.cells),
        table_unit="tỷ VND",
        bbox=st.bbox,
        extraction_method="ocr",
        table_structure_engine="paddleocr_vl_1.8",
        table_cells=st.cells,
    )
    facts = extract_facts_from_structured_table(chunk)
    assert len(facts) == 1
    assert facts[0].value == 1250.0
    assert facts[0].bbox == st.bbox


def test_cache_signature_changes_on_colab_engine_chart_and_tag():
    base = DocumentLoader(colab_settings=Settings(colab_table_engine="paddleocr_vl"))
    sig_base = base._cache_signature()

    diff_engine = DocumentLoader(colab_settings=Settings(colab_table_engine="slanet_plus"))
    diff_chart_local = DocumentLoader(
        chart_extraction_enabled=False,
        colab_settings=Settings(colab_table_engine="paddleocr_vl"),
    )
    diff_chart_colab = DocumentLoader(
        colab_settings=Settings(colab_table_engine="paddleocr_vl", colab_chart_enabled=False)
    )
    diff_tag = DocumentLoader(
        colab_settings=Settings(colab_table_engine="paddleocr_vl", colab_cache_tag="pv18-v2")
    )

    assert len({sig_base, diff_engine._cache_signature(), diff_chart_local._cache_signature()}) == 3
    assert diff_chart_colab._cache_signature() != sig_base
    assert diff_tag._cache_signature() != sig_base
