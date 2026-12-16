from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from financial_rag import api
from financial_rag.config import Settings
from financial_rag.extraction import FinancialFactExtractor
from financial_rag.layout_detector import YOLOLayoutDetector
from financial_rag.models import Chunk, StructuredTable, TableCell
from financial_rag.service import FinancialRAGService
from financial_rag.table_facts import (
    extract_facts_from_structured_table,
    grid_to_markdown,
    structured_table_to_json,
    table_cells_to_grid,
)


class _FakeOnnxSession:
    def __init__(self, output: np.ndarray):
        self._output = output

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, _names, _feed):
        return [self._output]


def test_yolo_detector_supports_doclayout_post_nms_and_legacy_2class():
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        scale = min(1024 / 500.0, 1024 / 500.0)

        # 1. DocLayout-YOLO-DocStructBench post-NMS (1, 300, 6): [x1, y1, x2, y2, score, class_id]
        doclayout_out = np.zeros((1, 300, 6), dtype=np.float32)
        doclayout_out[0, 0] = [50 * scale, 80 * scale, 450 * scale, 260 * scale, 0.91, 5.0]  # table
        doclayout_out[0, 1] = [60 * scale, 290 * scale, 400 * scale, 460 * scale, 0.88, 3.0]  # figure
        doclayout_out[0, 2] = [10 * scale, 10 * scale, 100 * scale, 30 * scale, 0.95, 0.0]  # title (ignored)

        det_doc = YOLOLayoutDetector(layout_format="auto")
        det_doc._session = _FakeOnnxSession(doclayout_out)
        res_doc = det_doc.detect(page)
        assert len(res_doc["tables"]) == 1
        assert len(res_doc["charts"]) == 1
        assert res_doc["tables"][0] == pytest.approx([50.0, 80.0, 450.0, 260.0], abs=1e-4)
        assert res_doc["charts"][0] == pytest.approx([60.0, 290.0, 400.0, 460.0], abs=1e-4)

        # 2. Legacy 2-class YOLOv8 (1, 6, N): [cx, cy, w, h, score0, score1]
        legacy_out = np.zeros((1, 6, 20), dtype=np.float32)
        legacy_out[0, :, 0] = [200 * scale, 150 * scale, 300 * scale, 100 * scale, 0.92, 0.05]
        legacy_out[0, :, 1] = [250 * scale, 350 * scale, 200 * scale, 120 * scale, 0.04, 0.89]

        det_leg = YOLOLayoutDetector(layout_format="auto")
        det_leg._session = _FakeOnnxSession(legacy_out)
        res_leg = det_leg.detect(page)
        assert len(res_leg["tables"]) == 1
        assert len(res_leg["charts"]) == 1


def test_structured_table_to_json_and_general_facts():
    cells = [
        TableCell(row=0, col=0, text="STT", bbox=[10, 10, 40, 30]),
        TableCell(row=0, col=1, text="Chỉ tiêu tài chính", bbox=[40, 10, 220, 30]),
        TableCell(row=0, col=2, text="6T/2026 (tỷ đồng)", bbox=[220, 10, 340, 30]),
        TableCell(row=0, col=3, text="31/12/2025", bbox=[340, 10, 450, 30]),
        TableCell(row=1, col=0, text="1", bbox=[10, 30, 40, 50]),
        TableCell(row=1, col=1, text="Tổng doanh thu hợp nhất", bbox=[40, 30, 220, 50], confidence=0.95),
        TableCell(row=1, col=2, text="12.500,5", bbox=[220, 30, 340, 50], confidence=0.93),
        TableCell(row=1, col=3, text="10.200", bbox=[340, 30, 450, 50], confidence=0.91),
        TableCell(row=2, col=0, text="2", bbox=[10, 50, 40, 70]),
        TableCell(row=2, col=1, text="Chi phí tài chính ròng", bbox=[40, 50, 220, 70], confidence=0.90),
        TableCell(row=2, col=2, text="(1.250)", bbox=[220, 50, 340, 70], confidence=0.89),
        TableCell(row=2, col=3, text="(980)", bbox=[340, 50, 450, 70], confidence=0.88),
    ]
    st = StructuredTable(bbox=[10, 10, 450, 70], cells=cells, engine="slanet_plus", region_source="doclayout_yolo")
    grid = table_cells_to_grid(cells)
    md = grid_to_markdown(grid)
    assert "| STT | Chỉ tiêu tài chính | 6T/2026 (tỷ đồng) | 31/12/2025 |" in md

    as_json = structured_table_to_json(st, page=3, table_index=0)
    assert as_json["unit"] == "tỷ VND"
    assert len(as_json["rows"]) == 2
    assert as_json["rows"][0]["metric"] == "Tổng doanh thu hợp nhất"
    assert as_json["rows"][1]["values"]["6T/2026 (tỷ đồng)"]["value"] == -1250.0

    chunk = Chunk(
        id="chk-st-1",
        document_id="doc-1",
        source="scan.pdf",
        page=3,
        text=md,
        table=grid,
        table_unit="tỷ VND",
        bbox=st.bbox,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        table_structure_engine="slanet_plus",
        table_cells=cells,
    )
    assert FinancialFactExtractor().extract(chunk) == []

    facts = extract_facts_from_structured_table(chunk)
    assert len(facts) == 4
    assert all(f.statement == "table" and f.quality == "ocr_unverified" for f in facts)
    assert facts[0].period_label == "2026-H1" and facts[0].value == 12500.5
    assert facts[1].period_label == "2025-12-31" and facts[1].value == 10200.0
    assert facts[2].value == -1250.0
    assert FinancialFactExtractor(allow_structured_table_facts=True).extract(chunk) == facts


def test_option1_ingest_persists_table_json_facts_and_graph(tmp_path, monkeypatch):
    pdf_path = tmp_path / "scanned.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page(width=600, height=800)
        pdf.save(pdf_path)

    dpi_scale = 200.0 / 72.0

    def fake_parse_page(_settings, _png_bytes, *, dpi=200):
        return {
            "width": int(600 * dpi_scale),
            "height": int(800 * dpi_scale),
            "lines": [
                {
                    "text": "Bảng kết quả hoạt động",
                    "bbox": [40 * dpi_scale, 30 * dpi_scale, 300 * dpi_scale, 50 * dpi_scale],
                    "confidence": 0.96,
                }
            ],
            "tables": [[40 * dpi_scale, 60 * dpi_scale, 540 * dpi_scale, 200 * dpi_scale]],
            "charts": [],
            "structured_tables": [
                {
                    "bbox": [40 * dpi_scale, 60 * dpi_scale, 540 * dpi_scale, 200 * dpi_scale],
                    "engine": "slanet_plus",
                    "region_source": "doclayout_yolo",
                    "warnings": [],
                    "cells": [
                        {
                            "row": 0,
                            "col": 0,
                            "row_span": 1,
                            "col_span": 1,
                            "text": "Chỉ tiêu",
                            "bbox": [40 * dpi_scale, 60 * dpi_scale, 280 * dpi_scale, 90 * dpi_scale],
                            "confidence": 0.95,
                        },
                        {
                            "row": 0,
                            "col": 1,
                            "row_span": 1,
                            "col_span": 1,
                            "text": "2026",
                            "bbox": [280 * dpi_scale, 60 * dpi_scale, 540 * dpi_scale, 90 * dpi_scale],
                            "confidence": 0.95,
                        },
                        {
                            "row": 1,
                            "col": 0,
                            "row_span": 1,
                            "col_span": 1,
                            "text": "Lợi nhuận hoạt động",
                            "bbox": [40 * dpi_scale, 90 * dpi_scale, 280 * dpi_scale, 130 * dpi_scale],
                            "confidence": 0.94,
                        },
                        {
                            "row": 1,
                            "col": 1,
                            "row_span": 1,
                            "col_span": 1,
                            "text": "4.500",
                            "bbox": [280 * dpi_scale, 90 * dpi_scale, 540 * dpi_scale, 130 * dpi_scale],
                            "confidence": 0.92,
                        },
                    ],
                }
            ],
            "warnings": [],
        }

    monkeypatch.setattr("financial_rag.colab_client.parse_page_remote", fake_parse_page)
    cfg = Settings(
        data_dir=tmp_path / "data",
        ocr_enabled=True,
        ocr_backend="colab_gpu",
        layout_backend="colab_gpu",
        table_backend="colab_gpu",
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_table_pipeline_enabled=True,
        extract_structured_table_facts=True,
        chart_extraction_enabled=False,
    )
    service = FinancialRAGService(cfg)
    monkeypatch.setattr(api, "service", service)
    res = service.ingest(pdf_path, ticker="DGW", year=2026)
    doc_id = res["document_id"]

    assert res["facts"] == 1
    assert res["tables_exported"] == 1

    # 1. Saved JSON file on disk & served by /documents/{id}/tables
    tables_file = cfg.data_dir / "processed" / "tables" / f"{doc_id}.json"
    assert tables_file.exists()
    payload = json.loads(tables_file.read_text(encoding="utf-8"))
    assert payload["tables"][0]["rows"][0]["metric"] == "Lợi nhuận hoạt động"

    with TestClient(api.app) as client:
        resp = client.get(f"/documents/{doc_id}/tables")
        assert resp.status_code == 200
        assert resp.json()["tables"][0]["rows"][0]["values"]["2026"]["value"] == 4500.0

    # 2. Facts stored in DB and Knowledge Graph
    facts = service.store.load_facts(doc_id)
    assert len(facts) == 1 and facts[0].value == 4500.0
    graph_facts = service.graph.get_facts(doc_id)
    assert len(graph_facts) == 1 and graph_facts[0].metric == "Lợi nhuận hoạt động"

    # 3. Clean deletion removes tables JSON
    assert service.delete_document(doc_id) is True
    assert not tables_file.exists()


def test_structured_table_skips_code_and_note_placeholder_columns():
    cells = [
        TableCell(row=0, col=0, text="TÀI SẢN", bbox=[10, 10, 180, 30]),
        TableCell(row=0, col=1, text="col_2", bbox=[180, 10, 220, 30]),
        TableCell(row=0, col=2, text="col_3", bbox=[220, 10, 260, 30]),
        TableCell(row=0, col=3, text="Số cuối kỳ", bbox=[260, 10, 380, 30]),
        TableCell(row=1, col=0, text="Tài sản ngắn hạn", bbox=[10, 30, 180, 50]),
        TableCell(row=1, col=1, text="100", bbox=[180, 30, 220, 50]),
        TableCell(row=1, col=2, text="5.1", bbox=[220, 30, 260, 50]),
        TableCell(row=1, col=3, text="11.975.057.778.415", bbox=[260, 30, 380, 50]),
    ]
    chunk = Chunk(
        id="chk-code-skip",
        document_id="doc-1",
        source="scan.pdf",
        page=7,
        text="TÀI SẢN",
        table=table_cells_to_grid(cells),
        table_unit="VND",
        bbox=[10, 10, 380, 50],
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        table_structure_engine="slanet_plus",
        table_cells=cells,
    )
    facts = extract_facts_from_structured_table(chunk)
    assert len(facts) == 1
    assert facts[0].period_label == "Số cuối kỳ"
    assert facts[0].value == 11975057778415.0


def test_decode_colab_page_payload_skips_out_of_page_boxes():
    from financial_rag.ingestion import DocumentLoader

    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=700)
        payload = {
            "lines": [
                {"text": "Hợp lệ", "bbox": [20, 20, 200, 40], "confidence": 0.95},
                {"text": "Ngoài trang", "bbox": [9000, 9000, 9200, 9200], "confidence": 0.9},
            ],
            "tables": [[20, 50, 400, 200], [9000, 9000, 9500, 9500]],
            "charts": [[0, 0, 0, 0]],
            "structured_tables": [
                {
                    "bbox": [20, 50, 400, 200],
                    "cells": [
                        {"row": 0, "col": 0, "text": "Chỉ tiêu", "bbox": [20, 50, 150, 80]},
                        {"row": 0, "col": 1, "text": "Lỗi", "bbox": [0, 0, 0, 0]},
                    ],
                },
                {
                    "bbox": [9000, 9000, 9500, 9500],
                    "cells": [],
                },
            ],
            "warnings": [],
        }
        spans, tables, charts, st_tables, warnings = DocumentLoader._decode_colab_page_payload(
            page, payload, 2.0, (0, 0)
        )
    assert len(spans) == 1 and spans[0].text == "Hợp lệ"
    assert len(tables) == 1
    assert charts == []
    assert len(st_tables) == 1 and len(st_tables[0].cells) == 2
    assert st_tables[0].cells[1].text == "Lỗi"
    assert st_tables[0].cells[1].bbox is None
    assert any("Bỏ qua 1 vùng chữ OCR" in w for w in warnings)
    assert any("Bỏ qua 4 vùng bảng/biểu đồ/ô" in w for w in warnings)


def test_paddleocr_vl_merged_header_ingest_end_to_end(tmp_path, monkeypatch):
    from financial_rag.table_parsers import parse_otsl_table

    pdf_path = tmp_path / "scanned_paddle.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page(width=600, height=800)
        pdf.save(pdf_path)

    dpi_scale = 200.0 / 72.0
    otsl = (
        "<otsl>"
        "<fcel>Chỉ tiêu<fcel>Năm tài chính<lcel><nl>"
        "<ucel><fcel>2026 (tỷ đồng)<fcel>2025<nl>"
        "<fcel>Lợi nhuận gộp<fcel>3.450<fcel>3.100<nl>"
        "</otsl>"
    )
    cells = parse_otsl_table(otsl)

    def fake_parse_page(_settings, _img_bytes, *, dpi=200):
        return {
            "width": int(600 * dpi_scale),
            "height": int(800 * dpi_scale),
            "lines": [
                {
                    "text": "Lợi nhuận gộp",
                    "bbox": [45 * dpi_scale, 130 * dpi_scale, 220 * dpi_scale, 150 * dpi_scale],
                    "confidence": 0.96,
                }
            ],
            "tables": [[40 * dpi_scale, 60 * dpi_scale, 540 * dpi_scale, 220 * dpi_scale]],
            "charts": [],
            "structured_tables": [
                {
                    "bbox": [40 * dpi_scale, 60 * dpi_scale, 540 * dpi_scale, 220 * dpi_scale],
                    "engine": "paddleocr_vl_1.8",
                    "region_source": "doclayout_yolo",
                    "warnings": [],
                    "cells": cells,
                }
            ],
            "warnings": [],
        }

    monkeypatch.setattr("financial_rag.colab_client.parse_page_remote", fake_parse_page)
    cfg = Settings(
        data_dir=tmp_path / "data",
        ocr_enabled=True,
        ocr_backend="colab_gpu",
        layout_backend="colab_gpu",
        table_backend="colab_gpu",
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_table_pipeline_enabled=True,
        colab_table_engine="paddleocr_vl",
        extract_structured_table_facts=True,
        chart_extraction_enabled=False,
    )
    service = FinancialRAGService(cfg)
    res = service.ingest(pdf_path, ticker="FPT", year=2026)
    doc_id = res["document_id"]
    assert res["structured_tables"] == 1
    assert res["tables_exported"] == 1
    assert res["facts"] == 2

    tables_payload = json.loads(
        (cfg.data_dir / "processed" / "tables" / f"{doc_id}.json").read_text(encoding="utf-8")
    )
    tbl = tables_payload["tables"][0]
    assert tbl["engine"] == "paddleocr_vl_1.8"
    assert tbl["rows"][0]["metric"] == "Lợi nhuận gộp"
    assert tbl["rows"][0]["values"]["Năm tài chính 2026 (tỷ đồng)"]["value"] == 3450.0
    assert tbl["rows"][0]["values"]["Năm tài chính 2025"]["value"] == 3100.0

    facts = service.store.load_facts(doc_id)
    assert len(facts) == 2
    assert {f.period_label for f in facts} == {"2026", "2025"}
    # Cell bbox was None -> safely fell back to table bbox
    assert all(f.bbox == pytest.approx([40.0, 60.0, 540.0, 220.0], abs=0.2) for f in facts)
    assert len(service.graph.get_facts(doc_id)) == 2

