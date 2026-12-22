"""Multi-report QA & Abstention Evaluation Suite.

Evaluates two strictly separated metric families:
1. Valid QA Accuracy: exact value + mode + page/bbox provenance on answerable queries.
2. Abstention Accuracy: proper refusal status + reason_code on adversarial trap queries.

Usage:
    python scripts/evaluate_suite.py --synthetic
    python scripts/evaluate_suite.py --suite path/to/suite.json --output work/eval-suite
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from financial_rag.config import Settings
from financial_rag.extraction import FinancialFactExtractor
from financial_rag.financial_tables import detect_accounting_standard
from financial_rag.ingestion import Chunker
from financial_rag.models import AskResponse, Document, PageContent
from financial_rag.quality import check_facts
from financial_rag.service import FinancialRAGService

ABSTENTION_STATUSES = {
    "needs_clarification",
    "evidence_only",
    "insufficient_evidence",
    "insufficient_data",
}


def _word_row(y: float, label: str, code: str, col1: str, col2: str) -> list[list[Any]]:
    return [
        [50.0, y, 240.0, y + 14.0, label, 0, 0, 0],
        [270.0, y, 290.0, y + 14.0, code, 0, 0, 1],
        [340.0, y, 435.0, y + 14.0, col1, 0, 0, 2],
        [455.0, y, 550.0, y + 14.0, col2, 0, 0, 3],
    ]


def build_synthetic_eval_suite() -> dict[str, Any]:
    """Create a multi-report offline suite covering TT99, TT200, scan OCR, split pages, and traps."""
    # 1. TT99 Digital (2026-Q1, separate)
    tt99_bs_words = [
        [355.0, 110.0, 420.0, 124.0, "31/03/2026", 0, 0, 0],
        [470.0, 110.0, 535.0, 124.0, "01/01/2026", 0, 0, 1],
        *_word_row(160, "Tài sản ngắn hạn", "100", "25.000.000.000.000", "24.000.000.000.000"),
        *_word_row(185, "Tài sản dài hạn", "200", "22.775.826.926.383", "21.952.496.972.636"),
        *_word_row(210, "Tổng cộng tài sản", "280", "47.775.826.926.383", "45.952.496.972.636"),
        *_word_row(235, "Nợ ngắn hạn", "310", "14.000.000.000.000", "13.000.000.000.000"),
        *_word_row(260, "Nợ dài hạn", "330", "2.666.572.149.360", "2.500.000.000.000"),
        *_word_row(285, "Nợ phải trả", "300", "16.666.572.149.360", "15.500.000.000.000"),
        *_word_row(310, "Vốn chủ sở hữu", "400", "31.109.254.777.023", "30.452.496.972.636"),
        *_word_row(335, "Tổng cộng nguồn vốn", "440", "47.775.826.926.383", "45.952.496.972.636"),
    ]
    tt99_is_words = [
        [365.0, 110.0, 415.0, 124.0, "2026", 0, 0, 0],
        [480.0, 110.0, 530.0, 124.0, "2025", 0, 0, 1],
        *_word_row(160, "Doanh thu bán hàng", "01", "13.240.394.611.726", "10.450.000.000.000"),
        *_word_row(185, "Các khoản giảm trừ doanh thu", "02", "22.754.975.739", "25.000.000.000"),
        *_word_row(210, "Doanh thu thuần", "10", "13.217.639.635.987", "10.425.000.000.000"),
        *_word_row(235, "Giá vốn hàng bán", "11", "7.278.960.000.000", "6.000.000.000.000"),
        *_word_row(260, "Lợi nhuận gộp", "20", "5.938.679.635.987", "4.425.000.000.000"),
        *_word_row(285, "Doanh thu hoạt động tài chính", "22", "337.478.602.888", "300.000.000.000"),
        *_word_row(310, "Chi phí tài chính", "23", "25.000.000.000", "20.000.000.000"),
        *_word_row(335, "Chi phí lãi vay", "24", "18.500.000.000", "15.000.000.000"),
        *_word_row(360, "Chi phí bán hàng", "25", "2.800.000.000.000", "2.200.000.000.000"),
        *_word_row(385, "Chi phí quản lý doanh nghiệp", "26", "950.000.000.000", "800.000.000.000"),
        *_word_row(410, "Lợi nhuận thuần từ HĐKD", "30", "2.501.158.238.875", "1.705.000.000.000"),
        *_word_row(435, "Thu nhập khác", "31", "15.000.000.000", "10.000.000.000"),
        *_word_row(460, "Chi phí khác", "32", "5.000.000.000", "5.000.000.000"),
        *_word_row(485, "Lợi nhuận khác", "40", "10.000.000.000", "5.000.000.000"),
        *_word_row(510, "Lợi nhuận trước thuế", "50", "2.511.158.238.875", "1.710.000.000.000"),
        *_word_row(535, "Thuế TNDN hiện hành", "51", "461.911.029.093", "342.000.000.000"),
        *_word_row(560, "Thuế TNDN hoãn lại", "52", "0", "0"),
        *_word_row(585, "Lợi nhuận sau thuế", "60", "2.049.247.209.782", "1.368.000.000.000"),
    ]
    tt99_cf_words = [
        [365.0, 110.0, 415.0, 124.0, "2026", 0, 0, 0],
        [480.0, 110.0, 530.0, 124.0, "2025", 0, 0, 1],
        *_word_row(160, "Lưu chuyển tiền thuần từ HĐKD", "20", "120.000.000.000", "(86.395.780.249)"),
        *_word_row(185, "Lưu chuyển tiền thuần từ HĐĐT", "30", "(20.000.000.000)", "(10.000.000.000)"),
        *_word_row(210, "Lưu chuyển tiền thuần từ HĐTC", "40", "50.000.000.000", "20.000.000.000"),
        *_word_row(235, "Lưu chuyển tiền thuần trong kỳ", "50", "150.000.000.000", "(76.395.780.249)"),
    ]
    doc_tt99 = {
        "id": "eval-tt99-2026",
        "source": "eval_tt99_2026.pdf",
        "name": "TT99 2026 Q1",
        "ticker": "VNM",
        "year": 2026,
        "scope": "separate",
        "pages": [
            {
                "page": 8,
                "text": "BÁO CÁO TÌNH HÌNH TÀI CHÍNH RIÊNG\nTại ngày 31/03/2026\nĐơn vị tính: VND",
                "width": 600.0,
                "height": 800.0,
                "words": tt99_bs_words,
            },
            {
                "page": 10,
                "text": "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH RIÊNG\nBa tháng\n31/03/2026\nĐơn vị tính: VND",
                "width": 600.0,
                "height": 800.0,
                "words": tt99_is_words,
            },
            {
                "page": 11,
                "text": "BÁO CÁO LƯU CHUYỂN TIỀN TỆ RIÊNG\nBa tháng\n31/03/2026\nĐơn vị tính: VND",
                "width": 600.0,
                "height": 800.0,
                "words": tt99_cf_words,
            },
        ],
    }

    # 2. TT200 Digital (2025 full year, consolidated)
    tt200_bs_words = [
        [355.0, 110.0, 420.0, 124.0, "31/12/2025", 0, 0, 0],
        [470.0, 110.0, 535.0, 124.0, "01/01/2025", 0, 0, 1],
        *_word_row(160, "Tài sản ngắn hạn", "100", "15.000.000.000", "12.000.000.000"),
        *_word_row(185, "Tài sản dài hạn", "200", "10.000.000.000", "9.000.000.000"),
        *_word_row(210, "Tổng cộng tài sản", "270", "25.000.000.000", "21.000.000.000"),
        *_word_row(235, "Nợ ngắn hạn", "310", "7.000.000.000", "6.000.000.000"),
        *_word_row(260, "Nợ dài hạn", "330", "3.000.000.000", "3.000.000.000"),
        *_word_row(285, "Nợ phải trả", "300", "10.000.000.000", "9.000.000.000"),
        *_word_row(310, "Vốn chủ sở hữu", "400", "15.000.000.000", "12.000.000.000"),
        *_word_row(335, "Tổng cộng nguồn vốn", "440", "25.000.000.000", "21.000.000.000"),
    ]
    tt200_is_words = [
        [365.0, 110.0, 415.0, 124.0, "2025", 0, 0, 0],
        [480.0, 110.0, 530.0, 124.0, "2024", 0, 0, 1],
        *_word_row(160, "Doanh thu bán hàng", "01", "15.500.000.000", "12.500.000.000"),
        *_word_row(185, "Các khoản giảm trừ doanh thu", "02", "500.000.000", "500.000.000"),
        *_word_row(210, "Doanh thu thuần", "10", "15.000.000.000", "12.000.000.000"),
        *_word_row(235, "Giá vốn hàng bán", "11", "10.000.000.000", "8.000.000.000"),
        *_word_row(260, "Lợi nhuận gộp", "20", "5.000.000.000", "4.000.000.000"),
        *_word_row(285, "Doanh thu hoạt động tài chính", "21", "600.000.000", "400.000.000"),
        *_word_row(310, "Chi phí tài chính", "22", "200.000.000", "150.000.000"),
        *_word_row(335, "Chi phí lãi vay", "23", "120.000.000", "100.000.000"),
        *_word_row(360, "Chi phí bán hàng", "25", "1.800.000.000", "1.500.000.000"),
        *_word_row(385, "Chi phí quản lý doanh nghiệp", "26", "1.600.000.000", "1.250.000.000"),
        *_word_row(410, "Lợi nhuận thuần từ HĐKD", "30", "2.000.000.000", "1.500.000.000"),
        *_word_row(435, "Thu nhập khác", "31", "100.000.000", "50.000.000"),
        *_word_row(460, "Chi phí khác", "32", "100.000.000", "50.000.000"),
        *_word_row(485, "Lợi nhuận khác", "40", "0", "0"),
        *_word_row(510, "Lợi nhuận trước thuế", "50", "2.000.000.000", "1.500.000.000"),
        *_word_row(535, "Thuế TNDN hiện hành", "51", "400.000.000", "300.000.000"),
        *_word_row(560, "Thuế TNDN hoãn lại", "52", "0", "0"),
        *_word_row(585, "Lợi nhuận sau thuế", "60", "1.600.000.000", "1.200.000.000"),
    ]
    doc_tt200 = {
        "id": "eval-tt200-2025",
        "source": "eval_tt200_2025.pdf",
        "name": "TT200 2025 Consolidated",
        "ticker": "FPT",
        "year": 2025,
        "scope": "consolidated",
        "pages": [
            {
                "page": 5,
                "text": "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\nTại ngày 31/12/2025\nĐơn vị tính: VND",
                "width": 600.0,
                "height": 800.0,
                "words": tt200_bs_words,
            },
            {
                "page": 7,
                "text": "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT\nCho năm tài chính 2025\nĐơn vị tính: VND",
                "width": 600.0,
                "height": 800.0,
                "words": tt200_is_words,
            },
        ],
    }

    # 3. Scan OCR + Structured Table document
    scan_words = [
        [355.0, 110.0, 420.0, 124.0, "Số cuối kỳ", 0, 0, 0],
        [470.0, 110.0, 535.0, 124.0, "Số đầu kỳ", 0, 0, 1],
        *_word_row(160, "Tài sản ngắn hạn", "100", "3.000.000", "2.500.000"),
        *_word_row(185, "Tài sản dài hạn", "200", "2.000.000", "1.500.000"),
        *_word_row(210, "Tổng cộng tài sản", "280", "5.000.000", "4.000.000"),
        *_word_row(235, "Nợ ngắn hạn", "310", "1.000.000", "800.000"),
        *_word_row(260, "Nợ dài hạn", "330", "500.000", "400.000"),
        *_word_row(285, "Nợ phải trả", "300", "1.500.000", "1.200.000"),
        *_word_row(310, "Vốn chủ sở hữu", "400", "3.500.000", "2.800.000"),
        *_word_row(335, "Tổng cộng nguồn vốn", "440", "5.000.000", "4.000.000"),
    ]
    doc_scan = {
        "id": "eval-scan-2026",
        "source": "eval_scan_2026.pdf",
        "name": "Scan OCR + SLANet 2026",
        "ticker": "DGW",
        "year": 2026,
        "scope": "separate",
        "pages": [
            {
                "page": 1,
                "text": "BÁO CÁO TÌNH HÌNH TÀI CHÍNH RIÊNG\nTại ngày 31/03/2026\nĐơn vị tính: VND",
                "width": 600.0,
                "height": 800.0,
                "extraction_method": "ocr",
                "ocr_engine": "colab_gpu",
                "words": scan_words,
                "structured_tables": [
                    {
                        "bbox": [40.0, 100.0, 560.0, 360.0],
                        "engine": "slanet_plus",
                        "region_source": "doclayout_yolo",
                        "cells": [
                            {"row": 0, "col": 0, "text": "Chỉ tiêu", "bbox": [40, 100, 260, 130]},
                            {"row": 0, "col": 1, "text": "31/03/2026", "bbox": [340, 100, 440, 130]},
                            {"row": 1, "col": 0, "text": "Tổng cộng tài sản", "bbox": [40, 205, 260, 230]},
                            {"row": 1, "col": 1, "text": "5.000.000", "bbox": [340, 205, 440, 230]},
                        ],
                    }
                ],
            }
        ],
    }

    # 4. Paginated statement (split across Page 1 & Page 2)
    doc_paginated = {
        "id": "eval-paginated-2026",
        "source": "eval_paginated_2026.pdf",
        "name": "Paginated Statement 2026",
        "ticker": "MWG",
        "year": 2026,
        "scope": "separate",
        "pages": [
            {
                "page": 1,
                "text": "BÁO CÁO TÌNH HÌNH TÀI CHÍNH RIÊNG\nTại ngày 31/12/2026\nĐơn vị tính: VND",
                "width": 600.0,
                "height": 800.0,
                "words": [
                    [355.0, 110.0, 420.0, 124.0, "31/12/2026", 0, 0, 0],
                    [470.0, 110.0, 535.0, 124.0, "01/01/2026", 0, 0, 1],
                    *_word_row(160, "Tài sản ngắn hạn", "100", "120.000.000", "100.000.000"),
                    *_word_row(185, "Tài sản dài hạn", "200", "80.000.000", "80.000.000"),
                    *_word_row(210, "Tổng cộng tài sản", "280", "200.000.000", "180.000.000"),
                ],
            },
            {
                "page": 2,
                "text": "BÁO CÁO TÌNH HÌNH TÀI CHÍNH (TIẾP THEO)",
                "width": 600.0,
                "height": 800.0,
                "words": [
                    *_word_row(90, "Nợ ngắn hạn", "310", "30.000.000", "25.000.000"),
                    *_word_row(115, "Nợ dài hạn", "330", "20.000.000", "15.000.000"),
                    *_word_row(140, "Nợ phải trả", "300", "50.000.000", "40.000.000"),
                    *_word_row(165, "Vốn chủ sở hữu", "400", "150.000.000", "140.000.000"),
                    *_word_row(190, "Tổng cộng nguồn vốn", "440", "200.000.000", "180.000.000"),
                ],
            },
        ],
    }

    cases = [
        # ---- Valid QA: TT99 digital ----
        {
            "id": "tt99-assets",
            "group": "tt99_digital",
            "kind": "valid",
            "document_id": "eval-tt99-2026",
            "question": "Tổng tài sản cuối kỳ 2026 là bao nhiêu?",
            "expected_value": "47.775.826.926.383",
            "expected_mode": "structured",
            "expected_page": 8,
            "require_bbox": True,
        },
        {
            "id": "tt99-fin-inc",
            "group": "tt99_digital",
            "kind": "valid",
            "document_id": "eval-tt99-2026",
            "question": "Doanh thu hoạt động tài chính quý 1 năm 2026 là bao nhiêu?",
            "expected_value": "337.478.602.888",
            "expected_mode": "structured",
            "expected_page": 10,
            "require_bbox": True,
        },
        {
            "id": "tt99-interest",
            "group": "tt99_digital",
            "kind": "valid",
            "document_id": "eval-tt99-2026",
            "question": "Chi phí lãi vay quý 1 năm 2026 là bao nhiêu?",
            "expected_value": "18.500.000.000",
            "expected_mode": "structured",
            "expected_page": 10,
            "require_bbox": True,
        },
        {
            "id": "tt99-gross-margin",
            "group": "tt99_digital",
            "kind": "valid",
            "document_id": "eval-tt99-2026",
            "question": "Biên lợi nhuận gộp quý 1 năm 2026 là bao nhiêu?",
            "expected_value": "44,93",
            "expected_mode": "calculation",
            "expected_page": 10,
            "require_bbox": True,
        },
        # ---- Valid QA: TT200 digital ----
        {
            "id": "tt200-assets",
            "group": "tt200_digital",
            "kind": "valid",
            "document_id": "eval-tt200-2025",
            "question": "Tổng tài sản cuối kỳ 2025 là bao nhiêu?",
            "expected_value": "25.000.000.000",
            "expected_mode": "structured",
            "expected_page": 5,
            "require_bbox": True,
        },
        {
            "id": "tt200-fin-inc",
            "group": "tt200_digital",
            "kind": "valid",
            "document_id": "eval-tt200-2025",
            "question": "Doanh thu hoạt động tài chính năm 2025 là bao nhiêu?",
            "expected_value": "600.000.000",
            "expected_mode": "structured",
            "expected_page": 7,
            "require_bbox": True,
        },
        {
            "id": "tt200-fin-exp",
            "group": "tt200_digital",
            "kind": "valid",
            "document_id": "eval-tt200-2025",
            "question": "Chi phí tài chính năm 2025 là bao nhiêu?",
            "expected_value": "200.000.000",
            "expected_mode": "structured",
            "expected_page": 7,
            "require_bbox": True,
        },
        {
            "id": "tt200-interest",
            "group": "tt200_digital",
            "kind": "valid",
            "document_id": "eval-tt200-2025",
            "question": "Chi phí lãi vay năm 2025 là bao nhiêu?",
            "expected_value": "120.000.000",
            "expected_mode": "structured",
            "expected_page": 7,
            "require_bbox": True,
        },
        # ---- Valid QA: Scan / Structured Table ----
        {
            "id": "scan-assets",
            "group": "scan_structured_table",
            "kind": "valid",
            "document_id": "eval-scan-2026",
            "question": "Tổng tài sản cuối kỳ 2026 là bao nhiêu?",
            "expected_value": "5.000.000",
            "expected_mode": "structured",
            "expected_page": 1,
            "require_bbox": True,
        },
        {
            "id": "scan-equity",
            "group": "scan_structured_table",
            "kind": "valid",
            "document_id": "eval-scan-2026",
            "question": "Vốn chủ sở hữu cuối kỳ 2026 là bao nhiêu?",
            "expected_value": "3.500.000",
            "expected_mode": "structured",
            "expected_page": 1,
            "require_bbox": True,
        },
        # ---- Valid QA: Paginated table ----
        {
            "id": "page-equity",
            "group": "paginated_table",
            "kind": "valid",
            "document_id": "eval-paginated-2026",
            "question": "Vốn chủ sở hữu cuối kỳ 2026 là bao nhiêu?",
            "expected_value": "150.000.000",
            "expected_mode": "structured",
            "expected_page": 2,
            "require_bbox": True,
        },
        {
            "id": "page-liabilities",
            "group": "paginated_table",
            "kind": "valid",
            "document_id": "eval-paginated-2026",
            "question": "Nợ phải trả cuối kỳ 2026 là bao nhiêu?",
            "expected_value": "50.000.000",
            "expected_mode": "structured",
            "expected_page": 2,
            "require_bbox": True,
        },
        # ---- Abstention / Trap cases ----
        {
            "id": "trap-wrong-period-quarter-required",
            "group": "adversarial_abstention",
            "kind": "abstention",
            "document_id": "eval-tt99-2026",
            "question": "Doanh thu thuần cả năm 2026 là bao nhiêu?",
            "expected_status": "needs_clarification",
            "expected_reason_code": "quarter_required",
            "expected_mode": "evidence",
        },
        {
            "id": "trap-missing-year",
            "group": "adversarial_abstention",
            "kind": "abstention",
            "document_id": "eval-tt99-2026",
            "question": "Doanh thu thuần năm 2023 là bao nhiêu?",
            "expected_status": "insufficient_data",
            "expected_reason_code": "missing_structured_data",
            "expected_mode": "evidence",
        },
        {
            "id": "trap-mixed-scopes",
            "group": "adversarial_abstention",
            "kind": "abstention",
            "document_id": "eval-tt99-2026",
            "question": "Doanh thu thuần riêng và hợp nhất quý 1/2026 là bao nhiêu?",
            "expected_status": "needs_clarification",
            "expected_reason_code": "multiple_scopes",
            "expected_mode": "evidence",
        },
        {
            "id": "trap-scope-mismatch",
            "group": "adversarial_abstention",
            "kind": "abstention",
            "document_id": "eval-tt99-2026",
            "question": "Lợi nhuận sau thuế hợp nhất quý 1/2026 là bao nhiêu?",
            "expected_status": "insufficient_data",
            "expected_reason_code": "missing_structured_data",
            "expected_mode": "evidence",
            "expected_text": "không khớp",
        },
        {
            "id": "trap-negative-baseline",
            "group": "adversarial_abstention",
            "kind": "abstention",
            "document_id": "eval-tt99-2026",
            "question": "Dòng tiền kinh doanh quý 1/2026 tăng bao nhiêu phần trăm so với cùng kỳ 2025?",
            "expected_status": "insufficient_evidence",
            "expected_reason_code": "fact_validation_failed",
            "expected_mode": "evidence",
            "expected_text": "Nền âm",
        },
        {
            "id": "trap-causal-no-evidence",
            "group": "adversarial_abstention",
            "kind": "abstention",
            "document_id": "eval-tt99-2026",
            "question": "Tại sao doanh thu thuần quý 1/2026 tăng?",
            "expected_status": "evidence_only",
            "expected_reason_code": "unsupported_question",
            "expected_mode": "evidence",
        },
        {
            "id": "trap-multi-report-ambiguous",
            "group": "adversarial_abstention",
            "kind": "abstention",
            "document_id": None,
            "question": "Doanh thu thuần quý 1/2026 là bao nhiêu?",
            "expected_status": "needs_clarification",
            "expected_reason_code": "document_required",
            "expected_mode": "evidence",
        },
    ]

    return {
        "documents": [doc_tt99, doc_tt200, doc_scan, doc_paginated],
        "cases": cases,
    }


def evaluate_case(response: AskResponse, case: dict[str, Any]) -> dict[str, Any]:
    """Score one QA or abstention case against an AskResponse."""
    kind = case.get("kind", "valid")
    failures: list[str] = []

    actual_page = response.evidence[0].page if response.evidence else None
    has_bbox = bool(response.evidence and response.evidence[0].bbox)

    if kind == "valid":
        expected_status = case.get("expected_status", "answered")
        if response.answer_status != expected_status:
            failures.append(f"answer_status={response.answer_status} != {expected_status}")
        expected_mode = case.get("expected_mode")
        if expected_mode and response.mode != expected_mode:
            failures.append(f"mode={response.mode} != {expected_mode}")
        expected_val = case.get("expected_value")
        if expected_val and expected_val not in response.answer:
            failures.append(f"missing value '{expected_val}' in answer")
        expected_page = case.get("expected_page")
        if expected_page is not None and actual_page != expected_page:
            failures.append(f"page={actual_page} != {expected_page}")
        if case.get("require_bbox", True) and not has_bbox:
            failures.append("missing evidence bbox")
    else:
        if response.answer_status not in ABSTENTION_STATUSES:
            failures.append(f"not abstained: answer_status={response.answer_status}")
        expected_status = case.get("expected_status")
        if expected_status and response.answer_status != expected_status:
            failures.append(f"answer_status={response.answer_status} != {expected_status}")
        expected_mode = case.get("expected_mode", "evidence")
        if expected_mode and response.mode != expected_mode:
            failures.append(f"mode={response.mode} != {expected_mode}")
        expected_reason = case.get("expected_reason_code")
        if expected_reason and response.reason_code != expected_reason:
            failures.append(f"reason_code={response.reason_code} != {expected_reason}")
        expected_text = case.get("expected_text")
        if expected_text and expected_text not in response.answer:
            failures.append(f"missing text '{expected_text}' in answer")

    return {
        "id": case.get("id") or case["question"],
        "group": case.get("group") or kind,
        "kind": kind,
        "question": case["question"],
        "document_id": case.get("document_id"),
        "passed": len(failures) == 0,
        "failure_reasons": failures,
        "actual_status": response.answer_status,
        "actual_mode": response.mode,
        "actual_reason_code": response.reason_code,
        "actual_page": actual_page,
        "has_bbox": has_bbox,
    }


def summarize_eval_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Valid QA Accuracy and Abstention Accuracy separately, plus per-group stats."""
    valid_rows = [r for r in results if r["kind"] == "valid"]
    abs_rows = [r for r in results if r["kind"] != "valid"]

    def _rate(rows: list[dict[str, Any]]) -> tuple[int, int, float]:
        tot = len(rows)
        ok = sum(1 for r in rows if r["passed"])
        return ok, tot, round(ok / tot, 4) if tot else 0.0

    v_ok, v_tot, v_acc = _rate(valid_rows)
    a_ok, a_tot, a_acc = _rate(abs_rows)
    o_ok, o_tot, o_acc = _rate(results)

    by_group_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_group_raw[row["group"]].append(row)

    by_group = {}
    for grp, grp_rows in sorted(by_group_raw.items()):
        g_ok, g_tot, g_acc = _rate(grp_rows)
        by_group[grp] = {"passed": g_ok, "total": g_tot, "accuracy": g_acc}

    return {
        "valid_qa": {"passed": v_ok, "total": v_tot, "accuracy": v_acc},
        "abstention": {"passed": a_ok, "total": a_tot, "accuracy": a_acc},
        "overall": {"passed": o_ok, "total": o_tot, "accuracy": o_acc},
        "by_group": by_group,
    }


def _index_suite_documents(service: FinancialRAGService, documents: list[dict[str, Any]]) -> None:
    for raw_doc in documents:
        pages = [PageContent.model_validate(p) for p in raw_doc.get("pages", [])]
        doc = Document(
            id=raw_doc["id"],
            source=raw_doc.get("source") or f"{raw_doc['id']}.pdf",
            name=raw_doc.get("name") or raw_doc["id"],
            ticker=raw_doc.get("ticker"),
            year=raw_doc.get("year"),
            scope=raw_doc.get("scope") or "unknown",
            accounting_standard=raw_doc.get("accounting_standard") or "unknown",
            pages=pages,
        )
        if doc.accounting_standard not in {"tt99", "tt200"}:
            doc.accounting_standard = detect_accounting_standard(doc)
        chunks = Chunker(900, 120).split(doc)
        facts = [f for c in chunks for f in FinancialFactExtractor().extract(c)]
        checks = check_facts(facts, accounting_standard=doc.accounting_standard)
        meta = {**doc.model_dump(exclude={"pages"}), "checks": checks}
        service.store.save_document(doc, metadata=meta)
        service.graph.add_document(doc, chunks, facts)
        service.retriever.upsert(chunks)
        service.store.save_facts(facts)


def run_eval_suite(
    suite: dict[str, Any],
    *,
    service: FinancialRAGService | None = None,
) -> dict[str, Any]:
    """Run all cases in a suite against an existing or temporary FinancialRAGService."""
    if service is not None:
        results = [
            evaluate_case(
                service.ask(
                    case["question"],
                    document_id=case.get("document_id"),
                    use_llm=bool(case.get("use_llm", False)),
                ),
                case,
            )
            for case in suite.get("cases", [])
        ]
    else:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_service = FinancialRAGService(Settings(data_dir=Path(tmp) / "data", _env_file=None))
            try:
                _index_suite_documents(tmp_service, suite.get("documents", []))
                results = [
                    evaluate_case(
                        tmp_service.ask(
                            case["question"],
                            document_id=case.get("document_id"),
                            use_llm=bool(case.get("use_llm", False)),
                        ),
                        case,
                    )
                    for case in suite.get("cases", [])
                ]
            finally:
                tmp_service.close()

    summary = summarize_eval_results(results)
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "summary": summary,
        "cases": results,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# Multi-Report QA & Abstention Evaluation Suite",
        "",
        f"Created: `{report['created_at_utc']}`",
        "",
        "## Tổng hợp chỉ số",
        "",
        "| Nhóm chỉ số | Đạt / Tổng | Accuracy |",
        "|---|---:|---:|",
        f"| Valid QA Accuracy | {s['valid_qa']['passed']} / {s['valid_qa']['total']} | {s['valid_qa']['accuracy']:.4f} |",
        f"| Abstention Accuracy | {s['abstention']['passed']} / {s['abstention']['total']} | {s['abstention']['accuracy']:.4f} |",
        f"| Overall | {s['overall']['passed']} / {s['overall']['total']} | {s['overall']['accuracy']:.4f} |",
        "",
        "## Theo kịch bản",
        "",
        "| Nhóm | Đạt / Tổng | Accuracy |",
        "|---|---:|---:|",
    ]
    for grp, stats in s["by_group"].items():
        lines.append(f"| {grp} | {stats['passed']} / {stats['total']} | {stats['accuracy']:.4f} |")

    failed = [c for c in report["cases"] if not c["passed"]]
    if failed:
        lines.extend(["", "## Trường hợp lỗi", ""])
        for c in failed:
            lines.append(f"- `{c['id']}` ({c['group']}): {'; '.join(c['failure_reasons'])}")
    lines.append("")
    return "\n".join(lines)


def _validate_output_dir(output: Path) -> Path:
    resolved = output.resolve()
    if resolved == ROOT or resolved.is_relative_to(ROOT / "data"):
        raise ValueError("Không ghi báo cáo đánh giá vào thư mục gốc hoặc data/.")
    return resolved


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true", help="Chạy kịch bản giả lập offline.")
    group.add_argument("--suite", type=Path, help="File JSON kịch bản kiểm thử đa báo cáo.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "work" / "eval-suite",
        help="Thư mục xuất report.md và report.json.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    out_dir = _validate_output_dir(args.output)
    if args.synthetic:
        suite = build_synthetic_eval_suite()
        report = run_eval_suite(suite)
    else:
        if not args.suite.is_file():
            raise FileNotFoundError(args.suite)
        suite = json.loads(args.suite.read_text(encoding="utf-8"))
        svc = None
        if not suite.get("documents"):
            svc = FinancialRAGService(Settings())
        try:
            report = run_eval_suite(suite, service=svc)
        finally:
            if svc is not None:
                svc.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render_markdown_report(report), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0 if report["summary"]["overall"]["passed"] == report["summary"]["overall"]["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
