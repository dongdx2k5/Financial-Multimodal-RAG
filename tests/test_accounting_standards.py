from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from financial_rag import api
from financial_rag.analytics import summarize
from financial_rag.config import Settings
from financial_rag.extraction import FinancialFactExtractor
from financial_rag.financial_tables import detect_accounting_standard
from financial_rag.ingestion import Chunker
from financial_rag.models import Document, PageContent
from financial_rag.quality import check_facts
from financial_rag.service import FinancialRAGService


def _tt200_document(*, doc_id: str = "tt200-2025", year: int = 2025) -> Document:
    bs_page = PageContent(
        page=1,
        text=(
            "CÔNG TY CỔ PHẦN MẪU\n"
            "BẢNG CÂN ĐỐI KẾ TOÁN RIÊNG\n"
            f"Tại ngày 31/12/{year}\n"
            "Đơn vị tính: VND"
        ),
        width=600.0,
        height=800.0,
        words=[
            [355, 130, 420, 145, f"31/12/{year}", 0, 0, 0],
            [455, 130, 520, 145, f"01/01/{year}", 0, 0, 1],
            [50, 170, 210, 185, "Tài sản ngắn hạn", 0, 1, 0],
            [270, 170, 290, 185, "100", 0, 1, 1],
            [355, 170, 420, 185, "600.000", 0, 1, 2],
            [455, 170, 520, 185, "500.000", 0, 1, 3],
            [50, 195, 210, 210, "Tài sản dài hạn", 0, 2, 0],
            [270, 195, 290, 210, "200", 0, 2, 1],
            [355, 195, 420, 210, "400.000", 0, 2, 2],
            [455, 195, 520, 210, "350.000", 0, 2, 3],
            [50, 220, 210, 235, "Tổng cộng tài sản", 0, 3, 0],
            [270, 220, 290, 235, "270", 0, 3, 1],
            [355, 220, 420, 235, "1.000.000", 0, 3, 2],
            [455, 220, 520, 235, "850.000", 0, 3, 3],
            [50, 245, 210, 260, "Nợ ngắn hạn", 0, 4, 0],
            [270, 245, 290, 260, "310", 0, 4, 1],
            [355, 245, 420, 260, "300.000", 0, 4, 2],
            [455, 245, 520, 260, "250.000", 0, 4, 3],
            [50, 270, 210, 285, "Nợ dài hạn", 0, 5, 0],
            [270, 270, 290, 285, "330", 0, 5, 1],
            [355, 270, 420, 285, "100.000", 0, 5, 2],
            [455, 270, 520, 285, "100.000", 0, 5, 3],
            [50, 295, 210, 310, "Nợ phải trả", 0, 6, 0],
            [270, 295, 290, 310, "300", 0, 6, 1],
            [355, 295, 420, 310, "400.000", 0, 6, 2],
            [455, 295, 520, 310, "350.000", 0, 6, 3],
            [50, 320, 210, 335, "Vốn chủ sở hữu", 0, 7, 0],
            [270, 320, 290, 335, "400", 0, 7, 1],
            [355, 320, 420, 335, "600.000", 0, 7, 2],
            [455, 320, 520, 335, "500.000", 0, 7, 3],
            [50, 345, 210, 360, "Tổng cộng nguồn vốn", 0, 8, 0],
            [270, 345, 290, 360, "440", 0, 8, 1],
            [355, 345, 420, 360, "1.000.000", 0, 8, 2],
            [455, 345, 520, 360, "850.000", 0, 8, 3],
        ],
    )
    inc_page = PageContent(
        page=2,
        text=(
            "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH RIÊNG\n"
            f"Cho năm tài chính kết thúc ngày 31/12/{year}\n"
            "Đơn vị tính: VND"
        ),
        width=600.0,
        height=800.0,
        words=[
            [365, 130, 415, 145, str(year), 0, 0, 0],
            [465, 130, 515, 145, str(year - 1), 0, 0, 1],
            [50, 170, 220, 185, "Doanh thu bán hàng", 0, 1, 0],
            [270, 170, 290, 185, "01", 0, 1, 1],
            [355, 170, 420, 185, "520.000", 0, 1, 2],
            [455, 170, 520, 185, "420.000", 0, 1, 3],
            [50, 195, 220, 210, "Các khoản giảm trừ doanh thu", 0, 2, 0],
            [270, 195, 290, 210, "02", 0, 2, 1],
            [355, 195, 420, 210, "20.000", 0, 2, 2],
            [455, 195, 520, 210, "20.000", 0, 2, 3],
            [50, 220, 220, 235, "Doanh thu thuần", 0, 3, 0],
            [270, 220, 290, 235, "10", 0, 3, 1],
            [355, 220, 420, 235, "500.000", 0, 3, 2],
            [455, 220, 520, 235, "400.000", 0, 3, 3],
            [50, 245, 220, 260, "Giá vốn hàng bán", 0, 4, 0],
            [270, 245, 290, 260, "11", 0, 4, 1],
            [355, 245, 420, 260, "300.000", 0, 4, 2],
            [455, 245, 520, 260, "240.000", 0, 4, 3],
            [50, 270, 220, 285, "Lợi nhuận gộp", 0, 5, 0],
            [270, 270, 290, 285, "20", 0, 5, 1],
            [355, 270, 420, 285, "200.000", 0, 5, 2],
            [455, 270, 520, 285, "160.000", 0, 5, 3],
            [50, 295, 230, 310, "Doanh thu hoạt động tài chính", 0, 6, 0],
            [270, 295, 290, 310, "21", 0, 6, 1],
            [355, 295, 420, 310, "50.000", 0, 6, 2],
            [455, 295, 520, 310, "30.000", 0, 6, 3],
            [50, 320, 220, 335, "Chi phí tài chính", 0, 7, 0],
            [270, 320, 290, 335, "22", 0, 7, 1],
            [355, 320, 420, 335, "20.000", 0, 7, 2],
            [455, 320, 520, 335, "15.000", 0, 7, 3],
            [50, 345, 220, 360, "Trong đó: Chi phí lãi vay", 0, 8, 0],
            [270, 345, 290, 360, "23", 0, 8, 1],
            [355, 345, 420, 360, "12.000", 0, 8, 2],
            [455, 345, 520, 360, "10.000", 0, 8, 3],
            [50, 370, 220, 385, "Chi phí bán hàng", 0, 9, 0],
            [270, 370, 290, 385, "25", 0, 9, 1],
            [355, 370, 420, 385, "30.000", 0, 9, 2],
            [455, 370, 520, 385, "25.000", 0, 9, 3],
            [50, 395, 230, 410, "Chi phí quản lý doanh nghiệp", 0, 10, 0],
            [270, 395, 290, 410, "26", 0, 10, 1],
            [355, 395, 420, 410, "40.000", 0, 10, 2],
            [455, 395, 520, 410, "30.000", 0, 10, 3],
            [50, 420, 235, 435, "Lợi nhuận thuần từ HĐKD", 0, 11, 0],
            [270, 420, 290, 435, "30", 0, 11, 1],
            [355, 420, 420, 435, "160.000", 0, 11, 2],
            [455, 420, 520, 435, "120.000", 0, 11, 3],
            [50, 445, 220, 460, "Thu nhập khác", 0, 12, 0],
            [270, 445, 290, 460, "31", 0, 12, 1],
            [355, 445, 420, 460, "10.000", 0, 12, 2],
            [455, 445, 520, 460, "5.000", 0, 12, 3],
            [50, 470, 220, 485, "Chi phí khác", 0, 13, 0],
            [270, 470, 290, 485, "32", 0, 13, 1],
            [355, 470, 420, 485, "2.000", 0, 13, 2],
            [455, 470, 520, 485, "1.000", 0, 13, 3],
            [50, 495, 220, 510, "Lợi nhuận khác", 0, 14, 0],
            [270, 495, 290, 510, "40", 0, 14, 1],
            [355, 495, 420, 510, "8.000", 0, 14, 2],
            [455, 495, 520, 510, "4.000", 0, 14, 3],
            [50, 520, 220, 535, "Lợi nhuận trước thuế", 0, 15, 0],
            [270, 520, 290, 535, "50", 0, 15, 1],
            [355, 520, 420, 535, "168.000", 0, 15, 2],
            [455, 520, 520, 535, "124.000", 0, 15, 3],
            [50, 545, 220, 560, "Thuế TNDN hiện hành", 0, 16, 0],
            [270, 545, 290, 560, "51", 0, 16, 1],
            [355, 545, 420, 560, "33.600", 0, 16, 2],
            [455, 545, 520, 560, "24.800", 0, 16, 3],
            [50, 570, 220, 585, "Thuế TNDN hoãn lại", 0, 17, 0],
            [270, 570, 290, 585, "52", 0, 17, 1],
            [355, 570, 420, 585, "0", 0, 17, 2],
            [455, 570, 520, 585, "0", 0, 17, 3],
            [50, 595, 220, 610, "Lợi nhuận sau thuế", 0, 18, 0],
            [270, 595, 290, 610, "60", 0, 18, 1],
            [355, 595, 420, 610, "134.400", 0, 18, 2],
            [455, 595, 520, 610, "99.200", 0, 18, 3],
        ],
    )
    return Document(
        id=doc_id,
        source=f"{doc_id}.pdf",
        name=f"{doc_id}.pdf",
        ticker="ABC",
        year=year,
        scope="separate",
        pages=[bs_page, inc_page],
    )


def _tt99_document(*, doc_id: str = "tt99-2026", year: int = 2026, include_code_21: bool = True) -> Document:
    bs_page = PageContent(
        page=1,
        text=(
            "CÔNG TY CỔ PHẦN MẪU\n"
            "BÁO CÁO TÌNH HÌNH TÀI CHÍNH RIÊNG\n"
            f"Tại ngày 31/12/{year}\n"
            "Đơn vị tính: VND"
        ),
        width=600.0,
        height=800.0,
        words=[
            [355, 130, 420, 145, f"31/12/{year}", 0, 0, 0],
            [455, 130, 520, 145, f"01/01/{year}", 0, 0, 1],
            [50, 170, 210, 185, "Tài sản ngắn hạn", 0, 1, 0],
            [270, 170, 290, 185, "100", 0, 1, 1],
            [355, 170, 420, 185, "750.000", 0, 1, 2],
            [455, 170, 520, 185, "600.000", 0, 1, 3],
            [50, 195, 210, 210, "Tài sản dài hạn", 0, 2, 0],
            [270, 195, 290, 210, "200", 0, 2, 1],
            [355, 195, 420, 210, "500.000", 0, 2, 2],
            [455, 195, 520, 210, "400.000", 0, 2, 3],
            [50, 220, 210, 235, "Tài sản dài hạn khác", 0, 3, 0],
            [270, 220, 290, 235, "270", 0, 3, 1],
            [355, 220, 420, 235, "50.000", 0, 3, 2],
            [455, 220, 520, 235, "40.000", 0, 3, 3],
            [50, 245, 210, 260, "Tổng cộng tài sản", 0, 4, 0],
            [270, 245, 290, 260, "280", 0, 4, 1],
            [355, 245, 420, 260, "1.250.000", 0, 4, 2],
            [455, 245, 520, 260, "1.000.000", 0, 4, 3],
            [50, 270, 210, 285, "Nợ ngắn hạn", 0, 5, 0],
            [270, 270, 290, 285, "310", 0, 5, 1],
            [355, 270, 420, 285, "350.000", 0, 5, 2],
            [455, 270, 520, 285, "300.000", 0, 5, 3],
            [50, 295, 210, 310, "Nợ dài hạn", 0, 6, 0],
            [270, 295, 290, 310, "330", 0, 6, 1],
            [355, 295, 420, 310, "100.000", 0, 6, 2],
            [455, 295, 520, 310, "100.000", 0, 6, 3],
            [50, 320, 210, 335, "Nợ phải trả", 0, 7, 0],
            [270, 320, 290, 335, "300", 0, 7, 1],
            [355, 320, 420, 335, "450.000", 0, 7, 2],
            [455, 320, 520, 335, "400.000", 0, 7, 3],
            [50, 345, 210, 360, "Vốn chủ sở hữu", 0, 8, 0],
            [270, 345, 290, 360, "400", 0, 8, 1],
            [355, 345, 420, 360, "800.000", 0, 8, 2],
            [455, 345, 520, 360, "600.000", 0, 8, 3],
            [50, 370, 210, 385, "Tổng cộng nguồn vốn", 0, 9, 0],
            [270, 370, 290, 385, "440", 0, 9, 1],
            [355, 370, 420, 385, "1.250.000", 0, 9, 2],
            [455, 370, 520, 385, "1.000.000", 0, 9, 3],
        ],
    )
    inc_words = [
        [365, 130, 415, 145, str(year), 0, 0, 0],
        [465, 130, 515, 145, str(year - 1), 0, 0, 1],
        [50, 170, 220, 185, "Doanh thu bán hàng", 0, 1, 0],
        [270, 170, 290, 185, "01", 0, 1, 1],
        [355, 170, 420, 185, "620.000", 0, 1, 2],
        [455, 170, 520, 185, "520.000", 0, 1, 3],
        [50, 195, 220, 210, "Các khoản giảm trừ doanh thu", 0, 2, 0],
        [270, 195, 290, 210, "02", 0, 2, 1],
        [355, 195, 420, 210, "20.000", 0, 2, 2],
        [455, 195, 520, 210, "20.000", 0, 2, 3],
        [50, 220, 220, 235, "Doanh thu thuần", 0, 3, 0],
        [270, 220, 290, 235, "10", 0, 3, 1],
        [355, 220, 420, 235, "600.000", 0, 3, 2],
        [455, 220, 520, 235, "500.000", 0, 3, 3],
        [50, 245, 220, 260, "Giá vốn hàng bán", 0, 4, 0],
        [270, 245, 290, 260, "11", 0, 4, 1],
        [355, 245, 420, 260, "350.000", 0, 4, 2],
        [455, 245, 520, 260, "300.000", 0, 4, 3],
        [50, 270, 220, 285, "Lợi nhuận gộp", 0, 5, 0],
        [270, 270, 290, 285, "20", 0, 5, 1],
        [355, 270, 420, 285, "250.000", 0, 5, 2],
        [455, 270, 520, 285, "200.000", 0, 5, 3],
    ]
    y_cursor = 295
    if include_code_21:
        inc_words.extend(
            [
                [50, y_cursor, 240, y_cursor + 15, "Lãi/lỗ bán, thanh lý BĐSĐT", 0, 6, 0],
                [270, y_cursor, 290, y_cursor + 15, "21", 0, 6, 1],
                [355, y_cursor, 420, y_cursor + 15, "15.000", 0, 6, 2],
                [455, y_cursor, 520, y_cursor + 15, "5.000", 0, 6, 3],
            ]
        )
        y_cursor += 25
    op_profit_cur = "245.000" if include_code_21 else "230.000"
    op_profit_prev = "165.000" if include_code_21 else "160.000"
    inc_words.extend(
        [
            [50, y_cursor, 230, y_cursor + 15, "Doanh thu hoạt động tài chính", 0, 7, 0],
            [270, y_cursor, 290, y_cursor + 15, "22", 0, 7, 1],
            [355, y_cursor, 420, y_cursor + 15, "80.000", 0, 7, 2],
            [455, y_cursor, 520, y_cursor + 15, "50.000", 0, 7, 3],
            [50, y_cursor + 25, 220, y_cursor + 40, "Chi phí tài chính", 0, 8, 0],
            [270, y_cursor + 25, 290, y_cursor + 40, "23", 0, 8, 1],
            [355, y_cursor + 25, 420, y_cursor + 40, "30.000", 0, 8, 2],
            [455, y_cursor + 25, 520, y_cursor + 40, "20.000", 0, 8, 3],
            [50, y_cursor + 50, 220, y_cursor + 65, "Chi phí lãi vay", 0, 9, 0],
            [270, y_cursor + 50, 290, y_cursor + 65, "24", 0, 9, 1],
            [355, y_cursor + 50, 420, y_cursor + 65, "18.000", 0, 9, 2],
            [455, y_cursor + 50, 520, y_cursor + 65, "12.000", 0, 9, 3],
            [50, y_cursor + 75, 220, y_cursor + 90, "Chi phí bán hàng", 0, 10, 0],
            [270, y_cursor + 75, 290, y_cursor + 90, "25", 0, 10, 1],
            [355, y_cursor + 75, 420, y_cursor + 90, "30.000", 0, 10, 2],
            [455, y_cursor + 75, 520, y_cursor + 90, "30.000", 0, 10, 3],
            [50, y_cursor + 100, 230, y_cursor + 115, "Chi phí quản lý doanh nghiệp", 0, 11, 0],
            [270, y_cursor + 100, 290, y_cursor + 115, "26", 0, 11, 1],
            [355, y_cursor + 100, 420, y_cursor + 115, "40.000", 0, 11, 2],
            [455, y_cursor + 100, 520, y_cursor + 115, "40.000", 0, 11, 3],
            [50, y_cursor + 125, 235, y_cursor + 140, "Lợi nhuận thuần từ HĐKD", 0, 12, 0],
            [270, y_cursor + 125, 290, y_cursor + 140, "30", 0, 12, 1],
            [355, y_cursor + 125, 420, y_cursor + 140, op_profit_cur, 0, 12, 2],
            [455, y_cursor + 125, 520, y_cursor + 140, op_profit_prev, 0, 12, 3],
        ]
    )
    inc_page = PageContent(
        page=2,
        text=(
            "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH RIÊNG\n"
            f"Cho năm tài chính kết thúc ngày 31/12/{year}\n"
            "Đơn vị tính: VND"
        ),
        width=600.0,
        height=800.0,
        words=inc_words,
    )
    return Document(
        id=doc_id,
        source=f"{doc_id}.pdf",
        name=f"{doc_id}.pdf",
        ticker="ABC",
        year=year,
        scope="separate",
        pages=[bs_page, inc_page],
    )


def _index_document(service: FinancialRAGService, doc: Document) -> list:
    doc.accounting_standard = detect_accounting_standard(doc)
    chunks = Chunker(900, 120).split(doc)
    facts = [f for c in chunks for f in FinancialFactExtractor().extract(c)]
    checks = check_facts(facts, accounting_standard=doc.accounting_standard)
    meta = {**doc.model_dump(exclude={"pages"}), "checks": checks}
    service.store.save_document(doc, metadata=meta)
    service.graph.add_document(doc, chunks, facts)
    service.retriever.upsert(chunks)
    service.store.save_facts(facts)
    return checks


def test_detect_accounting_standard_priorities():
    # (a) Code 280 overrides legacy title and <= 2025 year
    p_280 = PageContent(
        page=1,
        text="BẢNG CÂN ĐỐI KẾ TOÁN\nTại ngày 31/12/2024\nVND",
        width=600.0,
        height=800.0,
        words=[
            [50, 200, 200, 215, "Tổng cộng tài sản", 0, 0, 0],
            [270, 200, 290, 215, "280", 0, 0, 1],
        ],
    )
    assert detect_accounting_standard([p_280], year=2024) == "tt99"

    # (a) Code 270 (Tổng cộng tài sản) overrides >= 2026 year
    p_270 = PageContent(
        page=1,
        text="BÁO CÁO TÌNH HÌNH TÀI CHÍNH\nTại ngày 31/12/2026\nVND",
        width=600.0,
        height=800.0,
        words=[
            [50, 200, 200, 215, "Tổng cộng tài sản", 0, 0, 0],
            [270, 200, 290, 215, "270", 0, 0, 1],
        ],
    )
    assert detect_accounting_standard([p_270], year=2026) == "tt200"

    # (a) Income statement 21/22/23 labels distinguish TT200 vs TT99
    p_inc_tt200 = PageContent(
        page=1,
        text="BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH\n2026\nVND",
        width=600.0,
        height=800.0,
        words=[
            [50, 200, 220, 215, "Doanh thu hoạt động tài chính", 0, 0, 0],
            [270, 200, 290, 215, "21", 0, 0, 1],
            [50, 225, 220, 240, "Chi phí tài chính", 0, 1, 0],
            [270, 225, 290, 240, "22", 0, 1, 1],
        ],
    )
    assert detect_accounting_standard([p_inc_tt200], year=2026) == "tt200"

    # (b) Statement title when no marker codes exist
    assert detect_accounting_standard("BÁO CÁO TÌNH HÌNH TÀI CHÍNH\nTài sản ngắn hạn 100") == "tt99"
    assert detect_accounting_standard("BẢNG CÂN ĐỐI KẾ TOÁN\nTài sản ngắn hạn 100") == "tt200"

    # (c) Year fallback
    assert detect_accounting_standard("Báo cáo tài chính", year=2026) == "tt99"
    assert detect_accounting_standard("Báo cáo tài chính", year=2025) == "tt200"
    assert detect_accounting_standard("Tài liệu chưa rõ kỳ", year=None) == "unknown"


def test_tt200_extraction_quality_kpi_and_qa(tmp_path: Path):
    service = FinancialRAGService(Settings(data_dir=tmp_path / "data", _env_file=None))
    doc = _tt200_document()
    checks = _index_document(service, doc)

    assert doc.accounting_standard == "tt200"
    assert all(c["accounting_standard"] == "tt200" for c in checks)
    assert all(c["status"] == "pass" for c in checks if c["statement"] in {"balance", "income"})

    facts = service.store.load_facts(doc.id)
    assert all(f.accounting_standard == "tt200" for f in facts)
    summary = summarize(facts, checks, accounting_standard="tt200")
    card_metrics = {c["metric"]: c["value"] for c in summary["cards"]}
    assert card_metrics["Tổng tài sản"] == 1_000_000.0
    assert card_metrics["Doanh thu hoạt động tài chính"] == 50_000.0
    assert card_metrics["Chi phí tài chính"] == 20_000.0
    assert card_metrics["Chi phí lãi vay"] == 12_000.0

    # Deterministic QA routes accurately to TT200 codes (270, 21, 22, 23)
    ans_assets = service.ask("Tổng tài sản cuối kỳ 2025 là bao nhiêu?", document_id=doc.id)
    assert ans_assets.answer_status == "answered" and "1.000.000 VND" in ans_assets.answer

    ans_fin_rev = service.ask("Doanh thu hoạt động tài chính năm 2025 là bao nhiêu?", document_id=doc.id)
    assert ans_fin_rev.answer_status == "answered" and "50.000 VND" in ans_fin_rev.answer

    ans_fin_exp = service.ask("Chi phí tài chính năm 2025 là bao nhiêu?", document_id=doc.id)
    assert ans_fin_exp.answer_status == "answered" and "20.000 VND" in ans_fin_exp.answer

    ans_int_exp = service.ask("Chi phí lãi vay năm 2025 là bao nhiêu?", document_id=doc.id)
    assert ans_int_exp.answer_status == "answered" and "12.000 VND" in ans_int_exp.answer


@pytest.mark.parametrize("include_code_21", [True, False], ids=["with_code_21", "without_code_21"])
def test_tt99_income_rule_with_and_without_code_21(tmp_path: Path, include_code_21: bool):
    service = FinancialRAGService(Settings(data_dir=tmp_path / "data", _env_file=None))
    doc = _tt99_document(include_code_21=include_code_21)
    checks = _index_document(service, doc)

    assert doc.accounting_standard == "tt99"
    income_30 = [c for c in checks if c["statement"] == "income" and c["target_code"] == "30"]
    assert len(income_30) == 2
    assert all(c["status"] == "pass" for c in income_30)
    if include_code_21:
        assert all("+1*21" in c["formula"] for c in income_30)
        ans_21 = service.ask(
            "Lãi/lỗ của hoạt động bán, thanh lý bất động sản đầu tư năm 2026 là bao nhiêu?",
            document_id=doc.id,
        )
        assert ans_21.answer_status == "answered" and "15.000 VND" in ans_21.answer
    else:
        assert all("21" in (c.get("omitted_optional_codes") or []) for c in income_30)
        assert all("+1*21" not in c["formula"] for c in income_30)

    # Balance code 270 in TT99 is "Tài sản dài hạn khác" (50.000), NOT Total Assets (280 = 1.250.000)
    ans_assets = service.ask("Tổng tài sản cuối kỳ 2026 là bao nhiêu?", document_id=doc.id)
    assert ans_assets.answer_status == "answered" and "1.250.000 VND" in ans_assets.answer

    ans_fin_rev = service.ask("Doanh thu hoạt động tài chính năm 2026 là bao nhiêu?", document_id=doc.id)
    assert ans_fin_rev.answer_status == "answered" and "80.000 VND" in ans_fin_rev.answer

    ans_int_exp = service.ask("Chi phí lãi vay năm 2026 là bao nhiêu?", document_id=doc.id)
    assert ans_int_exp.answer_status == "answered" and "18.000 VND" in ans_int_exp.answer


def test_cross_standard_compare_tt200_2025_and_tt99_2026(tmp_path: Path, monkeypatch):
    service = FinancialRAGService(Settings(data_dir=tmp_path / "data", _env_file=None))
    doc_2025 = _tt200_document(doc_id="tt200-2025", year=2025)
    doc_2026 = _tt99_document(doc_id="tt99-2026", year=2026, include_code_21=True)
    _index_document(service, doc_2025)
    _index_document(service, doc_2026)

    monkeypatch.setattr(api, "service", service)
    with TestClient(api.app) as client:
        # Total assets: TT99 (2026: 280 = 1.250.000) vs TT200 (2025: 270 = 1.000.000)
        res_assets = client.post(
            "/compare",
            json={
                "left_document_id": doc_2026.id,
                "right_document_id": doc_2025.id,
                "statement": "balance",
                "metric_code": "280",
                "operation": "growth",
            },
        )
        assert res_assets.status_code == 200
        assert res_assets.json()["value"] == "25.00"

        # Financial income: TT99 (2026: 22 = 80.000) vs TT200 (2025: 21 = 50.000)
        res_fin_inc = client.post(
            "/compare",
            json={
                "left_document_id": doc_2026.id,
                "right_document_id": doc_2025.id,
                "statement": "income",
                "metric_code": "22",
                "operation": "difference",
            },
        )
        assert res_fin_inc.status_code == 200
        assert res_fin_inc.json()["value"] == "30000.0"

        # Financial expenses: TT99 (2026: 23 = 30.000) vs TT200 (2025: 22 = 20.000)
        res_fin_exp = client.post(
            "/compare",
            json={
                "left_document_id": doc_2026.id,
                "right_document_id": doc_2025.id,
                "statement": "income",
                "metric_code": "23",
                "operation": "growth",
            },
        )
        assert res_fin_exp.status_code == 200
        assert Decimal(res_fin_exp.json()["value"]) == Decimal(50)

        # Interest expenses: TT99 (2026: 24 = 18.000) vs TT200 (2025: 23 = 12.000)
        res_int = client.post(
            "/compare",
            json={
                "left_document_id": doc_2026.id,
                "right_document_id": doc_2025.id,
                "statement": "income",
                "metric_code": "24",
                "operation": "growth",
            },
        )
        assert res_int.status_code == 200
        assert Decimal(res_int.json()["value"]) == Decimal(50)

        # TT99-only code 21 (BĐSĐT) must NEVER silently match TT200 code 21 (Doanh thu tài chính)
        res_bad = client.post(
            "/compare",
            json={
                "left_document_id": doc_2026.id,
                "right_document_id": doc_2025.id,
                "statement": "income",
                "metric_code": "21",
                "operation": "difference",
            },
        )
        assert res_bad.status_code == 422


def _make_fact(
    fid: str,
    stmt: str,
    code: str,
    value: float,
    *,
    std: str = "tt99",
    period_label: str = "2026-H1",
    period_kind: str = "half_year",
    scope: str = "consolidated",
):
    from financial_rag.models import FinancialFact

    return FinancialFact(
        id=fid,
        metric=f"Metric {code}",
        value=value,
        raw_value=str(value),
        unit="VND",
        period=2026,
        period_label=period_label,
        period_kind=period_kind,
        scope=scope,
        metric_code=code,
        statement=stmt,
        chunk_id="c1",
        source="report.pdf",
        page=10,
        confidence=0.9,
        document_id="doc1",
        accounting_standard=std,
    )


def test_jv_associate_code_27_tt99_and_24_tt200_and_optional_empty_codes():
    from financial_rag.financial_tables import (
        _evaluate_code_label_signal,
        resolve_code_for_standard,
    )
    from financial_rag.quality import check_facts

    # Cross-standard mapping 27 (TT99) <-> 24 (TT200)
    assert resolve_code_for_standard("income", "27", "tt200", source_standard="tt99") == ("income", "24")
    assert resolve_code_for_standard("income", "24", "tt99", source_standard="tt200") == ("income", "27")

    # Label signal disambiguation for code 24 and 27
    assert _evaluate_code_label_signal("income", "24", "phan lai lo trong cong ty lien doanh lien ket") == (0, 2)
    assert _evaluate_code_label_signal("income", "24", "chi phi lai vay") == (2, 0)
    assert _evaluate_code_label_signal("income", "27", "phan lai hoac lo trong cong ty lien doanh lien ket") == (2, 0)

    # TT99 consolidated income statement with code 27 (omitting optional code 21) -> PASS & consistent
    tt99_facts = [
        _make_fact("f20", "income", "20", 1000, std="tt99"),
        _make_fact("f22", "income", "22", 200, std="tt99"),
        _make_fact("f23", "income", "23", 150, std="tt99"),
        _make_fact("f25", "income", "25", 300, std="tt99"),
        _make_fact("f26", "income", "26", 250, std="tt99"),
        _make_fact("f27", "income", "27", -50, std="tt99"),
        _make_fact("f30", "income", "30", 450, std="tt99"),  # 1000+200-150-300-250+(-50) = 450
    ]
    checks_99 = check_facts(tt99_facts, accounting_standard="tt99")
    c30 = next(c for c in checks_99 if c["target_code"] == "30")
    assert c30["status"] == "pass"
    assert c30["omitted_optional_codes"] == ["21"]
    assert all(f.quality == "consistent" for f in tt99_facts)

    # TT200 consolidated income statement with code 24 -> PASS & consistent
    tt200_facts = [
        _make_fact("g20", "income", "20", 1000, std="tt200"),
        _make_fact("g21", "income", "21", 200, std="tt200"),
        _make_fact("g22", "income", "22", 150, std="tt200"),
        _make_fact("g24", "income", "24", 80, std="tt200"),
        _make_fact("g25", "income", "25", 300, std="tt200"),
        _make_fact("g26", "income", "26", 250, std="tt200"),
        _make_fact("g30", "income", "30", 580, std="tt200"),  # 1000+200-150+80-300-250 = 580
    ]
    checks_200 = check_facts(tt200_facts, accounting_standard="tt200")
    g30 = next(c for c in checks_200 if c["target_code"] == "30")
    assert g30["status"] == "pass"
    assert all(f.quality == "consistent" for f in tt200_facts)

    # Optional empty codes: 02 (in 10), 31 (in 40), 52 (in 60), 61 (in cashflow 70)
    opt_facts = [
        _make_fact("i01", "income", "01", 500, std="tt99"),
        _make_fact("i10", "income", "10", 500, std="tt99"),
        _make_fact("i32", "income", "32", 40, std="tt99"),
        _make_fact("i40", "income", "40", -40, std="tt99"),
        _make_fact("i50", "income", "50", 200, std="tt99"),
        _make_fact("i51", "income", "51", 40, std="tt99"),
        _make_fact("i60", "income", "60", 160, std="tt99"),
        _make_fact("cf50", "cashflow", "50", 100, std="tt99"),
        _make_fact("cf60", "cashflow", "60", 50, std="tt99"),
        _make_fact("cf70", "cashflow", "70", 150, std="tt99"),
    ]
    opt_checks = {(c["statement"], c["target_code"]): c for c in check_facts(opt_facts, accounting_standard="tt99")}
    assert opt_checks[("income", "10")]["status"] == "pass"
    assert opt_checks[("income", "10")]["omitted_optional_codes"] == ["02"]
    assert opt_checks[("income", "40")]["status"] == "pass"
    assert opt_checks[("income", "40")]["omitted_optional_codes"] == ["31"]
    assert opt_checks[("income", "60")]["status"] == "pass"
    assert opt_checks[("income", "60")]["omitted_optional_codes"] == ["52"]
    assert opt_checks[("cashflow", "70")]["status"] == "pass"
    assert opt_checks[("cashflow", "70")]["omitted_optional_codes"] == ["61"]

    # Missing BOTH 31 and 32 must stay incomplete (do not omit all terms of rule 40)
    incomp_checks = check_facts([_make_fact("only40", "income", "40", 0, std="tt99")], accounting_standard="tt99")
    assert incomp_checks[0]["status"] == "incomplete"
