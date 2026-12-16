from financial_rag.ingestion import Chunker
from financial_rag.models import Document, PageContent
from financial_rag.quality import check_facts


def create_page_1():
    # Width = 600, Height = 800
    # Date headers at x > 330, y < 240
    words = [
        # Date header 1: 31/12/2024
        [360, 100, 420, 115, "31/12/2024", 0, 0, 0],
        # Date header 2: 01/01/2024
        [460, 100, 520, 115, "01/01/2024", 0, 1, 0],
        # Row 1: Code 100 (Tài sản ngắn hạn)
        [50, 180, 200, 195, "Tài sản ngắn hạn", 0, 2, 0],
        [270, 180, 290, 195, "100", 0, 3, 0],  # x around 280 (between 0.43*600=258 and 0.50*600=300)
        [360, 180, 420, 195, "100.000.000", 0, 4, 0],
        [460, 180, 520, 195, "90.000.000", 0, 5, 0],
        # Row 2: Code 280 (Tổng cộng tài sản)
        [50, 240, 200, 255, "Tổng cộng tài sản", 0, 6, 0],
        [270, 240, 290, 255, "280", 0, 7, 0],
        [360, 240, 420, 255, "200.000.000", 0, 8, 0],
        [460, 240, 520, 255, "180.000.000", 0, 9, 0],
    ]
    text = (
        "BÁO CÁO TÌNH HÌNH TÀI CHÍNH (BẢNG CÂN ĐỐI KẾ TOÁN)\n"
        "Đơn vị tính: VND\n"
        "31/12/2024  01/01/2024\n"
        "Tài sản ngắn hạn 100 100.000.000 90.000.000\n"
        "Tổng cộng tài sản 280 200.000.000 180.000.000\n"
    )
    return PageContent(page=1, text=text, words=words, width=600.0, height=800.0)


def create_page_2():
    # Continuation page (Page 2): NO date headers in header area, only rows
    words = [
        # Row 3: Code 300 (Nợ phải trả)
        [50, 100, 200, 115, "Nợ phải trả", 0, 0, 0],
        [270, 100, 290, 115, "300", 0, 1, 0],
        [360, 100, 420, 115, "50.000.000", 0, 2, 0],
        [460, 100, 520, 115, "40.000.000", 0, 3, 0],
        # Row 4: Code 400 (Vốn chủ sở hữu)
        [50, 160, 200, 175, "Vốn chủ sở hữu", 0, 4, 0],
        [270, 160, 290, 175, "400", 0, 5, 0],
        [360, 160, 420, 175, "150.000.000", 0, 6, 0],
        [460, 160, 520, 175, "140.000.000", 0, 7, 0],
        # Row 5: Code 440 (Tổng cộng nguồn vốn)
        [50, 220, 200, 235, "Tổng cộng nguồn vốn", 0, 8, 0],
        [270, 220, 290, 235, "440", 0, 9, 0],
        [360, 220, 420, 235, "200.000.000", 0, 10, 0],
        [460, 220, 520, 235, "180.000.000", 0, 11, 0],
    ]
    text = (
        "BÁO CÁO TÌNH HÌNH TÀI CHÍNH (TIẾP THEO)\n"
        "Nợ phải trả 300 50.000.000 40.000.000\n"
        "Vốn chủ sở hữu 400 150.000.000 140.000.000\n"
        "Tổng cộng nguồn vốn 440 200.000.000 180.000.000\n"
    )
    return PageContent(page=2, text=text, words=words, width=600.0, height=800.0)


def test_multi_page_table_stitching():
    doc = Document(id="doc_test_split", source="report.pdf", pages=[create_page_1(), create_page_2()], scope="separate")

    chunker = Chunker(size=900, overlap=120)
    chunks = chunker.split(doc)

    statement_chunks = [c for c in chunks if c.financial_rows]
    # Page 1 has 2 rows (100, 280), Page 2 has 3 rows (300, 400, 440) -> Total 5 rows!
    assert len(statement_chunks) == 5

    page1_chunks = [c for c in statement_chunks if c.page == 1]
    page2_chunks = [c for c in statement_chunks if c.page == 2]

    assert len(page1_chunks) == 2
    assert len(page2_chunks) == 3

    # Check metric codes extracted from continuation page
    page2_codes = [c.financial_rows[0]["metric_code"] for c in page2_chunks]
    assert page2_codes == ["300", "400", "440"]

    # Check warning on continuation page
    assert any("nối tiếp bảng" in w for w in doc.pages[1].warnings)

    # Verify accounting balance: 280 (200.000.000) == 440 (200.000.000)
    from financial_rag.extraction import FinancialFactExtractor
    extractor = FinancialFactExtractor()
    facts = [f for c in statement_chunks for f in extractor.extract(c)]
    checks = check_facts(facts)

    balance_checks = [c for c in checks if c["statement"] == "balance" and c.get("target_code") == "280"]
    # Check 280 = 440 should pass
    passed = [c for c in balance_checks if c.get("status") == "pass" and "440" in c.get("formula", "")]
    assert len(passed) >= 1


def test_cashflow_does_not_clear_context_at_code_60():
    p1 = PageContent(
        page=1,
        text="BÁO CÁO LƯU CHUYỂN TIỀN TỆ\nBa tháng\nĐơn vị tính: VND",
        width=600.0,
        height=800.0,
        words=[
            [360, 100, 420, 115, "31/03/2026", 0, 0, 0],
            [460, 100, 520, 115, "31/03/2025", 0, 1, 0],
            [50, 200, 200, 215, "Tiền đầu kỳ", 0, 2, 0],
            [270, 200, 290, 215, "60", 0, 3, 0],
            [360, 200, 420, 215, "100.000", 0, 4, 0],
            [460, 200, 520, 215, "80.000", 0, 5, 0],
        ],
    )
    p2 = PageContent(
        page=2,
        text="Tiền cuối kỳ 70 120.000 90.000",
        width=600.0,
        height=800.0,
        words=[
            [50, 30, 200, 45, "Tiền cuối kỳ", 0, 0, 0],
            [270, 30, 290, 45, "70", 0, 1, 0],
            [360, 30, 420, 45, "120.000", 0, 2, 0],
            [460, 30, 520, 45, "90.000", 0, 3, 0],
        ],
    )
    doc = Document(id="cf-split", source="cf.pdf", pages=[p1, p2], scope="separate")
    chunks = [c for c in Chunker(900, 120).split(doc) if c.financial_rows]
    assert [c.financial_rows[0]["metric_code"] for c in chunks] == ["60", "70"]
    assert chunks[1].page == 2


def test_colab_gpu_relative_headers_extract_circular_200_and_pass_checks():
    from financial_rag.extraction import FinancialFactExtractor

    p_bal = PageContent(
        page=7,
        text=(
            "Công ty Cổ phần Thế Giới Số\n"
            "BÁO CÁO TÌNH HÌNH TÀI CHÍNH HỢP NHẤT GIỮA NIÊN ĐỘ\n"
            "Tại ngày 30 tháng 6 năm 2026\n"
            "VND"
        ),
        width=600.0,
        height=800.0,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        words=[
            [350, 140, 420, 155, "Số cuối kỳ", 0, 0, 0],
            [455, 140, 525, 155, "Số đầu kỳ", 0, 0, 1],
            [60, 200, 210, 215, "A. TÀI SẢN NGẮN HẠN", 0, 1, 0],
            [268, 200, 286, 215, "100", 0, 1, 1],
            [340, 200, 425, 215, "11.975.057.778.415", 0, 1, 2],
            [445, 200, 530, 215, "10.704.379.520.381", 0, 1, 3],
            [60, 230, 210, 245, "B. TÀI SẢN DÀI HẠN", 0, 2, 0],
            [268, 230, 286, 245, "200", 0, 2, 1],
            [340, 230, 425, 245, "562.517.683.657", 0, 2, 2],
            [445, 230, 530, 245, "554.975.366.538", 0, 2, 3],
            [60, 260, 210, 275, "TỔNG CỘNG TÀI SẢN", 0, 3, 0],
            [268, 260, 286, 275, "280", 0, 3, 1],
            [340, 260, 425, 275, "12.537.575.462.072", 0, 3, 2],
            [445, 260, 530, 275, "11.259.354.886.919", 0, 3, 3],
            [60, 290, 210, 305, "C. NỢ PHẢI TRẢ", 0, 4, 0],
            [268, 290, 286, 305, "300", 0, 4, 1],
            [340, 290, 425, 305, "8.778.823.063.632", 0, 4, 2],
            [445, 290, 530, 305, "7.786.988.527.374", 0, 4, 3],
            [60, 320, 210, 335, "D. VỐN CHỦ SỞ HỮU", 0, 5, 0],
            [268, 320, 286, 335, "400", 0, 5, 1],
            [340, 320, 425, 335, "3.758.752.398.440", 0, 5, 2],
            [445, 320, 530, 335, "3.472.366.359.545", 0, 5, 3],
            [60, 350, 210, 365, "TỔNG CỘNG NGUỒN VỐN", 0, 6, 0],
            [268, 350, 286, 365, "440", 0, 6, 1],
            [340, 350, 425, 365, "12.537.575.462.072", 0, 6, 2],
            [445, 350, 530, 365, "11.259.354.886.919", 0, 6, 3],
        ],
    )
    p_inc = PageContent(
        page=10,
        text=(
            "Công ty Cổ phần Thế Giới Số\n"
            "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT GIỮA NIÊN ĐỘ\n"
            "Cho kỳ kế toán sáu tháng kết thúc ngày 30 tháng 6 năm 2026\n"
            "VND"
        ),
        width=600.0,
        height=800.0,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        words=[
            [365, 140, 415, 155, "Kỳ này", 0, 0, 0],
            [465, 140, 520, 155, "Kỳ trước", 0, 0, 1],
            [60, 200, 230, 215, "Doanh thu bán hàng", 0, 1, 0],
            [268, 200, 286, 215, "01", 0, 1, 1],
            [340, 200, 425, 215, "16.174.680.112.511", 0, 1, 2],
            [445, 200, 530, 215, "11.446.811.281.915", 0, 1, 3],
            [60, 230, 230, 245, "Các khoản giảm trừ doanh thu", 0, 2, 0],
            [268, 230, 286, 245, "02", 0, 2, 1],
            [340, 230, 425, 245, "401.168.437.055", 0, 2, 2],
            [445, 230, 530, 245, "196.051.561.494", 0, 2, 3],
            [60, 260, 230, 275, "Doanh thu thuần", 0, 3, 0],
            [268, 260, 286, 275, "10", 0, 3, 1],
            [340, 260, 425, 275, "15.773.511.675.456", 0, 3, 2],
            [445, 260, 530, 275, "11.250.759.720.421", 0, 3, 3],
            [60, 290, 230, 305, "Giá vốn hàng bán", 0, 4, 0],
            [268, 290, 286, 305, "11", 0, 4, 1],
            [340, 290, 425, 305, "14.026.945.357.352", 0, 4, 2],
            [445, 290, 530, 305, "10.282.706.087.491", 0, 4, 3],
            [60, 320, 230, 335, "Lợi nhuận gộp", 0, 5, 0],
            [268, 320, 286, 335, "20", 0, 5, 1],
            [340, 320, 425, 335, "1.746.566.318.104", 0, 5, 2],
            [445, 320, 530, 335, "968.053.632.930", 0, 5, 3],
        ],
    )
    doc = Document(
        id="dgw-h1",
        source="dgw.pdf",
        pages=[p_bal, p_inc],
        scope="consolidated",
        ticker="DGW",
        year=2026,
    )
    chunks = Chunker(900, 120).split(doc)
    stmt_chunks = [c for c in chunks if c.financial_rows]
    assert len(stmt_chunks) == 11

    extractor = FinancialFactExtractor(allow_structured_table_facts=False)
    facts = [f for c in chunks for f in extractor.extract(c)]
    assert len(facts) == 22
    assert any(f.statement == "income" and f.metric_code == "10" and f.period_label == "2026-H1" for f in facts)
    assert any(f.statement == "balance" and f.metric_code == "280" and f.period_label == "2026-06-30" for f in facts)

    checks = check_facts(facts)
    passed = [c for c in checks if c.get("status") == "pass"]
    assert len(passed) >= 8


def test_colab_gpu_rejects_multi_column_spanning_numeric_box():
    from financial_rag.financial_tables import extract_statement

    page = PageContent(
        page=1,
        text="BÁO CÁO TÌNH HÌNH TÀI CHÍNH\nTại ngày 30 tháng 6 năm 2026\nVND",
        width=600.0,
        height=800.0,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        words=[
            [350, 140, 420, 155, "Số cuối kỳ", 0, 0, 0],
            [455, 140, 525, 155, "Số đầu kỳ", 0, 0, 1],
            [60, 200, 150, 215, "Tiền", 0, 1, 0],
            [268, 200, 286, 215, "110", 0, 1, 1],
            [350, 200, 510, 215, "1000 2000", 0, 1, 2],
        ],
    )
    doc = Document(id="span-guard", source="x.pdf", pages=[page], scope="consolidated")
    chunks, _ = extract_statement(page, doc)
    assert chunks == []


def test_circular_43_2026_long_header_shifted_code_and_half_year():
    from financial_rag.extraction import FinancialFactExtractor
    from financial_rag.financial_tables import statement_kind

    notes_text = (
        "CÔNG TY CỔ PHẦN TẬP ĐOÀN XYZ\n"
        "Tầng 1A, Tòa nhà Star City, Số 23 Lê Văn Lương, Hà Nội\n"
        "BẢN THUYẾT MINH BÁO CÁO TÀI CHÍNH HỢP NHẤT GIỮA NIÊN ĐỘ\n"
        "BÁO CÁO TÌNH HÌNH TÀI CHÍNH"
    )
    assert statement_kind(notes_text) is None

    bal_page = PageContent(
        page=7,
        text=(
            "CÔNG TY CỔ PHẦN TẬP ĐOÀN XYZ\n"
            "MẪU SỐ B 01a - DN/HN\n"
            "Tầng 1A, Tòa nhà Star City, Số 23 Lê Văn Lương\n"
            "Ban hành kèm theo Thông tư số 43/2026/TT-BTC\n"
            "Phường Thanh Xuân, Thành phố Hà Nội\n"
            "Ngày 20 tháng 04 năm 2026 của Bộ trưởng Bộ Tài Chính\n"
            "BÁO CÁO TÌNH HÌNH TÀI CHÍNH HỢP NHẤT GIỮA NIÊN ĐỘ\n"
            "Tại ngày 30 tháng 06 năm 2026\n"
            "Đơn vị: VND"
        ),
        width=595.0,
        height=841.0,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        words=[
            [305, 145, 323, 160, "Mã", 0, 0, 0],
            [338, 145, 362, 160, "Thuyết", 0, 0, 1],
            [402, 148, 453, 165, "Số cuối kỳ", 0, 0, 2],
            [490, 148, 539, 165, "Số đầu kỳ", 0, 0, 3],
            [75, 172, 220, 186, "A. TÀI SẢN NGẮN HẠN", 0, 1, 0],
            [304, 172, 323, 185, "100", 0, 1, 1],
            [340, 172, 358, 185, "V.1", 0, 1, 2],
            [390, 172, 460, 185, "360.335.573.840", 0, 1, 3],
            [480, 172, 550, 185, "460.422.898.658", 0, 1, 4],
            [75, 220, 220, 234, "TỔNG CỘNG TÀI SẢN", 0, 2, 0],
            [304, 220, 323, 233, "280", 0, 2, 1],
            [390, 220, 460, 233, "753.091.164.743", 0, 2, 2],
            [480, 220, 550, 233, "832.849.836.596", 0, 2, 3],
        ],
    )
    inc_page = PageContent(
        page=9,
        text=(
            "CÔNG TY CỔ PHẦN TẬP ĐOÀN XYZ\n"
            "MẪU SỐ B 02a - DN/HN\n"
            "Tầng 1A, Tòa nhà Star City, Số 23 Lê Văn Lương\n"
            "Ban hành kèm theo Thông tư số 43/2026/TT-BTC\n"
            "Phường Thanh Xuân, Thành phố Hà Nội\n"
            "Ngày 20 tháng 04 năm 2026 của Bộ trưởng Bộ Tài Chính\n"
            "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT GIỮA NIÊN ĐỘ\n"
            "Cho kỳ kế toán 06 tháng kết thúc ngày 30 tháng 06 năm 2026\n"
            "Đơn vị: VND"
        ),
        width=595.0,
        height=841.0,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        words=[
            [324, 145, 340, 160, "Mã", 0, 0, 0],
            [425, 149, 459, 165, "Kỳ này", 0, 0, 1],
            [497, 150, 539, 165, "Kỳ trước", 0, 0, 2],
            [75, 175, 220, 189, "Doanh thu thuần", 0, 1, 0],
            [324, 175, 339, 188, "10", 0, 1, 1],
            [405, 175, 470, 188, "281.701.115.874", 0, 1, 2],
            [485, 175, 550, 188, "234.008.369.766", 0, 1, 3],
        ],
    )
    doc = Document(
        id="tt43-doc",
        source="tt43.pdf",
        pages=[bal_page, inc_page],
        scope="consolidated",
        ticker="TNT",
        year=2026,
    )
    chunks = Chunker(900, 120).split(doc)
    stmt_chunks = [c for c in chunks if c.financial_rows]
    assert len(stmt_chunks) == 3

    facts = [f for c in stmt_chunks for f in FinancialFactExtractor().extract(c)]
    assert any(
        f.statement == "balance"
        and f.metric_code == "280"
        and f.period_label == "2026-06-30"
        and f.value == 753091164743.0
        for f in facts
    )
    assert any(
        f.statement == "income"
        and f.metric_code == "10"
        and f.period_label == "2026-H1"
        and f.period_kind == "half_year"
        for f in facts
    )


def test_english_circular_99_2025_balance_cashflow_and_total_resources_qa(tmp_path):
    from financial_rag.answers import factual_answer
    from financial_rag.config import Settings
    from financial_rag.extraction import FinancialFactExtractor
    from financial_rag.financial_tables import statement_kind
    from financial_rag.service import FinancialRAGService

    assert statement_kind("NOTES TO THE FINANCIAL STATEMENTS\nBALANCE SHEET") is None

    bs_page = PageContent(
        page=3,
        text=(
            "FPT ONLINE SERVICE JOINT STOCK COMPANY\n"
            "Form No. B 01a - DN\n"
            "(Issued with Circular No. 99/2025/TT-BTC dated October 23, 2025 of the Minister of Finance)\n"
            "STATEMENT OF FINANCIAL POSITION\n"
            "At 30th September 2026\n"
            "Unit: VND"
        ),
        width=595.0,
        height=841.0,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        words=[
            [305, 145, 323, 160, "Code", 0, 0, 0],
            [338, 145, 362, 160, "Note", 0, 0, 1],
            [402, 148, 453, 165, "Closing balance", 0, 0, 2],
            [490, 148, 539, 165, "Opening balance", 0, 0, 3],
            [75, 220, 220, 234, "TOTAL RESOURCES", 0, 1, 0],
            [304, 220, 323, 233, "440", 0, 1, 1],
            [390, 220, 460, 233, "522,213,704,761", 0, 1, 2],
            [480, 220, 550, 233, "570,065,623,278", 0, 1, 3],
        ],
    )
    cf_page = PageContent(
        page=5,
        text=(
            "FPT ONLINE SERVICE JOINT STOCK COMPANY\n"
            "Form No. B 03a - DN\n"
            "(Issued with Circular No. 99/2025/TT-BTC dated October 23, 2025 of the Minister of Finance)\n"
            "CASH FLOW STATEMENT\n"
            "At 30th September 2026\n"
            "Accumulated to the end of Q3\n"
            "Unit: VND"
        ),
        width=595.0,
        height=841.0,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        words=[
            [324, 145, 340, 160, "Code", 0, 0, 0],
            [425, 149, 459, 165, "2026", 0, 0, 1],
            [497, 150, 539, 165, "2025", 0, 0, 2],
            [75, 175, 250, 189, "Net cash generated by operating activities", 0, 1, 0],
            [324, 175, 339, 188, "20", 0, 1, 1],
            [405, 175, 470, 188, "35,386,459,069", 0, 1, 2],
            [485, 175, 550, 188, "51,899,848,435", 0, 1, 3],
        ],
    )
    doc = Document(
        id="tt99-en",
        source="tt99_en.pdf",
        pages=[bs_page, cf_page],
        scope="separate",
        ticker="FOC",
        year=2026,
    )
    chunks = Chunker(900, 120).split(doc)
    facts = [f for c in chunks for f in FinancialFactExtractor().extract(c)]
    assert any(
        f.statement == "balance"
        and f.metric_code == "440"
        and f.period_label == "2026-09-30"
        and f.value == 522213704761.0
        for f in facts
    )
    assert any(
        f.statement == "cashflow"
        and f.metric_code == "20"
        and f.period_label == "2026-Q3"
        and f.value == 35386459069.0
        for f in facts
    )

    svc = FinancialRAGService(Settings(data_dir=tmp_path / "data", ocr_enabled=False))
    svc.graph.add_document(doc, chunks, facts)
    svc.retriever.upsert(chunks)
    res = factual_answer(svc, "Tổng tài sản là bao nhiêu?", "tt99-en")
    assert res is not None and res.mode == "structured"
    assert "522.213.704.761 VND" in res.answer


def test_million_vnd_unit_near_bottom_row_and_footer_guard():
    from financial_rag.extraction import FinancialFactExtractor

    # Page height = 800; bottom row at y = 720..735 (~0.91 * height) MUST be extracted,
    # while standalone footer line "20" (page 20) at y = 738 (~0.92 * height) MUST be ignored!
    p1 = PageContent(
        page=1,
        text=(
            "CÔNG TY CỔ PHẦN HỘI ĐỒNG QUẢN TRỊ ABC\n"
            "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH\n"
            "Cho năm tài chính kết thúc ngày 31/12/2025 (Cả năm)\n"
            "Đơn vị tính: triệu đồng"
        ),
        width=600.0,
        height=800.0,
        words=[
            [360, 100, 420, 115, "31/12/2025", 0, 0, 0],
            [460, 100, 520, 115, "31/12/2024", 0, 0, 1],
            [50, 200, 200, 215, "Doanh thu thuần", 0, 1, 0],
            [270, 200, 290, 215, "10", 0, 1, 1],
            [360, 200, 420, 215, "1.500", 0, 1, 2],
            [460, 200, 520, 215, "1.200", 0, 1, 3],
            # Bottom statement row at 0.91 * 800 = 728
            [50, 720, 200, 735, "Lợi nhuận sau thuế", 0, 2, 0],
            [270, 720, 290, 735, "60", 0, 2, 1],
            [360, 720, 420, 735, "320", 0, 2, 2],
            [460, 720, 520, 735, "250", 0, 2, 3],
            # Page footer standalone number at 0.93 * 800 = 744 (must not parse as code row)
            [270, 740, 290, 752, "20", 0, 3, 0],
        ],
    )
    doc = Document(id="doc-million", source="million.pdf", pages=[p1], scope="consolidated", year=2025)
    chunks = [c for c in Chunker(900, 120).split(doc) if c.financial_rows]
    assert len(chunks) == 2
    facts = [f for c in chunks for f in FinancialFactExtractor().extract(c)]
    codes_units = {(f.metric_code, f.unit) for f in facts}
    assert codes_units == {("10", "triệu đồng"), ("60", "triệu đồng")}
    assert all(f.metric_code != "20" for f in facts)

