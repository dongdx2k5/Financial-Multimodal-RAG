"""Regression tests for Batch 1 fixes: CRIT-01, HIGH-02, HIGH-03, HIGH-05, HIGH-09, and MED-03."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from financial_rag import colab_client
from financial_rag.answers import (
    answer_from_intent_payload,
    decimal_vi,
    matches_numeric_source,
    number,
    safe_quantize_str,
)
from financial_rag.calculator import evaluate_formula
from financial_rag.colab_client import validate_output
from financial_rag.config import Settings
from financial_rag.extraction import FinancialFactExtractor, parse_vietnamese_number
from financial_rag.financial_tables import extract_statement, money
from financial_rag.ingestion import DocumentLoader, detect_report_scope
from financial_rag.models import Chunk, Document, Evidence, FinancialFact, PageContent
from financial_rag.quality import check_facts
from financial_rag.service import FinancialRAGService
from financial_rag.table_facts import parse_table_number
from financial_rag.text_utils import fold, parse_localized_number


def _make_fact(
    fid: str,
    *,
    doc_id: str = "doc-1",
    chunk_id: str = "c-1",
    source: str = "report.pdf",
    ticker: str = "VNM",
    page: int = 1,
    metric: str = "Doanh thu thuần",
    metric_code: str | None = "10",
    statement: str = "income",
    value: float = 100.0,
    raw_value: str = "100",
    unit: str | None = "tỷ đồng",
    period: int | None = 2025,
    period_label: str | None = "2025",
    period_kind: str | None = "year",
    scope: str = "consolidated",
    quality: str = "consistent",
    bbox: list[float] | None = None,
    recognition_note: str | None = None,
) -> FinancialFact:
    return FinancialFact(
        id=fid,
        document_id=doc_id,
        chunk_id=chunk_id,
        source=source,
        ticker=ticker,
        page=page,
        metric=metric,
        metric_code=metric_code,
        statement=statement,
        value=value,
        raw_value=raw_value,
        unit=unit,
        period=period,
        period_label=period_label,
        period_kind=period_kind,
        scope=scope,
        quality=quality,
        confidence=0.9,
        bbox=bbox,
        recognition_note=recognition_note,
    )


# ---------------------------------------------------------------------------
# CRIT-01: evaluate_formula dimensions, currency rescaling & period_kind/scope
# ---------------------------------------------------------------------------


def test_crit01_evaluate_formula_currency_rescaling_and_unit_validation():
    ca = _make_fact(
        "f-ca",
        metric="Tài sản ngắn hạn",
        metric_code="100",
        statement="balance",
        value=100.0,
        raw_value="100",
        unit="tỷ đồng",
        period_label="2025-12-31",
        period_kind="instant",
    )
    cl_ty = _make_fact(
        "f-cl-ty",
        metric="Nợ ngắn hạn",
        metric_code="310",
        statement="balance",
        value=40.0,
        raw_value="40",
        unit="tỷ đồng",
        period_label="2025-12-31",
        period_kind="instant",
    )
    cl_trieu = cl_ty.model_copy(
        update={"id": "f-cl-tr", "value": 40_000.0, "raw_value": "40.000", "unit": "triệu đồng"}
    )

    # 1. Explicit currency result_unit rescales back from base VND (no 10^9 inflation).
    res_ty = evaluate_formula("f0 - f1", {"f0": ca, "f1": cl_ty}, result_unit="tỷ đồng")
    assert Decimal(res_ty["value"]) == Decimal(60)
    assert res_ty["unit"] == "tỷ đồng"

    # 2. Cross-unit subtraction rescaled into requested currency unit ('triệu đồng').
    res_tr = evaluate_formula("f0 - f1", {"f0": ca, "f1": cl_trieu}, result_unit="triệu đồng")
    assert Decimal(res_tr["value"]) == Decimal(60_000)
    assert res_tr["unit"] == "triệu đồng"

    # 3. Missing/None result_unit on currency expression infers currency unit, NEVER '%'.
    res_inferred = evaluate_formula("f0 - f1", {"f0": ca, "f1": cl_trieu}, result_unit=None)
    assert Decimal(res_inferred["value"]) == Decimal(60)
    assert res_inferred["unit"] == "tỷ đồng"

    # 4. Non-currency result_unit ('%' or 'lần') on currency dimension is rejected.
    with pytest.raises(ValueError, match="tiền tệ"):
        evaluate_formula("f0 - f1", {"f0": ca, "f1": cl_ty}, result_unit="%")
    with pytest.raises(ValueError, match="tiền tệ"):
        evaluate_formula("f0 - f1", {"f0": ca, "f1": cl_ty}, result_unit="lần")


def test_crit01_evaluate_formula_dimensionless_and_period_scope_guards():
    ca = _make_fact(
        "f-ca",
        metric="Tài sản ngắn hạn",
        metric_code="100",
        statement="balance",
        value=150.0,
        raw_value="150",
        unit="tỷ đồng",
        period_label="2025-12-31",
        period_kind="instant",
    )
    cl = _make_fact(
        "f-cl",
        metric="Nợ ngắn hạn",
        metric_code="310",
        statement="balance",
        value=100.0,
        raw_value="100",
        unit="tỷ đồng",
        period_label="2025-12-31",
        period_kind="instant",
    )

    # Dimensionless ratio rejects currency result_unit and normalizes 'lần' / '%'.
    with pytest.raises(ValueError, match="không thứ nguyên"):
        evaluate_formula("f0 / f1", {"f0": ca, "f1": cl}, result_unit="tỷ đồng")

    ratio_times = evaluate_formula("f0 / f1", {"f0": ca, "f1": cl}, result_unit="lan")
    assert Decimal(ratio_times["value"]) == Decimal("1.5")
    assert ratio_times["unit"] == "lần"

    ratio_pct = evaluate_formula("f0 / f1 * 100", {"f0": ca, "f1": cl}, result_unit="%")
    assert Decimal(ratio_pct["value"]) == Decimal(150)
    assert ratio_pct["unit"] == "%"

    # Unknown scope rejected.
    unk = ca.model_copy(update={"scope": "unknown"})
    with pytest.raises(ValueError, match="phạm vi"):
        evaluate_formula("f0 / f1", {"f0": unk, "f1": cl})

    # Invalid / None period_kind rejected.
    no_pk = ca.model_copy(update={"period_kind": None})
    with pytest.raises(ValueError, match="kỳ kế toán"):
        evaluate_formula("f0 / f1", {"f0": no_pk, "f1": cl})

    # Mixing incompatible flow period_kinds (quarter vs year) rejected.
    rev_q1 = _make_fact("f-q1", period_label="2025-Q1", period_kind="quarter", value=50.0)
    rev_yr = _make_fact("f-yr", period_label="2025", period_kind="year", value=200.0)
    with pytest.raises(ValueError, match="kỳ phát sinh"):
        evaluate_formula("f0 / f1 * 100", {"f0": rev_q1, "f1": rev_yr})

    # Adding instant balance and flow metric rejected.
    with pytest.raises(ValueError, match="instant"):
        evaluate_formula("f0 + f1", {"f0": rev_yr, "f1": ca}, result_unit="tỷ đồng")


def test_crit01_service_ask_planned_currency_formula_rescales_cleanly(tmp_path: Path, monkeypatch):
    svc = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=tmp_path / "data",
            colab_gpu_url="https://demo.trycloudflare.com",
        )
    )
    doc = Document(
        id="doc-wc",
        source="wc.pdf",
        ticker="VNM",
        year=2025,
        scope="consolidated",
        accounting_standard="tt99",
        pages=[],
    )
    c100 = Chunk(
        id="c-100",
        document_id=doc.id,
        source=doc.source,
        page=3,
        text="Tài sản ngắn hạn (mã 100): 2025-12-31: 120 tỷ đồng",
        financial_rows=[{"value": 120}],
        scope="consolidated",
    )
    c310 = Chunk(
        id="c-310",
        document_id=doc.id,
        source=doc.source,
        page=4,
        text="Nợ ngắn hạn (mã 310): 2025-12-31: 45 tỷ đồng",
        financial_rows=[{"value": 45}],
        scope="consolidated",
    )
    f100 = _make_fact(
        "f-100",
        doc_id=doc.id,
        chunk_id="c-100",
        source=doc.source,
        page=3,
        metric="Tài sản ngắn hạn",
        metric_code="100",
        statement="balance",
        value=120.0,
        raw_value="120",
        unit="tỷ đồng",
        period=2025,
        period_label="2025-12-31",
        period_kind="instant",
        quality="verified",
    )
    f310 = _make_fact(
        "f-310",
        doc_id=doc.id,
        chunk_id="c-310",
        source=doc.source,
        page=4,
        metric="Nợ ngắn hạn",
        metric_code="310",
        statement="balance",
        value=45.0,
        raw_value="45",
        unit="tỷ đồng",
        period=2025,
        period_label="2025-12-31",
        period_kind="instant",
        quality="verified",
    )
    svc.store.save_document(doc)
    svc.graph.add_document(doc, [c100, c310], [f100, f310])
    svc.retriever.upsert([c100, c310])
    svc.store.save_facts([f100, f310])

    def _mock_post(_s, path, body):
        if path == "/v1/qa/parse_intent":
            return {"statement": None, "metric_code": None, "periods": [], "operation": "lookup"}
        if path == "/v1/qa/plan_formula":
            by_code = {f["metric_code"]: f["var"] for f in body["facts"]}
            return {
                "supported": True,
                "expression": f"{by_code['100']} - {by_code['310']}",
                "used_vars": [by_code["100"], by_code["310"]],
                "result_unit": None,
                "label": "Vốn lưu động ròng",
                "reason": None,
            }
        raise AssertionError(f"Unexpected endpoint: {path}")

    monkeypatch.setattr(colab_client, "_post_json", _mock_post)
    ans = svc.ask("Tính vốn lưu động năm 2025 là bao nhiêu?", document_id=doc.id, use_llm=True)
    assert ans.mode == "calculation"
    assert ans.answer_status == "answered"
    assert "75,00 tỷ đồng" in ans.answer
    assert "75000000000" not in ans.answer.splitlines()[0]


# ---------------------------------------------------------------------------
# HIGH-03: text_utils shared fold/number parser & decimal money()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1.234.567", 1_234_567.0),
        ("1.234,56", 1234.56),
        ("45,2", 45.2),
        ("(1.234,56)", -1234.56),
        ("0,125", 0.125),
        ("1,234,567", 1_234_567.0),
        ("1,234.56", 1234.56),
        ("1,250", 1250.0),
        ("(1,250)", -1250.0),
        ("0.125", 0.125),
    ],
)
def test_high03_shared_fold_and_localized_number_vi_en(raw: str, expected: float):
    assert fold("Đầu tư Bất động sản") == "dau tu bat dong san"
    assert parse_localized_number(raw) == pytest.approx(expected)
    assert parse_vietnamese_number(raw) == pytest.approx(expected)
    assert parse_table_number(raw) == pytest.approx(expected)


@pytest.mark.parametrize("bad", ["", "1.23.45", "1,23,45", "(-1.234)", "(1.234", "1.234)"])
def test_high03_malformed_numbers_rejected(bad: str):
    with pytest.raises(ValueError):
        parse_localized_number(bad)


def test_high03_money_and_extract_statement_decimal_scaled_units():
    assert money("1.234,5", unit="tỷ đồng") == 1234.5
    assert money("(45,25)", unit="triệu đồng") == -45.25
    assert money("1,234.56", unit="triệu đồng") == 1234.56
    assert money("12.5", unit="tỷ đồng") == 12.5
    # Base VND still rejects sub-dong / truncated 2-digit dot fragments.
    assert money("1.23", unit="VND") is None
    assert money("1.23") is None

    page = PageContent(
        page=1,
        text=(
            "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT\n"
            "Cho năm tài chính kết thúc ngày 31/12/2026 (Cả năm)\n"
            "Đơn vị tính: tỷ đồng"
        ),
        width=600.0,
        height=800.0,
        words=[
            [360, 100, 420, 115, "31/12/2026", 0, 0, 0],
            [460, 100, 520, 115, "31/12/2025", 0, 0, 1],
            [50, 200, 200, 215, "Doanh thu thuần", 0, 1, 0],
            [270, 200, 290, 215, "10", 0, 1, 1],
            [360, 200, 420, 215, "1.234,5", 0, 1, 2],
            [460, 200, 520, 215, "980,25", 0, 1, 3],
        ],
    )
    doc = Document(
        id="doc-ty-dec",
        source="ty.pdf",
        pages=[page],
        scope="consolidated",
        year=2026,
        accounting_standard="tt99",
    )
    chunks, warnings = extract_statement(page, doc)
    assert not warnings
    assert len(chunks) == 1
    facts = FinancialFactExtractor().extract(chunks[0])
    by_period = {f.period_label: f.value for f in facts}
    assert by_period == {"2026": 1234.5, "2025": 980.25}


# ---------------------------------------------------------------------------
# HIGH-02: Report scope classification avoids 'riêng' false positives
# ---------------------------------------------------------------------------


def test_high02_consolidated_report_with_incidental_rieng_phrases_is_not_misclassified(
    tmp_path: Path,
):
    pages = [
        PageContent(
            page=1,
            text=(
                "TẬP ĐOÀN ABC\n"
                "BÁO CÁO TÀI CHÍNH HỢP NHẤT GIỮA NIÊN ĐỘ\n"
                "Quý I năm 2026"
            ),
        ),
        PageContent(
            page=2,
            text=(
                "Báo cáo kiểm toán: Người đọc cần đọc kết hợp với báo cáo tài chính riêng của Công ty mẹ. "
                "Một số khoản mục được tách riêng và theo dõi riêng biệt."
            ),
        ),
        PageContent(
            page=4,
            text="BÁO CÁO TÌNH HÌNH TÀI CHÍNH HỢP NHẤT\nTại ngày 31/03/2026\nĐơn vị: VND",
        ),
    ]
    assert detect_report_scope(pages) == "consolidated"

    sep_pages = [
        PageContent(
            page=1,
            text="CÔNG TY CỔ PHẦN ABC\nBÁO CÁO TÀI CHÍNH RIÊNG QUÝ 1 NĂM 2026",
        ),
        PageContent(
            page=3,
            text="BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH RIÊNG\nQuý 1 năm 2026\nVND",
        ),
    ]
    assert detect_report_scope(sep_pages) == "separate"

    neutral_txt = tmp_path / "neutral.txt"
    neutral_txt.write_text(
        "Các tài sản này được tách riêng và hạch toán riêng biệt tại đơn vị. Doanh thu năm 2025 đạt 100 tỷ.",
        encoding="utf-8",
    )
    loaded = DocumentLoader().load(neutral_txt, ticker="ABC", year=2025)
    assert loaded.scope == "unknown"


# ---------------------------------------------------------------------------
# HIGH-05: compare_documents same-period scope, period_kind & unit scaling
# ---------------------------------------------------------------------------


def test_high05_compare_documents_same_period_scope_period_kind_and_unit_scaling(tmp_path: Path):
    svc = FinancialRAGService(Settings(_env_file=None, data_dir=tmp_path / "cmp"))

    def _add_doc(
        doc_id: str,
        *,
        value: float,
        unit: str,
        scope: str = "consolidated",
        period_kind: str = "year",
    ) -> None:
        doc = Document(
            id=doc_id,
            source=f"{doc_id}.pdf",
            ticker=doc_id.upper(),
            year=2025,
            scope=scope,
            accounting_standard="tt99",
            pages=[],
        )
        chk = Chunk(
            id=f"c-{doc_id}",
            document_id=doc_id,
            source=doc.source,
            page=1,
            text=f"Doanh thu thuần: 2025: {value} {unit}",
            financial_rows=[{"value": value}],
            scope=scope,
        )
        fact = _make_fact(
            f"f-{doc_id}",
            doc_id=doc_id,
            chunk_id=chk.id,
            source=doc.source,
            ticker=doc.ticker,
            value=value,
            raw_value=str(value),
            unit=unit,
            period=2025,
            period_label="2025",
            period_kind=period_kind,
            scope=scope,
        )
        svc.store.save_document(doc)
        svc.graph.add_document(doc, [chk], [fact])
        svc.retriever.upsert([chk])
        svc.store.save_facts([fact])

    _add_doc("d-ty", value=2.0, unit="tỷ đồng", scope="consolidated", period_kind="year")
    _add_doc("d-tr", value=1500.0, unit="triệu đồng", scope="consolidated", period_kind="year")
    _add_doc("d-sep", value=1.5, unit="tỷ đồng", scope="separate", period_kind="year")
    _add_doc("d-inst", value=1.5, unit="tỷ đồng", scope="consolidated", period_kind="instant")

    # Same-period cross-unit difference & growth rescale properly.
    diff = svc.compare_documents("d-ty", "d-tr", "income", "10", "difference")
    assert Decimal(diff["value"]) == Decimal("0.5")
    assert diff["unit"] == "tỷ đồng"

    growth = svc.compare_documents("d-ty", "d-tr", "income", "10", "growth")
    assert Decimal(growth["value"]).quantize(Decimal("0.01")) == Decimal("33.33")
    assert growth["unit"] == "%"

    # Mismatched scope or period_kind at same period_label must raise ValueError.
    with pytest.raises(ValueError, match="phạm vi"):
        svc.compare_documents("d-ty", "d-sep", "income", "10", "difference")
    with pytest.raises(ValueError, match="kỳ kế toán"):
        svc.compare_documents("d-ty", "d-inst", "income", "10", "difference")


# ---------------------------------------------------------------------------
# HIGH-09: quality.check_facts unit consistency, quarter bounds & cross-statement
# ---------------------------------------------------------------------------


def test_high09_check_facts_unit_consistency_and_scaling():
    # 1. Incompatible units (VND vs USD) fail arithmetic check even if raw numbers match.
    f01 = _make_fact("f01", metric_code="01", value=100.0, raw_value="100", unit="VND")
    f02 = _make_fact("f02", metric_code="02", value=20.0, raw_value="20", unit="USD")
    f10 = _make_fact("f10", metric_code="10", value=80.0, raw_value="80", unit="VND")
    checks_bad = check_facts([f01, f02, f10], accounting_standard="tt99")
    c10_bad = next(c for c in checks_bad if c["target_code"] == "10")
    assert c10_bad["status"] == "fail"
    assert f10.quality == "needs_review"

    # 2. Compatible scaled currency units reconcile accurately.
    a100 = _make_fact(
        "a100",
        statement="balance",
        metric_code="100",
        value=100.0,
        raw_value="100",
        unit="triệu đồng",
        period_label="2025-12-31",
        period_kind="instant",
    )
    a200 = _make_fact(
        "a200",
        statement="balance",
        metric_code="200",
        value=200.0,
        raw_value="200",
        unit="triệu đồng",
        period_label="2025-12-31",
        period_kind="instant",
    )
    a280 = _make_fact(
        "a280",
        statement="balance",
        metric_code="280",
        value=300_000_000.0,
        raw_value="300.000.000",
        unit="VND",
        period_label="2025-12-31",
        period_kind="instant",
    )
    checks_ok = check_facts([a100, a200, a280], accounting_standard="tt99")
    c280 = next(c for c in checks_ok if c["target_code"] == "280" and "100" in c["formula"])
    assert c280["status"] == "pass"


def test_high09_quarter_bounds_and_cross_statement_year_half_nine_months():
    # Out-of-range quarter label must not raise IllegalMonthError.
    bad_q = _make_fact(
        "cf-q5",
        statement="cashflow",
        metric_code="60",
        period_label="2026-Q5",
        period_kind="quarter",
        value=100.0,
    )
    assert [c for c in check_facts([bad_q]) if c["statement"] == "cross_statement"] == []

    # Year, Half-Year (H1), and Nine-Months (9M) cross-statement cash reconciliation.
    for p_kind, p_label, open_date, close_date in [
        ("year", "2025", "2024-12-31", "2025-12-31"),
        ("half_year", "2026-H1", "2025-12-31", "2026-06-30"),
        ("nine_months", "2026-9M", "2026-01-01", "2026-09-30"),
    ]:
        cf60 = _make_fact(
            f"cf60-{p_label}",
            statement="cashflow",
            metric_code="60",
            value=50.0,
            raw_value="50",
            unit="tỷ đồng",
            period_label=p_label,
            period_kind=p_kind,
        )
        cf70 = _make_fact(
            f"cf70-{p_label}",
            statement="cashflow",
            metric_code="70",
            value=85.0,
            raw_value="85",
            unit="tỷ đồng",
            period_label=p_label,
            period_kind=p_kind,
        )
        b_open = _make_fact(
            f"b110-open-{p_label}",
            statement="balance",
            metric_code="110",
            value=50.0,
            raw_value="50",
            unit="tỷ VND",
            period_label=open_date,
            period_kind="instant",
        )
        b_close = _make_fact(
            f"b110-close-{p_label}",
            statement="balance",
            metric_code="110",
            value=85.0,
            raw_value="85",
            unit="tỷ đồng",
            period_label=close_date,
            period_kind="instant",
        )
        checks = check_facts([cf60, cf70, b_open, b_close])
        cross = [c for c in checks if c["statement"] == "cross_statement"]
        assert len(cross) == 2
        assert all(c["status"] == "pass" for c in cross)


# ---------------------------------------------------------------------------
# MED-03: validate_output sign/citation guards & answers.py enhancements
# ---------------------------------------------------------------------------


def test_med03_validate_output_blocks_sign_flips_and_uncited_paragraphs():
    pos_ev = [Evidence(chunk_id="c1", source="a.pdf", page=1, text="Lợi nhuận 100 tỷ", score=1.0)]
    neg_ev = [Evidence(chunk_id="c2", source="a.pdf", page=2, text="Dòng tiền (100) tỷ", score=1.0)]

    # Sign flip positive -> negative blocked.
    assert validate_output("Lợi nhuận -100 tỷ [1].", pos_ev) is not None
    assert validate_output("Lợi nhuận (100) tỷ [1].", pos_ev) is not None

    # Sign flip negative -> positive blocked; negative preserved allowed.
    assert validate_output("Dòng tiền 100 tỷ [1].", neg_ev) is not None
    assert validate_output("Dòng tiền -100 tỷ [1].", neg_ev) is None

    # Uncited second paragraph cannot inherit citations from paragraph 1.
    assert validate_output("Lợi nhuận 100 tỷ [1].\nKhoản mục khác 100 tỷ.", pos_ev) is not None
    assert validate_output("Lợi nhuận 100 tỷ [1].\nHoạt động kinh doanh ổn định.", pos_ev) is not None


def test_med03_intent_payload_iso_date_and_ratio_operation(tmp_path: Path):
    svc = FinancialRAGService(Settings(_env_file=None, data_dir=tmp_path / "intent"))
    doc = Document(
        id="doc-intent",
        source="intent.pdf",
        ticker="VNM",
        year=2026,
        scope="consolidated",
        accounting_standard="tt99",
        pages=[],
    )
    rows = [
        ("balance", "100", "Tài sản ngắn hạn", 400, "2026-03-31", "instant"),
        ("balance", "110", "Tiền và các khoản tương đương tiền", 100, "2026-03-31", "instant"),
        ("balance", "280", "Tổng tài sản", 1000, "2026-03-31", "instant"),
        ("balance", "280", "Tổng tài sản", 800, "2025-12-31", "instant"),
        ("balance", "300", "Nợ phải trả", 600, "2026-03-31", "instant"),
        ("balance", "400", "Vốn chủ sở hữu", 400, "2026-03-31", "instant"),
        ("income", "10", "Doanh thu thuần", 500, "2026-Q1", "quarter"),
        ("income", "20", "Lợi nhuận gộp", 125, "2026-Q1", "quarter"),
    ]
    chunks, facts = [], []
    for idx, (stmt, code, metric, val, p_lbl, p_kind) in enumerate(rows):
        cid = f"chk-{idx}"
        chunks.append(
            Chunk(
                id=cid,
                document_id=doc.id,
                source=doc.source,
                page=2,
                text=f"{metric}: {p_lbl}: {val} tỷ đồng",
                financial_rows=[{"value": val}],
                scope="consolidated",
                bbox=[10.0, 20.0, 500.0, 40.0],
            )
        )
        facts.append(
            _make_fact(
                f"f-{idx}",
                doc_id=doc.id,
                chunk_id=cid,
                source=doc.source,
                page=2,
                metric=metric,
                metric_code=code,
                statement=stmt,
                value=float(val),
                raw_value=str(val),
                unit="tỷ đồng",
                period=int(p_lbl[:4]),
                period_label=p_lbl,
                period_kind=p_kind,
                bbox=[300.0, 22.0, 380.0, 38.0],
            )
        )
    svc.store.save_document(doc)
    svc.graph.add_document(doc, chunks, facts)
    svc.retriever.upsert(chunks)
    svc.store.save_facts(facts)

    # 1. ISO date lookup & growth in answer_from_intent_payload (and direct ask).
    iso_lookup = answer_from_intent_payload(
        svc,
        doc.id,
        {
            "statement": "balance",
            "metric_code": "280",
            "periods": ["2026-03-31"],
            "operation": "lookup",
        },
    )
    assert iso_lookup is not None and iso_lookup.mode == "structured"
    assert "1.000 tỷ đồng" in iso_lookup.answer
    # Cell-level fact.bbox preferred over chunk.bbox in _resolve_single_factual:
    assert iso_lookup.evidence[0].bbox == [300.0, 22.0, 380.0, 38.0]

    iso_growth = answer_from_intent_payload(
        svc,
        doc.id,
        {
            "statement": "balance",
            "metric_code": "280",
            "periods": ["2026-03-31", "2025-12-31"],
            "operation": "growth",
        },
    )
    assert iso_growth is not None and iso_growth.mode == "calculation"
    assert "25,00 %" in iso_growth.answer

    # 2. operation="ratio" for built-in ratio (300/400), margin (income.20), and generic pair (110/100).
    de_ratio = answer_from_intent_payload(
        svc,
        doc.id,
        {
            "statement": "balance",
            "metric_code": "300",
            "denominator_metric_code": "400",
            "periods": ["2026-03-31"],
            "operation": "ratio",
        },
    )
    assert de_ratio is not None and de_ratio.mode == "calculation"
    assert "150,00 %" in de_ratio.answer

    gross_margin = answer_from_intent_payload(
        svc,
        doc.id,
        {
            "statement": "income",
            "metric_code": "20",
            "periods": ["2026-Q1"],
            "operation": "ratio",
        },
    )
    assert gross_margin is not None and gross_margin.mode == "calculation"
    assert "25,00 %" in gross_margin.answer

    cash_share = answer_from_intent_payload(
        svc,
        doc.id,
        {
            "statement": "balance",
            "metric_code": "110",
            "denominator_metric_code": "100",
            "periods": ["2026-03-31"],
            "operation": "ratio",
        },
    )
    assert cash_share is not None and cash_share.mode == "calculation"
    assert "25,00 %" in cash_share.answer


def test_med03_manual_edit_provenance_and_huge_decimal_quantize(tmp_path: Path):
    svc = FinancialRAGService(Settings(_env_file=None, data_dir=tmp_path / "edit"))
    doc = Document(
        id="doc-edit",
        source="edit.pdf",
        ticker="VNM",
        year=2026,
        scope="separate",
        accounting_standard="tt99",
        pages=[],
    )
    chunks = [
        Chunk(
            id="c10",
            document_id=doc.id,
            source=doc.source,
            page=5,
            text="Doanh thu thuần: 2026-Q1: 100 VND",
            financial_rows=[{"value": 100}],
            scope="separate",
        ),
        Chunk(
            id="c11",
            document_id=doc.id,
            source=doc.source,
            page=5,
            text="Giá vốn hàng bán: 2026-Q1: 40 VND",
            financial_rows=[{"value": 40}],
            scope="separate",
        ),
        Chunk(
            id="c20",
            document_id=doc.id,
            source=doc.source,
            page=5,
            text="Lợi nhuận gộp: 2026-Q1: 50 VND",  # OCR misread 60 as 50
            financial_rows=[{"value": 50}],
            scope="separate",
        ),
    ]
    facts = [
        _make_fact(
            "f10",
            doc_id=doc.id,
            chunk_id="c10",
            source=doc.source,
            page=5,
            metric="Doanh thu thuần",
            metric_code="10",
            value=100.0,
            raw_value="100",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
        ),
        _make_fact(
            "f11",
            doc_id=doc.id,
            chunk_id="c11",
            source=doc.source,
            page=5,
            metric="Giá vốn hàng bán",
            metric_code="11",
            value=40.0,
            raw_value="40",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
        ),
        _make_fact(
            "f20",
            doc_id=doc.id,
            chunk_id="c20",
            source=doc.source,
            page=5,
            metric="Lợi nhuận gộp",
            metric_code="20",
            value=50.0,
            raw_value="50",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
            quality="needs_review",
        ),
    ]
    svc.store.save_document(doc)
    svc.graph.add_document(doc, chunks, facts)
    svc.retriever.upsert(chunks)
    svc.store.save_facts(facts)

    # Manual edit via verify_fact WITHOUT setting quality='verified' (re-check sets quality='consistent').
    updated = svc.verify_fact("f20", value=60.0, raw_value="60")
    assert updated is not None
    assert updated["fact"]["quality"] == "consistent"
    ans = svc.ask("Lợi nhuận gộp quý 1/2026 là bao nhiêu?", document_id=doc.id)
    assert ans.answer_status == "answered"
    assert "60 VND" in ans.answer

    # Auto-OCR note containing 'chưa xác minh thủ công' must NOT bypass chunk literal matching.
    ocr_auto_fact = facts[2].model_copy(
        update={
            "value": 999.0,
            "raw_value": "999",
            "quality": "consistent",
            "recognition_note": "OCR bổ sung: 50 → 999; chưa xác minh thủ công.",
        }
    )
    assert matches_numeric_source(ocr_auto_fact, chunks[2]) is False

    # Huge >30-digit Decimal quantize & formatting must not raise InvalidOperation, and NaN is rejected.
    huge = Decimal("1234567890123456789012345678901234.567")
    assert safe_quantize_str(huge, 2) == "1234567890123456789012345678901234.57"
    assert decimal_vi(huge, 2).endswith(",57")
    assert number(huge).endswith(",567")
    with pytest.raises(ValueError, match="không hữu hạn"):
        safe_quantize_str(Decimal("NaN"))
    with pytest.raises(ValueError, match="không hữu hạn"):
        number(Decimal("Infinity"))
