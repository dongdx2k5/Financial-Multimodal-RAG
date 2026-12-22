"""Unit and end-to-end tests for Structured Retrieval & Metric Linking (DGW / TT99 / TT200)."""

from __future__ import annotations

import pytest

from financial_rag.config import Settings
from financial_rag.metric_linking import (
    build_metric_catalog,
    link_metric,
    normalize_metric_phrase,
    parse_structured_query,
    resolve_target_document,
)
from financial_rag.models import Chunk, Document, FinancialFact, PageContent
from financial_rag.service import FinancialRAGService


def _seed_multi_company_service(tmp_path) -> FinancialRAGService:
    """Seed a multi-company DB (DGW consolidated + DGW separate + TNT consolidated)."""
    svc = FinancialRAGService(Settings(_env_file=None, data_dir=tmp_path / "data"))

    # 1. DGW Consolidated Semi-Annual 6T2026 (TT99: code 260 = Đầu tư tài chính dài hạn, 280 = Tổng tài sản)
    dgw_doc = Document(
        id="dgw-cons-6t2026",
        source="BCTC_HopNhat_DGW_6T2026.pdf",
        name="BCTC Hợp nhất Bán niên 6T2026 - CTCP Thế Giới Số (DGW)",
        ticker="DGW",
        year=2026,
        scope="consolidated",
        reporting_period="2026-H1",
        accounting_standard="tt99",
        pages=[
            PageContent(page=1, text="CÔNG TY CỔ PHẦN THẾ GIỚI SỐ - BÁO CÁO TÀI CHÍNH HỢP NHẤT"),
            PageContent(page=8, text="Bảng cân đối kế toán hợp nhất giữa niên độ"),
            PageContent(page=10, text="Báo cáo kết quả hoạt động kinh doanh hợp nhất"),
        ],
    )
    c_dgw_bs = Chunk(
        id="dgw-c-bs",
        document_id=dgw_doc.id,
        source=dgw_doc.source,
        page=8,
        ticker="DGW",
        year=2026,
        scope="consolidated",
        accounting_standard="tt99",
        bbox=[35.0, 110.0, 560.0, 720.0],
        text=(
            "Đầu tư tài chính dài hạn | 260 | 36.259.250.864 | 18.839.037.340\n"
            "Tổng cộng tài sản | 280 | 7.850.000.000.000 | 7.100.000.000.000\n"
            "Nợ phải trả | 300 | 4.850.000.000.000 | 4.400.000.000.000\n"
            "Vốn chủ sở hữu | 400 | 3.000.000.000.000 | 2.700.000.000.000"
        ),
        financial_rows=[
            {"metric": "Đầu tư tài chính dài hạn", "metric_code": "260", "value": 36_259_250_864.0},
            {"metric": "Tổng cộng tài sản", "metric_code": "280", "value": 7_850_000_000_000.0},
        ],
    )
    c_dgw_inc = Chunk(
        id="dgw-c-inc",
        document_id=dgw_doc.id,
        source=dgw_doc.source,
        page=10,
        ticker="DGW",
        year=2026,
        scope="consolidated",
        accounting_standard="tt99",
        bbox=[35.0, 120.0, 560.0, 620.0],
        text=(
            "Doanh thu thuần về bán hàng và cung cấp dịch vụ | 10 | 11.250.000.000.000 | 9.800.000.000.000\n"
            "Lợi nhuận sau thuế thu nhập doanh nghiệp | 60 | 185.400.000.000 | 162.000.000.000"
        ),
        financial_rows=[
            {"metric": "Doanh thu thuần", "metric_code": "10", "value": 11_250_000_000_000.0},
            {"metric": "Lợi nhuận sau thuế", "metric_code": "60", "value": 185_400_000_000.0},
        ],
    )
    dgw_facts = [
        FinancialFact(
            id="dgw-260-end",
            document_id=dgw_doc.id,
            chunk_id=c_dgw_bs.id,
            source=dgw_doc.source,
            page=8,
            ticker="DGW",
            metric="Đầu tư tài chính dài hạn",
            metric_code="260",
            statement="balance",
            value=36_259_250_864.0,
            raw_value="36.259.250.864",
            unit="VND",
            period=2026,
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
            bbox=[310.0, 412.0, 430.0, 428.0],
            accounting_standard="tt99",
        ),
        FinancialFact(
            id="dgw-260-start",
            document_id=dgw_doc.id,
            chunk_id=c_dgw_bs.id,
            source=dgw_doc.source,
            page=8,
            ticker="DGW",
            metric="Đầu tư tài chính dài hạn",
            metric_code="260",
            statement="balance",
            value=18_839_037_340.0,
            raw_value="18.839.037.340",
            unit="VND",
            period=2025,
            period_label="2025-12-31",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
            bbox=[440.0, 412.0, 555.0, 428.0],
            accounting_standard="tt99",
        ),
        FinancialFact(
            id="dgw-280-end",
            document_id=dgw_doc.id,
            chunk_id=c_dgw_bs.id,
            source=dgw_doc.source,
            page=8,
            ticker="DGW",
            metric="Tổng cộng tài sản",
            metric_code="280",
            statement="balance",
            value=7_850_000_000_000.0,
            raw_value="7.850.000.000.000",
            unit="VND",
            period=2026,
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.99,
            bbox=[310.0, 520.0, 430.0, 536.0],
            accounting_standard="tt99",
        ),
        FinancialFact(
            id="dgw-280-start",
            document_id=dgw_doc.id,
            chunk_id=c_dgw_bs.id,
            source=dgw_doc.source,
            page=8,
            ticker="DGW",
            metric="Tổng cộng tài sản",
            metric_code="280",
            statement="balance",
            value=7_100_000_000_000.0,
            raw_value="7.100.000.000.000",
            unit="VND",
            period=2025,
            period_label="2025-12-31",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.99,
            bbox=[440.0, 520.0, 555.0, 536.0],
            accounting_standard="tt99",
        ),
        FinancialFact(
            id="dgw-400-end",
            document_id=dgw_doc.id,
            chunk_id=c_dgw_bs.id,
            source=dgw_doc.source,
            page=8,
            ticker="DGW",
            metric="Vốn chủ sở hữu",
            metric_code="400",
            statement="balance",
            value=3_000_000_000_000.0,
            raw_value="3.000.000.000.000",
            unit="VND",
            period=2026,
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.99,
            bbox=[310.0, 610.0, 430.0, 626.0],
            accounting_standard="tt99",
        ),
        FinancialFact(
            id="dgw-10-h1",
            document_id=dgw_doc.id,
            chunk_id=c_dgw_inc.id,
            source=dgw_doc.source,
            page=10,
            ticker="DGW",
            metric="Doanh thu thuần về bán hàng và cung cấp dịch vụ",
            metric_code="10",
            statement="income",
            value=11_250_000_000_000.0,
            raw_value="11.250.000.000.000",
            unit="VND",
            period=2026,
            period_label="2026-H1",
            period_kind="half_year",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
            bbox=[310.0, 180.0, 430.0, 196.0],
            accounting_standard="tt99",
        ),
        FinancialFact(
            id="dgw-60-h1-2026",
            document_id=dgw_doc.id,
            chunk_id=c_dgw_inc.id,
            source=dgw_doc.source,
            page=10,
            ticker="DGW",
            metric="Lợi nhuận sau thuế thu nhập doanh nghiệp",
            metric_code="60",
            statement="income",
            value=185_400_000_000.0,
            raw_value="185.400.000.000",
            unit="VND",
            period=2026,
            period_label="2026-H1",
            period_kind="half_year",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
            bbox=[310.0, 460.0, 430.0, 476.0],
            accounting_standard="tt99",
        ),
        FinancialFact(
            id="dgw-60-h1-2025",
            document_id=dgw_doc.id,
            chunk_id=c_dgw_inc.id,
            source=dgw_doc.source,
            page=10,
            ticker="DGW",
            metric="Lợi nhuận sau thuế thu nhập doanh nghiệp",
            metric_code="60",
            statement="income",
            value=162_000_000_000.0,
            raw_value="162.000.000.000",
            unit="VND",
            period=2025,
            period_label="2025-H1",
            period_kind="half_year",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
            bbox=[440.0, 460.0, 555.0, 476.0],
            accounting_standard="tt99",
        ),
    ]

    # 2. DGW Separate Report (to verify default scope picks consolidated unless "riêng" is requested)
    dgw_sep_doc = Document(
        id="dgw-sep-6t2026",
        source="BCTC_Rieng_DGW_6T2026.pdf",
        name="BCTC Riêng Bán niên 6T2026 - DGW",
        ticker="DGW",
        year=2026,
        scope="separate",
        reporting_period="2026-H1",
        accounting_standard="tt99",
        pages=[PageContent(page=7, text="Bảng cân đối kế toán riêng")],
    )
    c_dgw_sep = Chunk(
        id="dgw-sep-c-bs",
        document_id=dgw_sep_doc.id,
        source=dgw_sep_doc.source,
        page=7,
        ticker="DGW",
        year=2026,
        scope="separate",
        accounting_standard="tt99",
        text="Đầu tư tài chính dài hạn | 260 | 512.000.000.000",
        financial_rows=[{"metric": "Đầu tư tài chính dài hạn", "metric_code": "260", "value": 512_000_000_000.0}],
    )
    dgw_sep_facts = [
        FinancialFact(
            id="dgw-sep-260",
            document_id=dgw_sep_doc.id,
            chunk_id=c_dgw_sep.id,
            source=dgw_sep_doc.source,
            page=7,
            ticker="DGW",
            metric="Đầu tư tài chính dài hạn",
            metric_code="260",
            statement="balance",
            value=512_000_000_000.0,
            raw_value="512.000.000.000",
            unit="VND",
            period=2026,
            period_label="2026-06-30",
            period_kind="instant",
            scope="separate",
            quality="verified",
            confidence=0.97,
            bbox=[300.0, 390.0, 420.0, 408.0],
            accounting_standard="tt99",
        )
    ]

    # 3. TNT Consolidated Report (to verify multi-company disambiguation never mixes companies)
    tnt_doc = Document(
        id="tnt-cons-2025",
        source="BCTC_TNT_2025.pdf",
        name="BCTC Hợp nhất 2025 - TNT",
        ticker="TNT",
        year=2025,
        scope="consolidated",
        reporting_period="2025",
        accounting_standard="tt200",
        pages=[PageContent(page=5, text="Bảng cân đối kế toán TNT")],
    )
    c_tnt = Chunk(
        id="tnt-c-bs",
        document_id=tnt_doc.id,
        source=tnt_doc.source,
        page=5,
        ticker="TNT",
        year=2025,
        scope="consolidated",
        accounting_standard="tt200",
        text="Đầu tư tài chính dài hạn | 250 | 95.000.000.000",
        financial_rows=[{"metric": "Đầu tư tài chính dài hạn", "metric_code": "250", "value": 95_000_000_000.0}],
    )
    tnt_facts = [
        FinancialFact(
            id="tnt-250",
            document_id=tnt_doc.id,
            chunk_id=c_tnt.id,
            source=tnt_doc.source,
            page=5,
            ticker="TNT",
            metric="Đầu tư tài chính dài hạn",
            metric_code="250",
            statement="balance",
            value=95_000_000_000.0,
            raw_value="95.000.000.000",
            unit="VND",
            period=2025,
            period_label="2025-12-31",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.96,
            bbox=[290.0, 350.0, 410.0, 368.0],
            accounting_standard="tt200",
        )
    ]

    for doc, chs, fcts in [
        (dgw_doc, [c_dgw_bs, c_dgw_inc], dgw_facts),
        (dgw_sep_doc, [c_dgw_sep], dgw_sep_facts),
        (tnt_doc, [c_tnt], tnt_facts),
    ]:
        svc.store.save_document(doc)
        svc.retriever.upsert(chs)
        svc.store.save_facts(fcts)
        svc.graph.add_document(doc, chs, fcts)

    return svc


def test_query_parser_extracts_ticker_company_period_scope_and_metric(tmp_path):
    svc = _seed_multi_company_service(tmp_path)

    q1 = parse_structured_query("đầu tư tài chính dài hạn của DGW là bao nhiêu", svc)
    assert q1.ticker == "DGW"
    assert q1.period is None  # default to latest available period
    assert q1.scope == "consolidated" and not q1.explicit_scope
    assert q1.normalized_metric_query == "dau tu tai chinh dai han"

    q2 = parse_structured_query("tong tai san The Gioi So 6T2026", svc)
    assert q2.ticker == "DGW"
    assert q2.period is not None and q2.period.kind == "half_year" and q2.period.year == 2026
    assert "2026-06-30" in q2.period.instant_end_labels
    assert q2.normalized_metric_query == "tong tai san"

    q3 = parse_structured_query("VCSH báo cáo riêng của DGW Q2/2026", svc)
    assert q3.ticker == "DGW"
    assert q3.scope == "separate" and q3.explicit_scope
    assert q3.period is not None and q3.period.kind == "quarter" and q3.period.quarter == 2
    assert q3.normalized_metric_query == "von chu so huu"

    # Multi-company resolution selects DGW consolidated report automatically without document_id
    doc_id, _, err = resolve_target_document(svc, "đầu tư tài chính dài hạn của DGW là bao nhiêu")
    assert err is None
    assert doc_id == "dgw-cons-6t2026"

    # Asking explicitly for separate scope selects DGW separate report
    sep_id, _, err_sep = resolve_target_document(svc, "đầu tư tài chính dài hạn riêng của DGW")
    assert err_sep is None
    assert sep_id == "dgw-sep-6t2026"


def test_metric_linker_abbreviations_fuzzy_and_semantic_embedding_similarity(tmp_path):
    svc = _seed_multi_company_service(tmp_path)
    candidates, std = build_metric_catalog(svc, "dgw-cons-6t2026", ticker="DGW")
    assert std == "tt99"

    # Abbreviation expansion
    assert normalize_metric_phrase("VCSH") == "von chu so huu"
    assert normalize_metric_phrase("LNST") == "loi nhuan sau thue"
    assert normalize_metric_phrase("DT") == "doanh thu"

    # Link unaccented & abbreviated queries to exact TT99 codes
    m_260 = link_metric("dau tu tai chinh dai han", candidates)
    assert m_260 and m_260[0].candidate.metric_code == "260"
    assert m_260[0].score >= 0.95

    m_vcsh = link_metric("VCSH", candidates)
    assert m_vcsh and m_vcsh[0].candidate.metric_code == "400"
    assert m_vcsh[0].score >= 0.95

    m_lnst = link_metric("LNST", candidates)
    assert m_lnst and m_lnst[0].candidate.metric_code == "60"
    assert m_lnst[0].score >= 0.95

    # Semantic embedding callback (e.g. dense vector cosine >= 0.75) links paraphrased metric phrase
    def fake_dense_embed(texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            if "von dau tu dai han" in t or "dau tu tai chinh dai han" in t:
                out.append([0.96, 0.28, 0.0])
            else:
                out.append([0.0, 0.1, 0.99])
        return out

    m_sem = link_metric("von dau tu dai han", candidates, threshold=0.75, embed_fn=fake_dense_embed)
    assert m_sem and m_sem[0].candidate.metric_code == "260"
    assert m_sem[0].semantic_score >= 0.75

    # Unknown restrictive qualifier ("doanh thu thuần xuất khẩu") must stay below 0.75 threshold
    m_bad = link_metric("doanh thu thuan xuat khau", candidates, threshold=0.75)
    assert not m_bad


@pytest.mark.parametrize(
    "question,expected_value_substr,expected_code_or_metric,expected_page,expected_bbox",
    [
        (
            "đầu tư tài chính dài hạn của DGW là bao nhiêu",
            "36.259.250.864 VND",
            "260",
            8,
            [310.0, 412.0, 430.0, 428.0],
        ),
        (
            "dau tu tai chinh dai han DGW",
            "36.259.250.864 VND",
            "260",
            8,
            [310.0, 412.0, 430.0, 428.0],
        ),
        (
            "tong tai san DGW 6T2026",
            "7.850.000.000.000 VND",
            "280",
            8,
            [310.0, 520.0, 430.0, 536.0],
        ),
        (
            "LNST cua DGW",
            "185.400.000.000 VND",
            "Lợi nhuận sau thuế",
            10,
            [310.0, 460.0, 430.0, 476.0],
        ),
        (
            "VCSH của Thế Giới Số",
            "3.000.000.000.000 VND",
            "400",
            8,
            [310.0, 610.0, 430.0, 626.0],
        ),
        (
            "DT thuần DGW 6T2026",
            "11.250.000.000.000 VND",
            "10",
            10,
            [310.0, 180.0, 430.0, 196.0],
        ),
        (
            "dau tu tai chinh dai han TNT",
            "95.000.000.000 VND",
            "250",  # TT200 code for Đầu tư tài chính dài hạn on TNT!
            5,
            [290.0, 350.0, 410.0, 368.0],
        ),
    ],
)
def test_structured_first_pipeline_answers_dgw_variants_without_fallback(
    tmp_path,
    monkeypatch,
    question,
    expected_value_substr,
    expected_code_or_metric,
    expected_page,
    expected_bbox,
):
    svc = _seed_multi_company_service(tmp_path)
    svc.settings.colab_gpu_url = "https://demo.trycloudflare.com"

    # Structured-First Pipeline MUST answer immediately from DB facts without calling Colab LLM!
    monkeypatch.setattr(
        "financial_rag.colab_client.urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("LLM should not be called for structured fact lookup")),
    )

    # Note: document_id=None across 3 indexed reports — Query Parser auto-selects the right company & consolidated report!
    resp = svc.ask(question, document_id=None, use_llm=True)
    assert resp.answer_status == "answered"
    assert resp.mode == "structured"
    assert "Chưa có quy tắc và dữ kiện đủ" not in resp.answer
    assert expected_value_substr in resp.answer
    assert expected_code_or_metric in resp.answer
    assert resp.evidence
    assert resp.evidence[0].page == expected_page
    assert resp.evidence[0].bbox == expected_bbox


def test_structured_answer_includes_quick_closing_vs_opening_comparison(tmp_path):
    svc = _seed_multi_company_service(tmp_path)
    resp = svc.ask("đầu tư tài chính dài hạn của DGW là bao nhiêu")
    assert resp.answer_status == "answered"
    assert resp.mode == "structured"
    # Closing value (2026-06-30) + Opening value (2025-12-31) + Delta + Growth %
    assert "36.259.250.864 VND" in resp.answer
    assert "18.839.037.340 VND" in resp.answer
    assert "+17.420.213.524 VND" in resp.answer
    assert "+92,47%" in resp.answer
    assert "So sánh nhanh với đầu kỳ (2025-12-31)" in resp.answer
    assert len(resp.evidence[0].graph_facts) == 2
