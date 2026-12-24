import logging
from pathlib import Path

from financial_rag import colab_client
from financial_rag.answers import ALL_MISSING_LABEL, is_all_companies_query
from financial_rag.config import Settings
from financial_rag.models import Chunk, Document, FinancialFact, PageContent
from financial_rag.service import FinancialRAGService


def _seed_report(
    svc: FinancialRAGService,
    *,
    doc_id: str,
    ticker: str,
    year: int,
    standard: str = "tt99",
    scope: str = "consolidated",
    facts: list[dict] | None = None,
    pages: list[tuple[int, str]] | None = None,
) -> None:
    doc_pages = [
        PageContent(page=pg, text=txt, extraction_method="text")
        for pg, txt in (pages or [(1, f"Báo cáo tài chính {ticker} năm {year}.")])
    ]
    doc = Document(
        id=doc_id,
        source=f"{ticker.lower()}_{year}.pdf",
        name=f"{ticker} {year}.pdf",
        ticker=ticker,
        year=year,
        scope=scope,
        accounting_standard=standard,
        pages=doc_pages,
    )
    chunks: list[Chunk] = []
    chunk_by_page: dict[int, Chunk] = {}
    for pc in doc_pages:
        ch = Chunk(
            id=f"{doc_id}-p{pc.page}",
            document_id=doc_id,
            source=doc.source,
            page=pc.page,
            text=pc.text,
            financial_rows=[{"page": pc.page}] if facts else [],
            extraction_method="text",
        )
        chunks.append(ch)
        chunk_by_page[pc.page] = ch

    fact_objs: list[FinancialFact] = []
    for idx, spec in enumerate(facts or []):
        pg = spec.get("page", 1)
        ch = chunk_by_page[pg]
        fact_objs.append(
            FinancialFact(
                id=f"{doc_id}-f{idx}",
                metric=spec["metric"],
                value=spec["value"],
                raw_value=spec["raw_value"],
                unit=spec.get("unit", "VND"),
                period=spec.get("period", year),
                period_label=spec.get("period_label", f"{year}-12-31"),
                period_kind=spec.get("period_kind", "year"),
                scope=spec.get("scope", scope),
                metric_code=spec["metric_code"],
                statement=spec["statement"],
                quality=spec.get("quality", "consistent"),
                chunk_id=ch.id,
                source=doc.source,
                page=pg,
                confidence=0.95,
                document_id=doc_id,
                ticker=ticker,
                accounting_standard=standard,
                bbox=[10.0, 20.0, 200.0, 40.0],
                extraction_method="text",
            )
        )

    svc.store.save_document(
        doc,
        metadata={
            "id": doc_id,
            "ticker": ticker,
            "year": year,
            "scope": scope,
            "accounting_standard": standard,
            "name": doc.name,
            "pages": len(doc_pages),
        },
    )
    svc.graph.add_document(doc, chunks, fact_objs)
    svc.retriever.upsert(chunks)
    if fact_objs:
        svc.store.save_facts(fact_objs)


def _make_six_company_service(tmp_path: Path, *, colab_url: str | None = None) -> FinancialRAGService:
    svc = FinancialRAGService(
        Settings(_env_file=None, data_dir=tmp_path / "data", colab_gpu_url=colab_url)
    )
    # AAA: TT99, VND, highest revenue (1,000,000 VND) and gross margin 40%
    _seed_report(
        svc,
        doc_id="doc-aaa",
        ticker="AAA",
        year=2025,
        standard="tt99",
        pages=[
            (2, "Báo cáo kiểm toán độc lập: Ý kiến chấp nhận toàn phần. Đơn vị kiểm toán: KPMG Việt Nam."),
            (5, "Doanh thu thuần: 1.000.000 VND. Lợi nhuận gộp: 400.000 VND."),
            (8, "Tổng tài sản: 2.500.000 VND."),
            (10, "Lưu chuyển tiền thuần từ hoạt động kinh doanh: 300.000 VND."),
            (15, "Số lượng nhân viên của công ty tại ngày cuối kỳ là 450 người."),
        ],
        facts=[
            {"statement": "income", "metric_code": "10", "metric": "Doanh thu thuần", "value": 1000000, "raw_value": "1.000.000", "page": 5, "period_label": "2025"},
            {"statement": "income", "metric_code": "20", "metric": "Lợi nhuận gộp", "value": 400000, "raw_value": "400.000", "page": 5, "period_label": "2025"},
            {"statement": "balance", "metric_code": "280", "metric": "Tổng tài sản", "value": 2500000, "raw_value": "2.500.000", "page": 8, "period_kind": "instant", "period_label": "2025-12-31"},
            {"statement": "cashflow", "metric_code": "20", "metric": "Lưu chuyển tiền thuần từ hoạt động kinh doanh", "value": 300000, "raw_value": "300.000", "page": 10, "period_label": "2025"},
        ],
    )
    # BBB: TT200, unit triệu đồng (3 triệu = 3,000,000 VND -> #1 after normalization!), total assets code 270
    _seed_report(
        svc,
        doc_id="doc-bbb",
        ticker="BBB",
        year=2025,
        standard="tt200",
        pages=[
            (2, "Báo cáo kiểm toán độc lập: Ý kiến ngoại trừ do chưa đối chiếu công nợ phải thu. Kiểm toán bởi PwC."),
            (6, "Doanh thu thuần: 3 triệu đồng. Lợi nhuận gộp: 1,5 triệu đồng."),
            (9, "Tổng tài sản: 5 triệu đồng."),
            (11, "Lưu chuyển tiền thuần từ hoạt động kinh doanh: 1,2 triệu đồng."),
            (18, "Tổng số lượng nhân sự cuối kỳ là 1.200 người."),
        ],
        facts=[
            {"statement": "income", "metric_code": "10", "metric": "Doanh thu thuần", "value": 3, "raw_value": "3", "unit": "triệu đồng", "page": 6, "period_label": "2025"},
            {"statement": "income", "metric_code": "20", "metric": "Lợi nhuận gộp", "value": 1.5, "raw_value": "1,5", "unit": "triệu đồng", "page": 6, "period_label": "2025"},
            {"statement": "balance", "metric_code": "270", "metric": "Tổng tài sản", "value": 5, "raw_value": "5", "unit": "triệu đồng", "page": 9, "period_kind": "instant", "period_label": "2025-12-31"},
            {"statement": "cashflow", "metric_code": "20", "metric": "Lưu chuyển tiền thuần từ hoạt động kinh doanh", "value": 1.2, "raw_value": "1,2", "unit": "triệu đồng", "page": 11, "period_label": "2025"},
        ],
    )
    # CCC: TT99, VND, revenue 2,000,000 VND (#2), has an older 2024 report to verify ticker dedup!
    _seed_report(
        svc,
        doc_id="doc-ccc-2024",
        ticker="CCC",
        year=2024,
        standard="tt99",
        pages=[(5, "Doanh thu thuần: 900.000 VND.")],
        facts=[
            {"statement": "income", "metric_code": "10", "metric": "Doanh thu thuần", "value": 900000, "raw_value": "900.000", "page": 5, "period": 2024, "period_label": "2024"},
        ],
    )
    _seed_report(
        svc,
        doc_id="doc-ccc",
        ticker="CCC",
        year=2025,
        standard="tt99",
        pages=[
            (3, "Báo cáo kiểm toán độc lập: Ý kiến chấp nhận toàn phần có đoạn nhấn mạnh về khả năng hoạt động liên tục."),
            (5, "Doanh thu thuần: 2.000.000 VND. Lợi nhuận gộp: 200.000 VND."),
            (8, "Tổng tài sản: 1.800.000 VND."),
            (10, "Lưu chuyển tiền thuần từ hoạt động kinh doanh: 150.000 VND."),
            (14, "Số lượng lao động tại 31/12/2025 là 310 nhân viên."),
        ],
        facts=[
            {"statement": "income", "metric_code": "10", "metric": "Doanh thu thuần", "value": 2000000, "raw_value": "2.000.000", "page": 5, "period_label": "2025"},
            {"statement": "income", "metric_code": "20", "metric": "Lợi nhuận gộp", "value": 200000, "raw_value": "200.000", "page": 5, "period_label": "2025"},
            {"statement": "balance", "metric_code": "280", "metric": "Tổng tài sản", "value": 1800000, "raw_value": "1.800.000", "page": 8, "period_kind": "instant", "period_label": "2025-12-31"},
            {"statement": "cashflow", "metric_code": "20", "metric": "Lưu chuyển tiền thuần từ hoạt động kinh doanh", "value": 150000, "raw_value": "150.000", "page": 10, "period_label": "2025"},
        ],
    )
    # DDD: TT99, VND, revenue needs_review -> excluded from ranking and annotated explicitly
    _seed_report(
        svc,
        doc_id="doc-ddd",
        ticker="DDD",
        year=2025,
        standard="tt99",
        pages=[
            (2, "Báo cáo kiểm toán độc lập: Ý kiến chấp nhận toàn phần. Đơn vị kiểm toán: Deloitte."),
            (5, "Doanh thu thuần: 9.999.999 VND."),
            (8, "Tổng tài sản: 1.000.000 VND."),
        ],
        facts=[
            {"statement": "income", "metric_code": "10", "metric": "Doanh thu thuần", "value": 9999999, "raw_value": "9.999.999", "page": 5, "period_label": "2025", "quality": "needs_review"},
            {"statement": "balance", "metric_code": "280", "metric": "Tổng tài sản", "value": 1000000, "raw_value": "1.000.000", "page": 8, "period_kind": "instant", "period_label": "2025-12-31"},
        ],
    )
    # EEE: TT99, missing revenue & audit & headcount -> must show ALL_MISSING_LABEL
    _seed_report(
        svc,
        doc_id="doc-eee",
        ticker="EEE",
        year=2025,
        standard="tt99",
        pages=[(1, "Báo cáo tóm tắt tình hình hoạt động EEE năm 2025.")],
        facts=[],
    )
    return svc


def test_all_quantitative_revenue_ranking_tt99_tt200_units_and_missing(tmp_path, caplog):
    svc = _make_six_company_service(tmp_path)
    with caplog.at_level(logging.INFO):
        res = svc.ask("Xếp hạng doanh thu thuần trong các doanh nghiệp năm 2025", use_llm=True)

    print("\n=== QUANT 1 (Revenue ALL) ===\n" + res.answer)
    assert res.answer_status == "answered"
    assert res.reason_code == "all_companies_quantitative_ranking"
    assert res.mode == "calculation"  # mixed VND vs triệu đồng normalized
    assert "Đã quét 5 doanh nghiệp: AAA, BBB, CCC, DDD, EEE" in res.answer
    # Order must be BBB (3M) > CCC (2M) > AAA (1M)
    pos_bbb = res.answer.index("| 1 | BBB")
    pos_ccc = res.answer.index("| 2 | CCC")
    pos_aaa = res.answer.index("| 3 | AAA")
    assert pos_bbb < pos_ccc < pos_aaa
    # DDD is needs_review (excluded from rank 1-3), EEE is missing
    assert "needs_review" in res.answer and "DDD" in res.answer
    assert "9.999.999" not in res.answer
    assert ALL_MISSING_LABEL in res.answer
    assert any("ALL_STRUCTURED_QUANTITATIVE" in s for s in res.steps)
    assert any("ALL_STRUCTURED_QUANTITATIVE" in rec.message for rec in caplog.records)
    assert any("bỏ qua use_llm" in w for w in res.warnings)


def test_all_quantitative_assets_cfo_and_gross_margin(tmp_path, caplog):
    svc = _make_six_company_service(tmp_path)
    with caplog.at_level(logging.INFO):
        assets_res = svc.ask("Top 2 doanh nghiệp có tổng tài sản cao nhất năm 2025")
        cfo_res = svc.ask("Công ty nào có CFO thấp nhất trong các doanh nghiệp?")
        margin_res = svc.ask("So sánh biên lợi nhuận gộp giữa các doanh nghiệp năm 2025")

    print("\n=== QUANT 2 (Assets Top 2) ===\n" + assets_res.answer)
    # TT200 code 270 (BBB = 5M) > TT99 code 280 (AAA = 2.5M); top 2 excludes CCC/DDD from ranked table
    assert assets_res.answer_status == "answered"
    assert assets_res.answer.index("| 1 | BBB") < assets_res.answer.index("| 2 | AAA")
    assert "| 3 | CCC" not in assets_res.answer

    # CFO ascending: CCC (150k) < AAA (300k) < BBB (1.2M)
    assert cfo_res.answer_status == "answered"
    assert cfo_res.answer.index("| 1 | CCC") < cfo_res.answer.index("| 2 | AAA") < cfo_res.answer.index("| 3 | BBB")

    # Gross margin: BBB (50%) > AAA (40%) > CCC (10%)
    assert margin_res.answer_status == "answered"
    assert "50,00 %" in margin_res.answer
    assert "40,00 %" in margin_res.answer
    assert "10,00 %" in margin_res.answer
    assert margin_res.answer.index("| 1 | BBB") < margin_res.answer.index("| 2 | AAA") < margin_res.answer.index("| 3 | CCC")


def test_all_qualitative_map_reduce_local_and_llm(tmp_path, monkeypatch, caplog):
    svc = _make_six_company_service(tmp_path, colab_url="https://demo.trycloudflare.com")
    with caplog.at_level(logging.INFO):
        local_res = svc.ask("So sánh ý kiến kiểm toán của các doanh nghiệp", use_llm=False)

    print("\n=== QUAL 1 (Audit Opinion Local Map-Reduce) ===\n" + local_res.answer)
    assert local_res.answer_status == "answered"
    assert local_res.reason_code == "all_companies_map_reduce_local"
    assert "Đã quét 5 doanh nghiệp: AAA, BBB, CCC, DDD, EEE" in local_res.answer
    assert "chấp nhận toàn phần" in local_res.answer.lower()
    assert "ngoại trừ" in local_res.answer.lower()
    assert ALL_MISSING_LABEL in local_res.answer
    assert any("ALL_MAP_REDUCE_QUALITATIVE" in rec.message for rec in caplog.records)
    # Every evidence item points to the exact company document_id & page
    ev_docs = {ev.document_id for ev in local_res.evidence}
    assert {"doc-aaa", "doc-bbb", "doc-ccc", "doc-ddd"}.issubset(ev_docs)
    assert "doc-eee" not in ev_docs

    synth_calls = []

    def fake_synthesize(_settings, q, evidence_text, **kwargs):
        synth_calls.append((q, evidence_text, kwargs))
        # Return concise synthesis referencing exact [1]..[4] citations (no invented numbers)
        return (
            (
                "AAA: Ý kiến chấp nhận toàn phần (KPMG Việt Nam) [1].\n"
                "BBB: Ý kiến ngoại trừ (PwC) [2].\n"
                "CCC: Ý kiến chấp nhận toàn phần có đoạn nhấn mạnh [3].\n"
                "DDD: Ý kiến chấp nhận toàn phần (Deloitte) [4].\n"
                f"EEE: {ALL_MISSING_LABEL}."
            ),
            "Qwen2.5-7B-Instruct",
            0.35,
        )

    monkeypatch.setattr(colab_client, "synthesize", fake_synthesize)
    llm_res = svc.ask("So sánh ý kiến kiểm toán của các doanh nghiệp", use_llm=True)
    # Crucial: single-shot Reduce (NOT 5 per-doc LLM calls!)
    assert len(synth_calls) == 1
    assert synth_calls[0][2].get("mode") == "multi_doc_reduce"
    assert synth_calls[0][2].get("max_new_tokens") == 1024
    assert llm_res.mode == "llm"
    assert llm_res.answer_status == "answered"
    assert llm_res.reason_code == "all_companies_map_reduce_llm"
    assert "Đã quét 5 doanh nghiệp: AAA, BBB, CCC, DDD, EEE" in llm_res.answer


def test_colab_server_synthesize_switches_prompt_and_tokens_for_multi_doc_reduce(monkeypatch):
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import colab_gpu_server as server

    captured = []

    def fake_run_qa_llm(messages, *, max_new_tokens=512):
        captured.append((messages[0]["content"], max_new_tokens))
        return '{"sufficient": true, "answer": "OK [1].", "missing_info": [], "citations": [1]}', "mock"

    monkeypatch.setattr(server, "_run_qa_llm", fake_run_qa_llm)

    server.synthesize(server.SynthesizeRequest(question="Doanh thu?", evidence="[1] Trang 1: 100"))
    server.synthesize(
        server.SynthesizeRequest(
            question="So sánh ý kiến kiểm toán của các doanh nghiệp",
            evidence="[1] AAA: chấp nhận toàn phần",
            mode="multi_doc_reduce",
            max_new_tokens=1024,
        )
    )
    assert captured[0] == (server._SYNTHESIZE_SYSTEM_PROMPT, 512)
    assert captured[1] == (server._MULTI_DOC_REDUCE_SYSTEM_PROMPT, 1024)


def test_all_qualitative_headcount_map_reduce(tmp_path, caplog):
    svc = _make_six_company_service(tmp_path)
    with caplog.at_level(logging.INFO):
        res = svc.ask("So sánh số lượng nhân sự trong tất cả các công ty", use_llm=False)

    print("\n=== QUAL 2 (Headcount Map-Reduce) ===\n" + res.answer)
    assert res.answer_status == "answered"
    assert res.reason_code == "all_companies_map_reduce_local"
    assert "450" in res.answer
    assert "1.200" in res.answer
    assert "310" in res.answer
    assert ALL_MISSING_LABEL in res.answer
    ev_docs = {ev.document_id for ev in res.evidence}
    assert {"doc-aaa", "doc-bbb", "doc-ccc"}.issubset(ev_docs)
    assert "doc-ddd" not in ev_docs and "doc-eee" not in ev_docs
    assert any("ALL_MAP_REDUCE_QUALITATIVE" in rec.message for rec in caplog.records)


def test_ambiguous_single_company_still_requires_document_selection(tmp_path):
    svc = _make_six_company_service(tmp_path)
    for q in (
        "Doanh thu thuần",
        "Tổng tài sản năm 2025?",
        "Công ty có mảng nào doanh thu cao nhất?",
        "So sánh doanh thu năm 2025 và 2024 của công ty",
    ):
        assert not is_all_companies_query(q), q
        res = svc.ask(q)
        assert res.answer_status == "needs_clarification", q
        assert res.reason_code == "document_required", q


def test_named_two_company_qualitative_comparison_scopes_to_two_docs(tmp_path):
    svc = _make_six_company_service(tmp_path)
    res = svc.ask("So sánh ý kiến kiểm toán của AAA và BBB", use_llm=False)
    assert res.answer_status == "answered"
    assert res.reason_code == "all_companies_map_reduce_local"
    assert "Đã quét 2 doanh nghiệp: AAA, BBB" in res.answer
    assert {ev.document_id for ev in res.evidence} == {"doc-aaa", "doc-bbb"}


def test_dashboard_js_supports_all_docs_mode():
    js_path = Path(__file__).resolve().parents[1] / "src" / "financial_rag" / "dashboard.js"
    js = js_path.read_text(encoding="utf-8")
    assert "ALL_DOCS_VALUE = '__ALL__'" in js
    assert "document_id: isAllMode ? null : reportId" in js
