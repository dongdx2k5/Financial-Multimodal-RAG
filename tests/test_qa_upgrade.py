from __future__ import annotations

import json
import threading
from decimal import Decimal

import pytest

from financial_rag import colab_client
from financial_rag.calculator import evaluate_formula
from financial_rag.config import Settings
from financial_rag.models import Chunk, Document, FinancialFact, PageContent
from financial_rag.service import FinancialRAGService


def _fact(
    fid: str,
    *,
    metric: str,
    value: float,
    raw_value: str,
    unit: str | None = "tỷ đồng",
    period: int = 2025,
    period_label: str = "2025",
    period_kind: str = "year",
    scope: str = "consolidated",
    statement: str = "income",
    metric_code: str | None = "60",
    quality: str = "verified",
    source: str = "report.pdf",
    ticker: str = "VNM",
    chunk_id: str = "chk-1",
    page: int = 1,
    bbox: list[float] | None = None,
    accounting_standard: str = "tt99",
) -> FinancialFact:
    return FinancialFact(
        id=fid,
        document_id="doc-1",
        chunk_id=chunk_id,
        source=source,
        page=page,
        ticker=ticker,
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
        confidence=0.95,
        bbox=bbox,
        accounting_standard=accounting_standard,
    )


def test_evaluate_formula_decimal_units_avg_and_security_guards():
    lnst = _fact("f-lnst", metric="Lợi nhuận sau thuế", value=200.0, raw_value="200", unit="tỷ")
    assets_end = _fact(
        "f-ae",
        metric="Tổng tài sản",
        value=1_000_000.0,
        raw_value="1.000.000",
        unit="triệu đồng",
        period_label="2025-12-31",
        period_kind="instant",
        statement="balance",
        metric_code="280",
    )
    assets_start = _fact(
        "f-as",
        metric="Tổng tài sản",
        value=600.0,
        raw_value="600",
        unit="tỷ đồng",
        period=2024,
        period_label="2024-12-31",
        period_kind="instant",
        statement="balance",
        metric_code="280",
    )

    res = evaluate_formula(
        "f0 / avg(f1, f2) * 100",
        {lnst.id: lnst, assets_end.id: assets_end, assets_start.id: assets_start},
        var_to_fact_id={"f0": lnst.id, "f1": assets_end.id, "f2": assets_start.id},
    )
    assert res["operation"] == "formula"
    assert Decimal(res["value"]) == Decimal(25)
    assert res["unit"] == "%"
    assert "avg(" in res["formula"]

    # Security: dangerous AST constructs MUST raise ValueError.
    fact_map = {"f0": lnst, "f1": assets_end}
    for malicious in (
        "__import__('os').system('echo pwn')",
        "f0.value / f1.value",
        "f0[0] + 1",
        "(lambda x: x)(f0)",
        "sum([f0, f1])",
    ):
        with pytest.raises(ValueError):
            evaluate_formula(malicious, fact_map)

    # Division by zero blocked cleanly.
    zero_fact = _fact("f-z", metric="Tổng tài sản", value=0.0, raw_value="0", statement="balance", metric_code="280")
    with pytest.raises(ValueError, match="chia cho 0"):
        evaluate_formula("f0 / f1", {"f0": lnst, "f1": zero_fact})

    # Quality needs_review blocked.
    bad_fact = lnst.model_copy(update={"quality": "needs_review"})
    with pytest.raises(ValueError, match="đối chiếu"):
        evaluate_formula("f0 / f1", {"f0": bad_fact, "f1": assets_end})

    # Mixing scope (separate vs consolidated) blocked.
    sep_assets = assets_end.model_copy(update={"scope": "separate"})
    with pytest.raises(ValueError, match="phạm vi"):
        evaluate_formula("f0 / f1", {"f0": lnst, "f1": sep_assets})

    # Missing unit blocked.
    no_unit = assets_end.model_copy(update={"unit": None})
    with pytest.raises(ValueError, match="đơn vị"):
        evaluate_formula("f0 / f1", {"f0": lnst, "f1": no_unit})

    # Adding currency and percentage blocked.
    pct_fact = _fact("f-pct", metric="Tỷ suất", value=15.0, raw_value="15", unit="%")
    with pytest.raises(ValueError, match="khác đơn vị"):
        evaluate_formula("f0 + f1", {"f0": lnst, "f1": pct_fact})


def _build_standard_service(tmp_path, *, std: str) -> FinancialRAGService:
    svc = FinancialRAGService(Settings(_env_file=None, data_dir=tmp_path / std))
    assets_code = "270" if std == "tt200" else "280"
    doc = Document(
        id=f"doc-{std}",
        source=f"{std}.pdf",
        ticker="ABC",
        year=2025,
        scope="consolidated",
        accounting_standard=std,
        pages=[PageContent(page=1, text="Báo cáo tài chính")],
    )
    c_inc = Chunk(
        id=f"c-inc-{std}",
        document_id=doc.id,
        source=doc.source,
        page=1,
        text=(
            "Doanh thu thuần: 1.000\n"
            "Lợi nhuận thuần từ hoạt động kinh doanh: 150\n"
            "Chi phí bán hàng: 100\n"
            "Chi phí quản lý doanh nghiệp: 50\n"
            "Lợi nhuận sau thuế: 120"
        ),
        financial_rows=[{"metric": "Doanh thu thuần", "metric_code": "10", "value": 1000}],
        accounting_standard=std,
    )
    c_bs = Chunk(
        id=f"c-bs-{std}",
        document_id=doc.id,
        source=doc.source,
        page=2,
        text=(
            f"Tổng tài sản ({assets_code}) cuối năm 2025: 1.000; cuối năm 2024: 600\n"
            "Nợ phải trả (300) cuối năm 2025: 400\n"
            "Vốn chủ sở hữu (400) cuối năm 2025: 600; cuối năm 2024: 400\n"
            "Tổng cộng nguồn vốn (440) cuối năm 2025: 1.000"
        ),
        financial_rows=[{"metric": "Tổng tài sản", "metric_code": assets_code, "value": 1000}],
        accounting_standard=std,
    )
    facts = [
        FinancialFact(
            id=f"{std}-inc-10",
            document_id=doc.id,
            chunk_id=c_inc.id,
            source=doc.source,
            page=1,
            ticker="ABC",
            metric="Doanh thu thuần",
            metric_code="10",
            statement="income",
            value=1000.0,
            raw_value="1.000",
            unit="VND",
            period=2025,
            period_label="2025",
            period_kind="year",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
        FinancialFact(
            id=f"{std}-inc-30",
            document_id=doc.id,
            chunk_id=c_inc.id,
            source=doc.source,
            page=1,
            ticker="ABC",
            metric="Lợi nhuận thuần từ hoạt động kinh doanh",
            metric_code="30",
            statement="income",
            value=150.0,
            raw_value="150",
            unit="VND",
            period=2025,
            period_label="2025",
            period_kind="year",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
        FinancialFact(
            id=f"{std}-inc-25",
            document_id=doc.id,
            chunk_id=c_inc.id,
            source=doc.source,
            page=1,
            ticker="ABC",
            metric="Chi phí bán hàng",
            metric_code="25",
            statement="income",
            value=100.0,
            raw_value="100",
            unit="VND",
            period=2025,
            period_label="2025",
            period_kind="year",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
        FinancialFact(
            id=f"{std}-inc-26",
            document_id=doc.id,
            chunk_id=c_inc.id,
            source=doc.source,
            page=1,
            ticker="ABC",
            metric="Chi phí quản lý doanh nghiệp",
            metric_code="26",
            statement="income",
            value=50.0,
            raw_value="50",
            unit="VND",
            period=2025,
            period_label="2025",
            period_kind="year",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
        FinancialFact(
            id=f"{std}-inc-60",
            document_id=doc.id,
            chunk_id=c_inc.id,
            source=doc.source,
            page=1,
            ticker="ABC",
            metric="Lợi nhuận sau thuế",
            metric_code="60",
            statement="income",
            value=120.0,
            raw_value="120",
            unit="VND",
            period=2025,
            period_label="2025",
            period_kind="year",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
        FinancialFact(
            id=f"{std}-bs-assets-2025",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=2,
            ticker="ABC",
            metric="Tổng cộng tài sản",
            metric_code=assets_code,
            statement="balance",
            value=1000.0,
            raw_value="1.000",
            unit="VND",
            period=2025,
            period_label="2025-12-31",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
        FinancialFact(
            id=f"{std}-bs-assets-2024",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=2,
            ticker="ABC",
            metric="Tổng cộng tài sản",
            metric_code=assets_code,
            statement="balance",
            value=600.0,
            raw_value="600",
            unit="VND",
            period=2024,
            period_label="2024-12-31",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
        FinancialFact(
            id=f"{std}-bs-300",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=2,
            ticker="ABC",
            metric="Nợ phải trả",
            metric_code="300",
            statement="balance",
            value=400.0,
            raw_value="400",
            unit="VND",
            period=2025,
            period_label="2025-12-31",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
        FinancialFact(
            id=f"{std}-bs-400-2025",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=2,
            ticker="ABC",
            metric="Vốn chủ sở hữu",
            metric_code="400",
            statement="balance",
            value=600.0,
            raw_value="600",
            unit="VND",
            period=2025,
            period_label="2025-12-31",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
        FinancialFact(
            id=f"{std}-bs-400-2024",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=2,
            ticker="ABC",
            metric="Vốn chủ sở hữu",
            metric_code="400",
            statement="balance",
            value=400.0,
            raw_value="400",
            unit="VND",
            period=2024,
            period_label="2024-12-31",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
        FinancialFact(
            id=f"{std}-bs-440-2025",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=2,
            ticker="ABC",
            metric="Tổng cộng nguồn vốn",
            metric_code="440",
            statement="balance",
            value=1000.0,
            raw_value="1.000",
            unit="VND",
            period=2025,
            period_label="2025-12-31",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.95,
            accounting_standard=std,
        ),
    ]
    svc.retriever.upsert([c_inc, c_bs])
    svc.graph.add_document(doc, [c_inc, c_bs], facts)
    return svc


@pytest.mark.parametrize("std", ["tt200", "tt99"])
def test_expanded_deterministic_ratios_work_for_both_tt200_and_tt99(tmp_path, std):
    svc = _build_standard_service(tmp_path, std=std)
    doc_id = f"doc-{std}"

    cases = [
        ("Biên lợi nhuận hoạt động năm 2025 là bao nhiêu?", "15,00 %"),
        ("Tỷ trọng chi phí bán hàng trên doanh thu thuần năm 2025?", "10,00 %"),
        ("Tỷ trọng chi phí quản lý doanh nghiệp năm 2025 là bao nhiêu?", "5,00 %"),
        ("Hệ số nợ trên tổng tài sản năm 2025 là bao nhiêu?", "40,00 %"),
        ("Tỷ lệ VCSH trên tổng nguồn vốn năm 2025?", "60,00 %"),
        ("ROA năm 2025 là bao nhiêu?", "15,00 %"),  # 120 / avg(1000, 600) * 100 = 15%
        ("ROE năm 2025 là bao nhiêu?", "24,00 %"),  # 120 / avg(600, 400) * 100 = 24%
    ]
    for question, expected_val in cases:
        ans = svc.ask(question, document_id=doc_id, use_llm=True)
        assert ans.mode == "calculation"
        assert ans.answer_status == "answered"
        assert expected_val in ans.answer

    # Remove 2024 asset fact -> single-period ROA computes with explicit single-period note in steps.
    assets_code = "270" if std == "tt200" else "280"
    svc.graph.graph.remove_node(f"{std}-bs-assets-2024")
    roa_single = svc.ask("ROA năm 2025 là bao nhiêu?", document_id=doc_id)
    assert roa_single.mode == "calculation"
    assert "12,00 %" in roa_single.answer  # 120 / 1000 * 100
    assert any("1 kỳ số dư" in s for s in roa_single.steps)
    assert any(
        f.metric_code == assets_code for ev in roa_single.evidence for f in ev.graph_facts
    )


def test_colab_plan_formula_endpoint_and_service_decimal_execution(tmp_path, monkeypatch):
    from scripts import colab_gpu_server as server

    # 1. Test /v1/qa/plan_formula endpoint on Colab server using mocked QA LLM.
    monkeypatch.setattr(
        server,
        "_run_qa_llm",
        lambda _msgs, **_kw: (
            json.dumps(
                {
                    "supported": True,
                    "expression": "f0 / f1 * 100",
                    "used_vars": ["f0", "f1"],
                    "result_unit": "%",
                    "label": "Biên lợi nhuận gộp / LNTT",
                    "reason": None,
                }
            ),
            "Qwen/Qwen2.5-7B-Instruct",
        ),
    )
    server_res = server.plan_formula(
        server.PlanFormulaRequest(
            question="Tính tỷ lệ chi phí bán hàng trên chi phí quản lý doanh nghiệp năm 2025?",
            facts=[
                server.FormulaFactCandidate(
                    var="f0",
                    fact_id="tt99-inc-25",
                    metric="Chi phí bán hàng",
                    metric_code="25",
                    statement="income",
                    period_label="2025",
                    unit="VND",
                    scope="consolidated",
                    quality="verified",
                ),
                server.FormulaFactCandidate(
                    var="f1",
                    fact_id="tt99-inc-26",
                    metric="Chi phí quản lý doanh nghiệp",
                    metric_code="26",
                    statement="income",
                    period_label="2025",
                    unit="VND",
                    scope="consolidated",
                    quality="verified",
                ),
            ],
        )
    )
    assert server_res["supported"] is True and server_res["expression"] == "f0 / f1 * 100"

    # 2. End-to-end service.ask calls /v1/qa/plan_formula outside lock and executes with Decimal.
    svc = _build_standard_service(tmp_path, std="tt99")
    svc = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=tmp_path / "tt99",
            colab_gpu_url="https://demo.trycloudflare.com",
        )
    )

    def _mock_post(_s, path, body):
        can_acquire = False

        def _probe():
            nonlocal can_acquire
            if svc.lock.acquire(blocking=False):
                can_acquire = True
                svc.lock.release()

        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=2.0)
        assert can_acquire

        if path == "/v1/qa/parse_intent":
            return {"statement": None, "metric_code": None, "periods": [], "operation": "lookup"}
        if path == "/v1/qa/plan_formula":
            by_code = {f["metric_code"]: f["var"] for f in body["facts"]}
            v_sell = by_code["25"]
            v_ga = by_code["26"]
            return {
                "supported": True,
                "expression": f"{v_sell} / {v_ga} * 100",
                "used_vars": [v_sell, v_ga],
                "result_unit": "%",
                "label": "Tỷ lệ chi phí bán hàng / chi phí QLDN",
                "reason": None,
            }
        if path == "/v1/qa/synthesize":
            return {
                "answer": "Chi phí bán hàng 100 VND và chi phí QLDN 50 VND [1].",
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "elapsed_seconds": 0.2,
            }
        raise AssertionError(f"Unexpected path: {path}")

    monkeypatch.setattr(colab_client, "_post_json", _mock_post)
    ans = svc.ask(
        "Tính tỷ lệ chi phí bán hàng trên chi phí quản lý doanh nghiệp năm 2025?",
        document_id="doc-tt99",
        use_llm=True,
    )
    assert ans.mode == "calculation"
    assert ans.answer_status == "answered"
    assert ans.reason_code == "colab_planned_decimal_formula"
    assert "200,00 %" in ans.answer
    assert "[1]" in ans.answer and "[2]" in ans.answer
    assert any("evaluate_formula" in s or "Decimal" in s for s in ans.steps)

    # 3. Unsafe planned formula triggers clean fallback rather than crashing or hallucinating.
    monkeypatch.setattr(
        colab_client,
        "_post_json",
        lambda _s, path, _body: (
            {
                "supported": True,
                "expression": "__import__('os').listdir('.')",
                "used_vars": [],
                "result_unit": "%",
                "label": "bad",
                "reason": None,
            }
            if path == "/v1/qa/plan_formula"
            else (
                {"answer": "Chi phí bán hàng 100 VND và chi phí QLDN 50 VND [1].", "model": "q", "elapsed_seconds": 0.1}
                if path == "/v1/qa/synthesize"
                else {"statement": None, "metric_code": None}
            )
        ),
    )
    fallback_ans = svc.ask(
        "Tính tỷ lệ chi phí bán hàng trên chi phí quản lý doanh nghiệp năm 2025?",
        document_id="doc-tt99",
        use_llm=True,
    )
    assert fallback_ans.mode != "calculation"
    assert any("Không thực thi được công thức" in w for w in fallback_ans.warnings)


def test_structured_table_and_chart_direct_lookup_with_provenance_warning(tmp_path):
    svc = FinancialRAGService(Settings(_env_file=None, data_dir=tmp_path / "tbl_chart"))
    doc = Document(
        id="doc-tc",
        source="tc.pdf",
        ticker="VNM",
        year=2025,
        scope="consolidated",
        pages=[PageContent(page=18, text="Bảng thuyết minh"), PageContent(page=22, text="Biểu đồ")],
    )
    c_tbl = Chunk(
        id="c-tbl",
        document_id=doc.id,
        source=doc.source,
        page=18,
        text="V.10 Hàng tồn kho | Nguyên vật liệu: 80.000.000 VND | Thành phẩm tồn kho: 40.000.000 VND",
        bbox=[40.0, 120.0, 520.0, 220.0],
        extraction_method="ocr",
    )
    c_chart = Chunk(
        id="c-chart",
        document_id=doc.id,
        source=doc.source,
        page=22,
        text="Biểu đồ sản lượng sữa bột năm 2025: 125 nghìn tấn",
        bbox=[60.0, 90.0, 500.0, 320.0],
        extraction_method="vlm_chart",
    )
    f_table = FinancialFact(
        id="f-tbl-nvl",
        document_id=doc.id,
        chunk_id=c_tbl.id,
        source=doc.source,
        page=18,
        ticker="VNM",
        metric="Nguyên vật liệu tồn kho",
        statement="table",
        value=80_000_000.0,
        raw_value="80.000.000",
        unit="VND",
        period=2025,
        period_label="2025-12-31",
        period_kind="instant",
        scope="consolidated",
        quality="ocr_unverified",
        confidence=0.88,
        bbox=[180.0, 145.0, 310.0, 162.0],
        extraction_method="ocr",
    )
    f_chart = FinancialFact(
        id="f-chart-milk",
        document_id=doc.id,
        chunk_id=c_chart.id,
        source=doc.source,
        page=22,
        ticker="VNM",
        metric="Sản lượng sữa bột",
        statement="chart",
        value=125.0,
        raw_value="125",
        unit="nghìn tấn",
        period=2025,
        period_label="2025",
        period_kind="year",
        scope="consolidated",
        quality="unverified",
        confidence=0.90,
        bbox=[220.0, 190.0, 290.0, 215.0],
        extraction_method="vlm_chart",
    )
    # Ambiguous duplicate name ("Khác") across two rows at same period.
    f_amb1 = f_table.model_copy(
        update={"id": "f-amb-1", "metric": "Chi phí khác", "value": 10.0, "raw_value": "10"}
    )
    f_amb2 = f_table.model_copy(
        update={"id": "f-amb-2", "metric": "Chi phí khác", "value": 25.0, "raw_value": "25"}
    )

    svc.retriever.upsert([c_tbl, c_chart])
    svc.graph.add_document(doc, [c_tbl, c_chart], [f_table, f_chart, f_amb1, f_amb2])

    res_tbl = svc.ask("Nguyên vật liệu tồn kho năm 2025 là bao nhiêu?", document_id=doc.id)
    assert res_tbl.mode == "structured"
    assert res_tbl.answer_status == "answered"
    assert "80.000.000 VND" in res_tbl.answer
    assert res_tbl.evidence[0].bbox == [180.0, 145.0, 310.0, 162.0]
    assert any("unverified/ocr_unverified" in w and "200/99" in w for w in res_tbl.warnings)

    res_chart = svc.ask("Sản lượng sữa bột năm 2025 trong biểu đồ là bao nhiêu?", document_id=doc.id)
    assert res_chart.mode == "structured"
    assert res_chart.answer_status == "answered"
    assert "125 nghìn tấn" in res_chart.answer
    assert res_chart.evidence[0].bbox == [220.0, 190.0, 290.0, 215.0]
    assert any("unverified/ocr_unverified" in w for w in res_chart.warnings)

    res_amb = svc.ask("Chi phí khác năm 2025 là bao nhiêu?", document_id=doc.id)
    assert res_amb.answer_status == "needs_clarification"
    assert res_amb.reason_code == "ambiguous_table_fact"
