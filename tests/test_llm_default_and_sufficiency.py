from __future__ import annotations

import importlib.util
import inspect
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from financial_rag import api, cli, colab_client
from financial_rag.answers import answer_from_intent_payload
from financial_rag.calculator import evaluate_formula
from financial_rag.config import Settings
from financial_rag.graph import KnowledgeGraph
from financial_rag.models import Chunk, Document, Evidence, FinancialFact, PageContent
from financial_rag.postgres_store import FinancialPostgresStore
from financial_rag.service import FinancialRAGService
from financial_rag.sqlite_store import FinancialSQLiteStore


def _load_colab_server_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_gpu_server.py"
    spec = importlib.util.spec_from_file_location("colab_gpu_server_test_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seed_reasoning_service(
    data_dir: Path,
    *,
    colab_gpu_url: str | None = "https://demo.trycloudflare.com",
    colab_qa_llm_enabled: bool = False,
) -> FinancialRAGService:
    svc = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=data_dir,
            colab_gpu_url=colab_gpu_url,
            colab_qa_llm_enabled=colab_qa_llm_enabled,
        )
    )
    doc = Document(
        id="dgw-h1-2026",
        source="BCTC_DGW_6T2026.pdf",
        ticker="DGW",
        year=2026,
        scope="consolidated",
        accounting_standard="tt99",
        pages=[
            PageContent(page=6, text="Bảng cân đối kế toán hợp nhất tại 30/06/2026"),
            PageContent(page=8, text="Báo cáo kết quả hoạt động kinh doanh hợp nhất 6T2026"),
            PageContent(page=28, text="Thuyết minh báo cáo tài chính hợp nhất"),
        ],
    )
    c_bs = Chunk(
        id="c-bs",
        document_id=doc.id,
        source=doc.source,
        page=6,
        ticker="DGW",
        year=2026,
        scope="consolidated",
        accounting_standard="tt99",
        note_ref="V.15",
        text=(
            "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT TẠI NGÀY 30/06/2026 (Đơn vị: tỷ đồng)\n"
            "Tài sản ngắn hạn (Mã 100): 6.300 | Đầu năm: 5.400\n"
            "Tổng cộng tài sản (Mã 280): 7.850 | Đầu năm: 6.900\n"
            "Nợ phải trả (Mã 300) - Thuyết minh V.15: 4.850 | Đầu năm: 4.200\n"
            "Nợ ngắn hạn (Mã 310): 4.200 | Đầu năm: 3.600\n"
            "Vốn chủ sở hữu (Mã 400): 3.000 | Đầu năm: 2.700"
        ),
        financial_rows=[
            {"metric": "Tài sản ngắn hạn", "metric_code": "100", "value": 6300.0},
            {"metric": "Tổng cộng tài sản", "metric_code": "280", "value": 7850.0},
            {"metric": "Nợ phải trả", "metric_code": "300", "value": 4850.0},
            {"metric": "Nợ ngắn hạn", "metric_code": "310", "value": 4200.0},
            {"metric": "Vốn chủ sở hữu", "metric_code": "400", "value": 3000.0},
        ],
    )
    c_inc = Chunk(
        id="c-inc",
        document_id=doc.id,
        source=doc.source,
        page=8,
        ticker="DGW",
        year=2026,
        scope="consolidated",
        accounting_standard="tt99",
        text=(
            "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT 6T2026 (Đơn vị: tỷ đồng)\n"
            "Doanh thu thuần về bán hàng và cung cấp dịch vụ (Mã 10): 11.250 | 6T2025: 9.800\n"
            "Lợi nhuận gộp (Mã 20): 900 | 6T2025: 760\n"
            "Lợi nhuận trước thuế (Mã 50): 235 | 6T2025: 205\n"
            "Chi phí lãi vay (Mã 23): 45 | 6T2025: 38\n"
            "Lợi nhuận sau thuế thu nhập doanh nghiệp (Mã 60): 188 | 6T2025: 164"
        ),
        financial_rows=[
            {"metric": "Doanh thu thuần", "metric_code": "10", "value": 11250.0},
            {"metric": "Lợi nhuận gộp", "metric_code": "20", "value": 900.0},
            {"metric": "Lợi nhuận trước thuế", "metric_code": "50", "value": 235.0},
            {"metric": "Chi phí lãi vay", "metric_code": "23", "value": 45.0},
            {"metric": "Lợi nhuận sau thuế", "metric_code": "60", "value": 188.0},
        ],
    )
    c_note = Chunk(
        id="c-note-v15",
        document_id=doc.id,
        source=doc.source,
        page=28,
        ticker="DGW",
        year=2026,
        scope="consolidated",
        accounting_standard="tt99",
        section="V.15",
        text=(
            "Thuyết minh V.15 - Vay và nợ thuê tài chính: "
            "Nợ phải trả cuối kỳ tăng thêm 650 tỷ đồng so với đầu năm chủ yếu do công ty "
            "giải ngân thêm các khoản vay ngắn hạn ngân hàng lãi suất ưu đãi để tài trợ "
            "hàng tồn kho thiết bị ICT phục vụ mùa cao điểm quý 3."
        ),
    )

    facts = [
        FinancialFact(
            id="f-100-end",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=6,
            ticker="DGW",
            metric="Tài sản ngắn hạn",
            metric_code="100",
            statement="balance",
            value=6300.0,
            raw_value="6.300",
            unit="tỷ đồng",
            period=2026,
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
        FinancialFact(
            id="f-280-end",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=6,
            ticker="DGW",
            metric="Tổng cộng tài sản",
            metric_code="280",
            statement="balance",
            value=7850.0,
            raw_value="7.850",
            unit="tỷ đồng",
            period=2026,
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
        FinancialFact(
            id="f-300-end",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=6,
            ticker="DGW",
            metric="Nợ phải trả",
            metric_code="300",
            statement="balance",
            value=4850.0,
            raw_value="4.850",
            unit="tỷ đồng",
            period=2026,
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
        FinancialFact(
            id="f-300-start",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=6,
            ticker="DGW",
            metric="Nợ phải trả",
            metric_code="300",
            statement="balance",
            value=4200.0,
            raw_value="4.200",
            unit="tỷ đồng",
            period=2025,
            period_label="2025-12-31",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
        FinancialFact(
            id="f-310-end",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=6,
            ticker="DGW",
            metric="Nợ ngắn hạn",
            metric_code="310",
            statement="balance",
            value=4200.0,
            raw_value="4.200",
            unit="tỷ đồng",
            period=2026,
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
        FinancialFact(
            id="f-400-end",
            document_id=doc.id,
            chunk_id=c_bs.id,
            source=doc.source,
            page=6,
            ticker="DGW",
            metric="Vốn chủ sở hữu",
            metric_code="400",
            statement="balance",
            value=3000.0,
            raw_value="3.000",
            unit="tỷ đồng",
            period=2026,
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
        FinancialFact(
            id="f-10-h1",
            document_id=doc.id,
            chunk_id=c_inc.id,
            source=doc.source,
            page=8,
            ticker="DGW",
            metric="Doanh thu thuần về bán hàng và cung cấp dịch vụ",
            metric_code="10",
            statement="income",
            value=11250.0,
            raw_value="11.250",
            unit="tỷ đồng",
            period=2026,
            period_label="2026-H1",
            period_kind="half_year",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
        FinancialFact(
            id="f-20-h1",
            document_id=doc.id,
            chunk_id=c_inc.id,
            source=doc.source,
            page=8,
            ticker="DGW",
            metric="Lợi nhuận gộp về bán hàng và cung cấp dịch vụ",
            metric_code="20",
            statement="income",
            value=900.0,
            raw_value="900",
            unit="tỷ đồng",
            period=2026,
            period_label="2026-H1",
            period_kind="half_year",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
        FinancialFact(
            id="f-50-h1",
            document_id=doc.id,
            chunk_id=c_inc.id,
            source=doc.source,
            page=8,
            ticker="DGW",
            metric="Tổng lợi nhuận kế toán trước thuế",
            metric_code="50",
            statement="income",
            value=235.0,
            raw_value="235",
            unit="tỷ đồng",
            period=2026,
            period_label="2026-H1",
            period_kind="half_year",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
        FinancialFact(
            id="f-23-h1",
            document_id=doc.id,
            chunk_id=c_inc.id,
            source=doc.source,
            page=8,
            ticker="DGW",
            metric="Trong đó: Chi phí lãi vay",
            metric_code="23",
            statement="income",
            value=45.0,
            raw_value="45",
            unit="tỷ đồng",
            period=2026,
            period_label="2026-H1",
            period_kind="half_year",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
        FinancialFact(
            id="f-60-h1",
            document_id=doc.id,
            chunk_id=c_inc.id,
            source=doc.source,
            page=8,
            ticker="DGW",
            metric="Lợi nhuận sau thuế thu nhập doanh nghiệp",
            metric_code="60",
            statement="income",
            value=188.0,
            raw_value="188",
            unit="tỷ đồng",
            period=2026,
            period_label="2026-H1",
            period_kind="half_year",
            scope="consolidated",
            quality="verified",
            confidence=0.98,
        ),
    ]

    svc.store.save_document(doc)
    svc.retriever.upsert([c_bs, c_inc, c_note])
    svc.store.save_facts(facts)
    svc.graph.add_document(doc, [c_bs, c_inc, c_note], facts)
    return svc


# ---------------------------------------------------------------------------
# 1. Inherit COLAB_QA_LLM_ENABLED when use_llm=None + explicit True/False override
# ---------------------------------------------------------------------------
def test_use_llm_default_inheritance_and_overrides_across_config_api_cli_and_ui(
    tmp_path, monkeypatch
):
    # Settings.llm_default_enabled matrix
    s_off = Settings(_env_file=None, data_dir=tmp_path / "s1")
    assert s_off.colab_qa_llm_enabled is False
    assert s_off.llm_default_enabled is False

    s_flag_only = Settings(
        _env_file=None, data_dir=tmp_path / "s2", colab_qa_llm_enabled=True, colab_gpu_url=None
    )
    assert s_flag_only.llm_default_enabled is False

    s_url_only = Settings(
        _env_file=None,
        data_dir=tmp_path / "s3",
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_qa_llm_enabled=False,
    )
    assert s_url_only.llm_default_enabled is False

    svc = _seed_reasoning_service(
        tmp_path / "s4",
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_qa_llm_enabled=True,
    )
    assert svc.settings.llm_default_enabled is True

    colab_calls: list[str] = []

    def _fake_post(_settings, path: str, _body: dict[str, Any]):
        colab_calls.append(path)
        if path == "/v1/qa/synthesize":
            return {
                "sufficient": True,
                "answer": "Nợ phải trả tăng thêm 650 tỷ đồng do bổ sung vay ngắn hạn tài trợ tồn kho ICT [1] [2].",
                "missing_info": [],
                "citations": [1, 2],
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "elapsed_seconds": 0.25,
            }
        return {}

    monkeypatch.setattr(colab_client, "_post_json", _fake_post)
    monkeypatch.setattr(api, "service", svc)

    with TestClient(api.app) as client:
        health = client.get("/health").json()
        assert health["llm_enabled"] is True
        assert health["llm_default_enabled"] is True

        # a) Omitted use_llm (None) -> inherits server llm_default_enabled=True
        r_default = client.post(
            "/ask",
            json={
                "question": "Tại sao nợ phải trả của DGW tăng so với đầu năm?",
                "document_id": "dgw-h1-2026",
            },
        ).json()
        assert r_default["mode"] == "llm"
        assert r_default["answer_status"] == "answered"
        assert "/v1/qa/synthesize" in colab_calls

        # b) Explicit use_llm=False -> overrides server default and never calls Colab
        colab_calls.clear()
        r_forced_off = client.post(
            "/ask",
            json={
                "question": "Tại sao nợ phải trả của DGW tăng so với đầu năm?",
                "document_id": "dgw-h1-2026",
                "use_llm": False,
            },
        ).json()
        assert r_forced_off["mode"] == "evidence"
        assert colab_calls == []

        # c) Server default False + explicit use_llm=True -> honors client True
        svc.settings.colab_qa_llm_enabled = False
        health_off = client.get("/health").json()
        assert health_off["llm_enabled"] is True
        assert health_off["llm_default_enabled"] is False

        colab_calls.clear()
        r_default_off = client.post(
            "/ask",
            json={
                "question": "Tại sao nợ phải trả của DGW tăng so với đầu năm?",
                "document_id": "dgw-h1-2026",
            },
        ).json()
        assert r_default_off["mode"] == "evidence"
        assert colab_calls == []

        r_forced_on = client.post(
            "/ask",
            json={
                "question": "Tại sao nợ phải trả của DGW tăng so với đầu năm?",
                "document_id": "dgw-h1-2026",
                "use_llm": True,
            },
        ).json()
        assert r_forced_on["mode"] == "llm"
        assert "/v1/qa/synthesize" in colab_calls

    # d) CLI --use-llm / --no-use-llm / omitted default None
    captured_use_llm: list[bool | None] = []

    class _DummyCLIService:
        def __init__(self, _settings):
            pass

        def ask(self, question, top_k=None, document_id=None, use_llm=None):
            captured_use_llm.append(use_llm)
            return svc.ask("Tổng tài sản DGW", document_id="dgw-h1-2026", use_llm=False)

    monkeypatch.setattr(cli, "FinancialRAGService", _DummyCLIService)
    runner = CliRunner()
    res_none = runner.invoke(cli.app, ["ask", "Tổng tài sản DGW"])
    res_true = runner.invoke(cli.app, ["ask", "Tổng tài sản DGW", "--use-llm"])
    res_false = runner.invoke(cli.app, ["ask", "Tổng tài sản DGW", "--no-use-llm"])
    assert res_none.exit_code == 0
    assert res_true.exit_code == 0
    assert res_false.exit_code == 0
    assert captured_use_llm == [None, True, False]

    # e) Web UI dashboard.js auto-ticks #useColab from llm_default_enabled & renders insufficient_data badge
    js_source = (
        Path(__file__).resolve().parents[1] / "src" / "financial_rag" / "dashboard.js"
    ).read_text(encoding="utf-8")
    assert "llm_default_enabled" in js_source
    assert "userToggledUseColab" in js_source
    assert "insufficient_data" in js_source


# ---------------------------------------------------------------------------
# 2. Missing period / scope / metric -> answer_status == "insufficient_data"
# ---------------------------------------------------------------------------
def test_missing_period_scope_or_metric_returns_insufficient_data_with_specific_reason(
    tmp_path, monkeypatch
):
    svc = _seed_reasoning_service(
        tmp_path / "insuff",
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_qa_llm_enabled=True,
    )

    # Pre-checks must stop BEFORE calling remote Colab GPU!
    monkeypatch.setattr(
        colab_client,
        "_post_json",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Colab LLM must not be called when pre-check detects missing period/scope")
        ),
    )

    # 2a. Missing year (2021 not in 2025/2026 report)
    r_year = svc.ask(
        "Phân tích xu hướng doanh thu thuần năm 2021 của DGW?",
        document_id="dgw-h1-2026",
    )
    assert r_year.answer_status == "insufficient_data"
    assert "2021" in r_year.answer
    assert "2026" in r_year.answer

    # 2b. Missing sub-year period (Q4/2026 not in H1/2026 report)
    r_q4 = svc.ask(
        "Doanh thu thuần quý 4/2026 của DGW là bao nhiêu?",
        document_id="dgw-h1-2026",
    )
    assert r_q4.answer_status == "insufficient_data"
    assert "2026-H1" in r_q4.answer or "2026-06-30" in r_q4.answer

    # 2c. Missing report scope ("báo cáo riêng" asked on consolidated-only report)
    r_scope = svc.ask(
        "Đánh giá nợ phải trả trên báo cáo riêng 6T2026 của DGW?",
        document_id="dgw-h1-2026",
    )
    assert r_scope.answer_status == "insufficient_data"
    assert r_scope.reason_code == "scope_not_in_document"
    assert "riêng" in r_scope.answer.lower()
    assert "hợp nhất" in r_scope.answer.lower()

    # 2d. Completely absent metric/topic with low retrieval relevance
    r_topic = svc.ask(
        "Chi phí phóng vệ tinh lượng tử không gian của công ty là bao nhiêu?",
        document_id="dgw-h1-2026",
    )
    assert r_topic.answer_status == "insufficient_data"
    assert r_topic.reason_code in {"low_retrieval_confidence", "no_matching_evidence"}

    # 2e. Synthesize contract returns {"sufficient": false, "missing_info": [...]}
    monkeypatch.setattr(
        colab_client,
        "_post_json",
        lambda _s, path, _b: (
            {
                "sufficient": False,
                "answer": "",
                "missing_info": [
                    "Thuyết minh phân bổ doanh thu thuần theo từng thị trường xuất khẩu 6T2026"
                ],
                "citations": [],
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "elapsed_seconds": 0.2,
            }
            if path == "/v1/qa/synthesize"
            else {}
        ),
    )
    r_synth_insuff = svc.ask(
        "Phân tích tỷ trọng doanh thu thuần từ thị trường xuất khẩu 6T2026?",
        document_id="dgw-h1-2026",
    )
    assert r_synth_insuff.answer_status == "insufficient_data"
    assert r_synth_insuff.reason_code == "colab_insufficient_data"
    assert "thị trường xuất khẩu" in r_synth_insuff.answer


# ---------------------------------------------------------------------------
# 3. Multi-step calculation missing 1 component -> insufficient_data (no hallucinated math)
#    + >25 facts catalog passed to plan_formula + MED-05 raw_decode + direct intent payload
# ---------------------------------------------------------------------------
def test_multistep_formula_missing_component_returns_insufficient_data_and_sends_full_catalog(
    tmp_path, monkeypatch
):
    svc = _seed_reasoning_service(
        tmp_path / "formula_insuff",
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_qa_llm_enabled=True,
    )

    # Add 30 extra verified main-statement facts (total > 40 facts > old 25 cap)
    c_bs = next(c for c in svc.retriever.chunks if c.id == "c-bs")
    extra_facts: list[FinancialFact] = []
    extra_lines: list[str] = []
    for idx in range(1, 31):
        code = f"1{idx:02d}"
        val = float(idx * 10)
        extra_lines.append(f"Khoản mục chi tiết {code}: {int(val)}")
        extra_facts.append(
            FinancialFact(
                id=f"f-extra-{code}",
                document_id="dgw-h1-2026",
                chunk_id=c_bs.id,
                source=c_bs.source,
                page=c_bs.page,
                ticker="DGW",
                metric=f"Khoản mục tài sản chi tiết {code}",
                metric_code=code,
                statement="balance",
                value=val,
                raw_value=str(int(val)),
                unit="tỷ đồng",
                period=2026,
                period_label="2026-06-30",
                period_kind="instant",
                scope="consolidated",
                quality="verified",
            confidence=0.98,
            )
        )
    existing_facts = svc.graph.get_facts("dgw-h1-2026")
    c_bs.text = c_bs.text + "\n" + "\n".join(extra_lines)
    doc_chunks = [c for c in svc.retriever.chunks if c.document_id == "dgw-h1-2026"]
    svc.retriever.upsert(doc_chunks)
    all_facts = [*existing_facts, *extra_facts]
    svc.store.save_facts(all_facts)
    doc_refresh = Document(
        id="dgw-h1-2026",
        source=c_bs.source,
        ticker="DGW",
        year=2026,
        scope="consolidated",
        accounting_standard="tt99",
        pages=[],
    )
    svc.graph.add_document(
        doc_refresh,
        [c for c in svc.retriever.chunks if c.document_id == "dgw-h1-2026"],
        all_facts,
    )

    sent_candidates: list[dict[str, Any]] = []

    def _mock_planner(_s, path: str, body: dict[str, Any]):
        if path == "/v1/qa/parse_intent":
            return {"statement": None, "metric_code": None}
        if path == "/v1/qa/plan_formula":
            sent_candidates.extend(body.get("facts") or [])
            return {
                "sufficient": False,
                "formula": None,
                "result_unit": "tỷ đồng",
                "used_fact_ids": ["f-50-h1", "f-23-h1"],
                "missing_info": ["Chi phí khấu hao tài sản cố định kỳ 6T2026"],
                "explanation": "Có LNTT và chi phí lãi vay nhưng thiếu chi phí khấu hao TSCĐ để tính EBITDA.",
            }
        raise AssertionError(f"Should not call {path} when formula planner reports missing component")

    monkeypatch.setattr(colab_client, "_post_json", _mock_planner)

    resp = svc.ask(
        "Tính EBITDA 6T2026 của DGW (LNTT + Chi phí lãi vay + Khấu hao TSCĐ)?",
        document_id="dgw-h1-2026",
    )
    assert len(sent_candidates) >= 40  # No rigid 25-fact cutoff!
    assert resp.answer_status == "insufficient_data"
    assert resp.reason_code == "missing_formula_components"
    assert "Chi phí khấu hao tài sản cố định" in resp.answer

    # Verify MED-05 safe raw_decode in scripts/colab_gpu_server.py handles multiple/trailing {...} blocks
    server_mod = _load_colab_server_module()
    noisy_raw = (
        'Kết quả JSON:\n```json\n{"sufficient": false, "formula": null, '
        '"missing_info": ["Khấu hao TSCĐ"]}\n```\nGhi chú phụ: {"debug": 123}'
    )
    parsed_obj = server_mod._extract_first_json_object(noisy_raw)
    assert parsed_obj == {
        "sufficient": False,
        "formula": None,
        "missing_info": ["Khấu hao TSCĐ"],
    }

    # Verify answers.py:answer_from_intent_payload handles ISO date & ratio directly without synthetic_q
    direct_iso = answer_from_intent_payload(
        svc,
        "dgw-h1-2026",
        {
            "statement": "balance",
            "metric_code": "300",
            "operation": "lookup",
            "periods": ["2026-06-30"],
            "scope": "consolidated",
        },
    )
    assert direct_iso is not None and direct_iso.mode == "structured"
    assert "4.850 tỷ đồng" in direct_iso.answer

    direct_ratio = answer_from_intent_payload(
        svc,
        "dgw-h1-2026",
        {
            "statement": "balance",
            "metric_code": "300",
            "denominator_statement": "balance",
            "denominator_metric_code": "400",
            "operation": "ratio",
            "result_unit": "lần",
            "periods": ["2026-06-30"],
            "scope": "consolidated",
        },
    )
    assert direct_ratio is not None and direct_ratio.mode == "calculation"
    assert "1,62 lần" in direct_ratio.answer


# ---------------------------------------------------------------------------
# 4. Compute-then-Synthesize + persisted note_ref (HIGH-01) + currency unit rescaling (CRIT-01)
# ---------------------------------------------------------------------------
def test_compute_then_synthesize_with_persisted_note_ref_and_currency_unit_rescaling(
    tmp_path, monkeypatch
):
    # CRIT-01: evaluate_formula preserves currency dimension, rescales to target currency unit, rejects "%"
    f_a = FinancialFact(
        id="fa",
        document_id="d",
        chunk_id="c",
        source="s.pdf",
        page=1,
        metric="Tài sản ngắn hạn",
        statement="balance",
        value=4500.0,
        raw_value="4.500",
        unit="triệu đồng",
        period=2026,
        period_label="2026-06-30",
        period_kind="instant",
        scope="consolidated",
        quality="verified",
        confidence=0.98,
    )
    f_b = FinancialFact(
        id="fb",
        document_id="d",
        chunk_id="c",
        source="s.pdf",
        page=1,
        metric="Nợ ngắn hạn",
        statement="balance",
        value=3000.0,
        raw_value="3.000",
        unit="triệu đồng",
        period=2026,
        period_label="2026-06-30",
        period_kind="instant",
        scope="consolidated",
        quality="verified",
        confidence=0.98,
    )
    res_currency = evaluate_formula(
        "fa - fb", {"fa": f_a, "fb": f_b}, result_unit="tỷ đồng"
    )
    assert Decimal(res_currency["value"]) == Decimal("1.5")
    assert res_currency["unit"] == "tỷ đồng"
    with pytest.raises(ValueError):
        evaluate_formula("fa - fb", {"fa": f_a, "fb": f_b}, result_unit="%")

    # HIGH-01: Verify PostgreSQL schema/methods include note_ref AND SQLite persists/reloads note_ref
    pg_source = inspect.getsource(FinancialPostgresStore)
    assert "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS note_ref TEXT" in pg_source
    assert "note_ref" in inspect.getsource(FinancialPostgresStore.save_chunks)
    assert "note_ref" in inspect.getsource(FinancialPostgresStore.load_chunks)
    db_dir = tmp_path / "persisted_rag"
    seeded = _seed_reasoning_service(
        db_dir,
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_qa_llm_enabled=True,
    )
    sqlite_path = seeded.settings.index_dir / "financial.db"
    seeded.store.close()

    reloaded_store = FinancialSQLiteStore(sqlite_path)
    reloaded_chunks = reloaded_store.load_chunks("dgw-h1-2026")
    reloaded_bs = next(c for c in reloaded_chunks if c.id == "c-bs")
    assert reloaded_bs.note_ref == "V.15"
    reloaded_store.close()

    # Boot a brand-new FinancialRAGService from disk (rebuilding graph edges from SQLite chunks)
    svc = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=db_dir,
            colab_gpu_url="https://demo.trycloudflare.com",
            colab_qa_llm_enabled=True,
        )
    )
    # Rebuild graph strictly from SQLite chunks + facts to verify persisted note_ref -> EXPLAINED_BY
    svc.graph = KnowledgeGraph(svc.settings.index_dir / "rebuilt_graph.json")
    doc_row = svc.store.list_documents()[0]
    doc_reloaded = Document(
        id=doc_row["id"],
        source=doc_row["source"],
        ticker=doc_row["ticker"],
        year=doc_row["year"],
        scope=doc_row["scope"],
        accounting_standard=doc_row["accounting_standard"],
        pages=[],
    )
    svc.graph.add_document(
        doc_reloaded,
        svc.store.load_chunks("dgw-h1-2026"),
        svc.store.load_facts("dgw-h1-2026"),
    )
    svc.retriever.graph = svc.graph

    captured_evidence_texts: list[str] = []

    def _mock_synthesize(_s, path: str, body: dict[str, Any]):
        if path == "/v1/qa/synthesize":
            ev_txt = body["evidence"]
            captured_evidence_texts.append(ev_txt)
            # Find the 1-based citation index of Balance Sheet and Note V.15 in evidence_text
            bs_idx = 1
            note_idx = 2
            for block in ev_txt.split("\n\n"):
                if block.startswith("[") and "Thuyết minh V.15 - Vay và nợ thuê tài chính" in block:
                    note_idx = int(block.split("]", 1)[0][1:])
                elif block.startswith("[") and "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT" in block:
                    bs_idx = int(block.split("]", 1)[0][1:])
            return {
                "sufficient": True,
                "answer": (
                    f"Đòn bẩy tài chính của DGW tại 30/06/2026 ở mức trung bình khá nhưng vẫn trong ngưỡng "
                    f"kiểm soát nhờ khả năng thanh toán hiện hành đạt 1,50 lần [{bs_idx}].\n"
                    f"- Hệ số Nợ phải trả / Vốn chủ sở hữu đạt 1,62 lần (tương đương 161,67%), với Nợ phải trả "
                    f"4.850 tỷ đồng trên VCSH 3.000 tỷ đồng [{bs_idx}].\n"
                    f"- Nợ phải trả tăng thêm 650 tỷ đồng (+15,48%) so với đầu năm chủ yếu do bổ sung vay ngắn hạn "
                    f"ngân hàng tài trợ hàng tồn kho ICT mùa cao điểm theo Thuyết minh V.15 [{bs_idx}] [{note_idx}]."
                ),
                "missing_info": [],
                "citations": [bs_idx, note_idx],
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "elapsed_seconds": 0.32,
            }
        return {}

    monkeypatch.setattr(colab_client, "_post_json", _mock_synthesize)

    resp = svc.ask(
        "Đánh giá hệ số nợ trên VCSH của DGW tại 30/06/2026 có an toàn không và nguyên nhân nợ biến động?",
        document_id="dgw-h1-2026",
    )
    assert resp.answer_status == "answered"
    assert resp.mode == "llm"
    assert resp.reason_code == "colab_compute_then_synthesize"
    assert "1,62 lần" in resp.answer
    assert "650 tỷ đồng" in resp.answer
    assert not resp.warnings  # Passed validate_output cleanly without fallback!
    assert captured_evidence_texts
    sent_ev = captured_evidence_texts[0]
    assert "[DỮ LIỆU & KẾT QUẢ TÍNH TOÁN DECIMAL ĐÃ XÁC MINH CỤC BỘ]" in sent_ev
    assert "1,62 lần" in sent_ev
    assert "Thuyết minh V.15 - Vay và nợ thuê tài chính" in sent_ev


# ---------------------------------------------------------------------------
# 5. Sign-flip protection (-500 vs 500) & uncited paragraph rejection in validate_output (MED-03)
# ---------------------------------------------------------------------------
def test_validate_output_blocks_sign_flip_and_uncited_paragraph_inheritance():
    ev_neg = [
        Evidence(
            chunk_id="c-neg",
            document_id="d1",
            source="bctc.pdf",
            page=5,
            text="Lợi nhuận sau thuế thu nhập doanh nghiệp quý 1/2026: (500) tỷ đồng.",
            score=1.0,
        )
    ]
    # Evidence is -500 tỷ đồng, LLM hallucinates +500 tỷ đồng -> MUST reject!
    err_neg_to_pos = colab_client.validate_output(
        "Lợi nhuận sau thuế quý 1/2026 đạt 500 tỷ đồng [1].",
        ev_neg,
        "LNST quý 1/2026 là bao nhiêu?",
    )
    assert err_neg_to_pos is not None
    assert "không đối chiếu được" in err_neg_to_pos

    # Evidence is -500 tỷ đồng, LLM faithfully states -500 tỷ đồng -> MUST pass!
    ok_neg = colab_client.validate_output(
        "Lợi nhuận sau thuế quý 1/2026 là -500 tỷ đồng [1].",
        ev_neg,
        "LNST quý 1/2026 là bao nhiêu?",
    )
    assert ok_neg is None

    # Evidence & computed_numbers have +500, LLM flips sign to -500 -> MUST reject!
    ev_pos = [
        Evidence(
            chunk_id="c-pos",
            document_id="d1",
            source="bctc.pdf",
            page=5,
            text="Lợi nhuận sau thuế thu nhập doanh nghiệp quý 1/2026: 500 tỷ đồng.",
            score=1.0,
        )
    ]
    err_pos_to_neg = colab_client.validate_output(
        "Lợi nhuận sau thuế quý 1/2026 là -500 tỷ đồng [1].",
        ev_pos,
        "LNST quý 1/2026 là bao nhiêu?",
        computed_numbers={"500", "500000000000"},
    )
    assert err_pos_to_neg is not None
    assert "không đối chiếu được" in err_pos_to_neg

    # Multi-paragraph output where paragraph 2 states a number without [1] -> MUST NOT inherit [1] from paragraph 1!
    err_uncited_para = colab_client.validate_output(
        "Doanh thu thuần được ghi nhận theo chuẩn mực kế toán [1].\n\n"
        "Lợi nhuận sau thuế quý 1/2026 đạt 500 tỷ đồng.",
        ev_pos,
        "Kết quả kinh doanh quý 1/2026?",
    )
    assert err_uncited_para is not None
    assert "thiếu trích dẫn" in err_uncited_para
