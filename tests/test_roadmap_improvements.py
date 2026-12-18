import importlib.util
import json
from pathlib import Path

from fastapi.testclient import TestClient

from financial_rag import api as api_mod
from financial_rag.config import Settings
from financial_rag.financial_tables import extract_statement
from financial_rag.jobs import JobStore
from financial_rag.models import Chunk, Document, FinancialFact, PageContent
from financial_rag.service import FinancialRAGService
from financial_rag.table_facts import parse_table_number


def test_parse_table_number_rejects_merged_line_code():
    assert parse_table_number("11 42.070.217.869") is None
    assert parse_table_number("111 42.070.617.869") is None
    assert parse_table_number("100 229.703.903.292") is None
    assert parse_table_number("42 070 217 869") == 42070217869.0
    assert parse_table_number("42.070.217.869") == 42070217869.0
    assert parse_table_number("(1.250.000)") == -1250000.0


def test_extract_statement_so_dau_nam_and_colab_right_aligned_col():
    page = PageContent(
        page=7,
        text=(
            "BÁO CÁO TÌNH HÌNH TÀI CHÍNH HỢP NHẤT GIỮA NIÊN ĐỘ\n"
            "Tại ngày 30 tháng 06 năm 2026\n"
            "Đơn vị tính: VND"
        ),
        width=600.0,
        height=800.0,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        words=[
            [283, 140, 317, 155, "Mã số", 0, 0, 0],
            [372, 140, 422, 155, "Số cuối kỳ", 0, 0, 1],
            [468, 138, 526, 153, "Số đầu năm", 0, 0, 2],
            [60, 180, 180, 195, "A. TÀI SẢN NGẮN HẠN", 0, 1, 0],
            [291, 180, 311, 195, "100", 0, 1, 1],
            [362, 180, 439, 194, "229.703.903.292", 0, 1, 2],
            [448, 180, 550, 194, "270.865.841.795", 0, 1, 3],
        ],
    )
    doc = Document(id="tdn-bs", source="tdn.pdf", pages=[page], scope="consolidated", year=2026)
    chunks, _ = extract_statement(page, doc)
    assert len(chunks) == 1
    rows = chunks[0].financial_rows
    assert len(rows) == 2
    by_period = {r["period_label"]: r["value"] for r in rows}
    assert by_period == {"2026-06-30": 229703903292, "2025-12-31": 270865841795}


def test_extract_statement_cashflow_interim_and_4col_income():
    cf_page = PageContent(
        page=10,
        text=(
            "BÁO CÁO LƯU CHUYỂN TIỀN TỆ HỢP NHẤT GIỮA NIÊN ĐỘ\n"
            "Kỳ kế toán từ ngày 01/01/2026 đến ngày 30/06/2026\n"
            "Đơn vị tính: VND"
        ),
        width=800.0,
        height=600.0,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        words=[
            [380, 120, 410, 135, "Mã số", 0, 0, 0],
            [560, 120, 610, 135, "Năm nay", 0, 0, 1],
            [680, 120, 735, 135, "Năm trước", 0, 0, 2],
            [60, 160, 260, 175, "Lưu chuyển tiền thuần từ HĐKD", 0, 1, 0],
            [388, 160, 405, 175, "20", 0, 1, 1],
            [545, 160, 625, 175, "12.000.000.000", 0, 1, 2],
            [665, 160, 748, 175, "(3.000.000.000)", 0, 1, 3],
        ],
    )
    doc_cf = Document(id="tdn-cf", source="tdn.pdf", pages=[cf_page], scope="consolidated", year=2026)
    cf_chunks, _ = extract_statement(cf_page, doc_cf)
    assert len(cf_chunks) == 1
    assert {r["period_label"]: r["value"] for r in cf_chunks[0].financial_rows} == {
        "2026-H1": 12000000000,
        "2025-H1": -3000000000,
    }

    is_page = PageContent(
        page=9,
        text=(
            "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT GIỮA NIÊN ĐỘ\n"
            "Kỳ kế toán từ ngày 01/01/2026 đến ngày 30/06/2026\n"
            "Đơn vị tính: VND"
        ),
        width=829.0,
        height=604.0,
        extraction_method="ocr",
        ocr_engine="colab_gpu",
        words=[
            [389, 122, 410, 136, "Mã số", 0, 0, 0],
            [504, 118, 534, 130, "Quý 2", 0, 0, 1],
            [599, 117, 736, 130, "Lũy kế từ đầu năm đến cuối quý này", 0, 0, 2],
            [463, 136, 500, 148, "Năm nay", 0, 1, 0],
            [532, 135, 576, 147, "Năm trước", 0, 1, 1],
            [612, 134, 649, 146, "Năm nay", 0, 1, 2],
            [685, 133, 729, 145, "Năm trước", 0, 1, 3],
            [64, 162, 226, 174, "Doanh thu thuần", 0, 2, 0],
            [392, 161, 404, 173, "10", 0, 2, 1],
            [455, 159, 516, 173, "100.000.000", 0, 2, 2],
            [527, 160, 588, 174, "90.000.000", 0, 2, 3],
            [610, 159, 670, 173, "210.000.000", 0, 2, 4],
            [685, 159, 745, 173, "180.000.000", 0, 2, 5],
        ],
    )
    doc_is = Document(id="tdn-is", source="tdn.pdf", pages=[is_page], scope="consolidated", year=2026)
    is_chunks, _ = extract_statement(is_page, doc_is)
    assert len(is_chunks) == 1
    assert {r["period_label"]: r["value"] for r in is_chunks[0].financial_rows} == {
        "2026-Q2": 100000000,
        "2025-Q2": 90000000,
        "2026-H1": 210000000,
        "2025-H1": 180000000,
    }


def test_benchmark_real_reports_module_on_synthetic_dir(tmp_path: Path):
    spec = importlib.util.spec_from_file_location(
        "benchmark_real_reports",
        Path(__file__).resolve().parents[1] / "scripts" / "benchmark_real_reports.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    data_dir = tmp_path / "data"
    (data_dir / "processed" / "reports").mkdir(parents=True)
    (data_dir / "processed" / "tables").mkdir(parents=True)
    (data_dir / "processed" / "ocr" / "abc123-sig").mkdir(parents=True)

    (data_dir / "processed" / "reports" / "doc1.json").write_text(
        json.dumps(
            {
                "id": "doc1",
                "source": str(tmp_path / "abc123.pdf"),
                "ticker": "TDN",
                "name": "tdn.pdf",
                "accounting_standard": "tt99",
                "pages": 1,
                "statement_rows": 0,
                "checks": [],
            }
        ),
        encoding="utf-8",
    )
    (data_dir / "processed" / "tables" / "doc1.json").write_text(
        json.dumps(
            {
                "document_id": "doc1",
                "tables": [
                    {
                        "engine": "slanet_plus",
                        "rows": [
                            {"metric": "", "cells": ["", "100", "11 42.070.217.869"]},
                            {"metric": "Tiền", "cells": ["Tiền", "110", "50.000"]},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    page = PageContent(
        page=1,
        text="BÁO CÁO TÌNH HÌNH TÀI CHÍNH\nTại ngày 30/06/2026\nĐơn vị tính: VND",
        width=600.0,
        height=800.0,
        words=[
            [283, 140, 317, 155, "Mã số", 0, 0, 0],
            [372, 140, 422, 155, "Số cuối kỳ", 0, 0, 1],
            [468, 138, 526, 153, "Số đầu năm", 0, 0, 2],
            [60, 180, 180, 195, "Tài sản ngắn hạn", 0, 1, 0],
            [291, 180, 311, 195, "100", 0, 1, 1],
            [362, 180, 439, 194, "200.000.000", 0, 1, 2],
            [448, 180, 550, 194, "150.000.000", 0, 1, 3],
        ],
    )
    (data_dir / "processed" / "ocr" / "abc123-sig" / "1.json").write_text(
        page.model_dump_json(), encoding="utf-8"
    )

    res = mod.run_benchmark(data_dir, reprocess_cache=True)
    assert res["summary"]["report_count"] == 1
    rep = res["reports"][0]
    assert rep["suspicious_merged_cells"] == 1
    assert rep["empty_metric_ratio"] == 0.5
    assert rep["after_statement_rows"] == 1


def _seed_report(
    service: FinancialRAGService,
    *,
    doc_id: str,
    ticker: str,
    year: int,
    std: str,
    statement: str,
    code: str,
    metric_name: str,
    value: float,
    period_label: str,
):
    chunk_id = f"chk-{doc_id}"
    doc = Document(
        id=doc_id,
        source=f"{doc_id}.pdf",
        name=f"{ticker} {year}",
        ticker=ticker,
        year=year,
        scope="consolidated",
        accounting_standard=std,
        pages=[PageContent(page=1, text=f"{metric_name}: {value} VND")],
    )
    chunk = Chunk(
        id=chunk_id,
        document_id=doc_id,
        source=doc.source,
        page=1,
        text=f"{metric_name} ({period_label}): {value} VND",
        ticker=ticker,
        year=year,
        scope="consolidated",
        accounting_standard=std,
        bbox=[50.0, 100.0, 500.0, 120.0],
    )
    fact = FinancialFact(
        id=f"fact-{doc_id}",
        document_id=doc_id,
        chunk_id=chunk_id,
        source=doc.source,
        ticker=ticker,
        page=1,
        metric=metric_name,
        metric_code=code,
        statement=statement,
        value=value,
        raw_value=str(int(value)),
        unit="VND",
        period=year,
        period_label=period_label,
        period_kind="instant" if statement == "balance" else "year",
        scope="consolidated",
        confidence=0.95,
        quality="verified",
        accounting_standard=std,
    )
    service.store.save_document(doc, metadata={"id": doc_id, "accounting_standard": std})
    service.retriever.upsert([chunk])
    service.store.save_facts([fact])
    service.graph.add_document(doc, [chunk], [fact])


def test_multi_document_comparison_and_timeseries_and_abstention(tmp_path: Path, monkeypatch):
    svc = FinancialRAGService(Settings(_env_file=None, data_dir=tmp_path / "data"))
    # Cross-standard: VNM uses TT99 (balance 280), FPT uses TT200 (balance 270)
    _seed_report(
        svc,
        doc_id="vnm-2026",
        ticker="VNM",
        year=2026,
        std="tt99",
        statement="balance",
        code="280",
        metric_name="Tổng tài sản",
        value=50_000_000_000,
        period_label="2026-12-31",
    )
    _seed_report(
        svc,
        doc_id="fpt-2025",
        ticker="FPT",
        year=2025,
        std="tt200",
        statement="balance",
        code="270",
        metric_name="Tổng cộng tài sản",
        value=40_000_000_000,
        period_label="2025-12-31",
    )
    # Time series for VNM across 2024, 2025, 2026 (income 10)
    _seed_report(
        svc,
        doc_id="vnm-2024-is",
        ticker="VNM",
        year=2024,
        std="tt200",
        statement="income",
        code="10",
        metric_name="Doanh thu thuần",
        value=100_000_000_000,
        period_label="2024",
    )
    _seed_report(
        svc,
        doc_id="vnm-2025-is",
        ticker="VNM",
        year=2025,
        std="tt200",
        statement="income",
        code="10",
        metric_name="Doanh thu thuần",
        value=110_000_000_000,
        period_label="2025",
    )
    _seed_report(
        svc,
        doc_id="vnm-2026-is",
        ticker="VNM",
        year=2026,
        std="tt99",
        statement="income",
        code="10",
        metric_name="Doanh thu thuần",
        value=132_000_000_000,
        period_label="2026",
    )

    # 1. Ambiguous query without tickers MUST still require document selection
    ambiguous = svc.ask("Doanh thu thuần")
    assert ambiguous.answer_status == "needs_clarification"
    assert ambiguous.reason_code == "document_required"

    # 2. Cross-company & cross-standard comparison via explicit document_ids and via ticker mention
    cmp_res = svc.ask(
        "So sánh tổng tài sản của VNM và FPT",
        document_ids=["vnm-2026", "fpt-2025"],
    )
    assert cmp_res.answer_status == "answered"
    assert cmp_res.mode == "calculation"
    assert "VNM" in cmp_res.answer and "FPT" in cmp_res.answer
    assert len(cmp_res.evidence) == 2

    # 3. Time series via natural question
    ts_res = svc.ask("Doanh thu thuần VNM qua các năm")
    assert ts_res.answer_status == "answered"
    assert ts_res.reason_code == "supported_time_series"
    assert "2024" in ts_res.answer and "2025" in ts_res.answer and "2026" in ts_res.answer
    assert "32,00%" in ts_res.answer

    # 4. GET /timeseries & POST /ask via FastAPI TestClient
    monkeypatch.setattr(api_mod, "service", svc)
    client = TestClient(api_mod.app)
    r_ts = client.get(
        "/timeseries",
        params={"ticker": "VNM", "statement": "income", "metric_code": "10"},
    )
    assert r_ts.status_code == 200
    ts_data = r_ts.json()
    assert [p["period_label"] for p in ts_data["points"]] == ["2024", "2025", "2026"]
    assert [g["growth_percent"] for g in ts_data["growth_steps"]] == ["10.00", "20.00"]

    r_ask = client.post(
        "/ask",
        json={
            "question": "So sánh tổng tài sản",
            "document_ids": ["vnm-2026", "fpt-2025"],
        },
    )
    assert r_ask.status_code == 200
    assert r_ask.json()["answer_status"] == "answered"


def test_optional_auth_metrics_and_job_retry(tmp_path: Path, monkeypatch):
    cfg = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        api_auth_token="super-secret-token",
    )
    svc = FinancialRAGService(cfg)
    job_store = JobStore(cfg.data_dir / "processed" / "jobs.json", store=svc.store)

    monkeypatch.setattr(api_mod, "service", svc)
    monkeypatch.setattr(api_mod, "jobs", job_store)

    client = TestClient(api_mod.app)

    # Health remains public and includes X-Process-Time-Ms header
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert "X-Process-Time-Ms" in health_resp.headers

    # Protected routes reject missing/invalid token
    assert client.get("/documents").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401

    # Valid Bearer token succeeds
    headers = {"Authorization": "Bearer super-secret-token"}
    assert client.get("/documents", headers=headers).status_code == 200

    metrics_resp = client.get("/metrics", headers=headers)
    assert metrics_resp.status_code == 200
    mdata = metrics_resp.json()
    assert mdata["total_requests"] >= 3
    assert "GET /health" in mdata["routes"]

    # Job retry on interrupted job with persistent upload file
    upload_file = cfg.data_dir / "uploads" / "sample.txt"
    upload_file.parent.mkdir(parents=True, exist_ok=True)
    upload_file.write_text("Doanh thu thuần năm 2025 đạt 250 tỷ đồng.", encoding="utf-8")

    old_job_id = job_store.create(
        "sample.txt",
        metadata={
            "source_path": str(upload_file),
            "ticker": "XYZ",
            "year": 2025,
            "name": "sample.txt",
        },
    )
    job_store.update(old_job_id, status="interrupted", error="Restarted")

    retry_resp = client.post(f"/jobs/{old_job_id}/retry", headers=headers)
    assert retry_resp.status_code == 200
    new_job_id = retry_resp.json()["job_id"]
    assert new_job_id != old_job_id
    assert retry_resp.json()["retried_from"] == old_job_id
    # Wait for background executor to finish
    api_mod.executor.submit(lambda: None).result(timeout=5)
    retried_job = job_store.get(new_job_id)
    assert retried_job is not None
    assert retried_job["status"] == "complete"
    assert upload_file.is_file()
