import io
import json

import pytest
from fastapi.testclient import TestClient

from financial_rag import api
from financial_rag.analytics import summarize
from financial_rag.colab_client import ColabGPUError, probe, synthesize
from financial_rag.config import Settings
from financial_rag.jobs import JobStore
from financial_rag.models import FinancialFact
from financial_rag.service import FinancialRAGService
from financial_rag.storage import atomic_json


def fact(year, value, code="10", quality="consistent"):
    return FinancialFact(
        id=f"{year}-{code}",
        metric="Revenue" if code == "10" else "Profit",
        value=value,
        raw_value=str(value),
        unit="VND",
        period=year,
        chunk_id="row",
        source="report.pdf",
        page=10,
        confidence=0.7,
        document_id="a",
        period_label=f"{year}-Q1",
        period_kind="quarter",
        scope="separate",
        metric_code=code,
        statement="income",
        quality=quality,
    ).model_dump()


def test_summary_growth_ratios_and_sources():
    result = summarize(
        [fact(2026, 120), fact(2025, 100), fact(2026, 24, "60")], [{"status": "pass"}]
    )
    assert result["cards"][0]["comparison"]["value"] == "20.0"
    assert result["ratios"][0]["value"] == "20.0"
    assert result["ratios"][0]["fact_ids"] == ["2026-60", "2026-10"]
    assert result["checks"] == {"pass": 1}


@pytest.mark.parametrize(
    "values",
    [
        [fact(2026, 120, quality="needs_review")],
        [fact(2026, 120), fact(2026, 121)],
    ],
)
def test_summary_does_not_select_unreliable_value(values):
    result = summarize(values, [])
    assert result["cards"][0]["value"] is None
    assert result["cards"][0]["warning"]


def test_negative_baseline_not_growth():
    result = summarize([fact(2026, 120), fact(2025, -100)], [])
    assert result["cards"][0]["comparison"] is None


def test_atomic_failed_serialization_preserves_file(tmp_path):
    target = tmp_path / "state.json"
    atomic_json(target, {"valid": 1})
    with pytest.raises(ValueError):
        atomic_json(target, {"value": float("nan")})
    assert json.loads(target.read_text()) == {"valid": 1}
    assert not list(tmp_path.glob("*.tmp"))


def test_jobs_survive_restart_and_interruption(tmp_path):
    path = tmp_path / "jobs.json"
    store = JobStore(path)
    complete = store.create("a.pdf")
    store.update(complete, status="complete", result={"pages": 1})
    interrupted = store.create("b.pdf")
    store.update(interrupted, status="running", completed_pages=5)
    restored = JobStore(path)
    assert restored.get(complete)["status"] == "complete"
    assert restored.get(interrupted)["status"] == "interrupted"
    assert restored.get(interrupted)["completed_pages"] == 5
    assert restored.get(interrupted)["error"]


def test_job_queue_is_bounded(tmp_path):
    store = JobStore(tmp_path / "jobs.json")
    for _ in range(8):
        store.create("a.pdf")
    with pytest.raises(ValueError, match="8"):
        store.create("b.pdf")


def test_colab_probe_and_busy_guard(monkeypatch):
    from financial_rag import colab_client

    monkeypatch.setattr(
        colab_client,
        "urlopen",
        lambda *a, **k: io.BytesIO(
            json.dumps({"status": "ok", "gpu": {"name": "Tesla T4"}}).encode()
        ),
    )
    res = probe(Settings(colab_gpu_url="https://demo.trycloudflare.com"))
    assert res["ready"]
    assert res["gpu"]["name"] == "Tesla T4"
    colab_client._generation_lock.acquire()
    try:
        with pytest.raises(ColabGPUError, match="đang xử lý"):
            synthesize(
                Settings(
                    colab_gpu_url="https://demo.trycloudflare.com",
                    colab_lock_timeout=0.05,
                ),
                "Question",
                "[1] Evidence",
            )
    finally:
        colab_client._generation_lock.release()


@pytest.fixture
def client(tmp_path, monkeypatch):
    service = FinancialRAGService(Settings(data_dir=tmp_path / "data", ocr_enabled=False))
    monkeypatch.setattr(api, "service", service)
    monkeypatch.setattr(api, "jobs", JobStore(tmp_path / "jobs.json"))
    with TestClient(api.app) as client:
        yield client


def test_api_dashboard_export_graph_and_limits(client):
    ids = []
    for ticker in ["ABC", "XYZ"]:
        response = client.post(
            "/ingest",
            data={"ticker": ticker},
            files={
                "file": ("report.txt", f"Doanh thu năm 2024 đạt 100 tỷ đồng. {ticker}".encode())
            },
        )
        assert response.status_code == 200
        ids.append(response.json()["document_id"])
    analysis = client.get(f"/documents/{ids[0]}/analysis")
    assert analysis.status_code == 200 and "summary" in analysis.json()
    exported = client.get(f"/documents/{ids[0]}/export")
    assert exported.status_code == 200 and "attachment" in exported.headers["content-disposition"]
    assert str(api.service.settings.data_dir) not in exported.text
    graph = client.get(f"/documents/{ids[0]}/graph").json()
    assert all(n.get("document_id") in {None, ids[0]} for n in graph["nodes"])
    assert ids[1] not in {n["id"] for n in graph["nodes"]}
    allowed = {n["id"] for n in graph["nodes"]}
    assert all(e["source"] in allowed and e["target"] in allowed for e in graph["edges"])
    assert client.get(f"/documents/{ids[0]}/graph?limit=1").json()["truncated"]
    assert (
        client.post("/ask", json={"question": "abc", "document_id": "missing"}).status_code == 404
    )
    assert client.post("/ask", json={"question": "x" * 2001}).status_code == 422
    assert client.post("/ingest", files={"file": ("a.txt", b"")}).status_code == 400
    assert client.get("/assets/dashboard.js").status_code == 200
    assert client.get("/assets/styles.css").status_code == 200
    assert client.get("/health/colab").status_code == 200

    # Verify human-in-the-loop fact verification endpoint + cross-document compare endpoint
    analysis_data = client.get(f"/documents/{ids[0]}/analysis").json()
    first_fact_id = analysis_data["facts"][0]["id"]
    patched = client.patch(
        f"/facts/{first_fact_id}",
        json={"value": 105.0, "raw_value": "105", "quality": "verified"},
    )
    assert patched.status_code == 200
    assert patched.json()["fact"]["quality"] == "verified"

    cmp_resp = client.post(
        "/compare",
        json={
            "left_document_id": ids[0],
            "right_document_id": ids[1],
            "statement": "income",
            "metric_code": "10",
            "operation": "difference",
        },
    )
    assert cmp_resp.status_code == 422  # TXT regex facts have no circular-200 metric_code

    assert client.delete(f"/documents/{ids[1]}").status_code == 200
    assert len(client.get("/documents").json()) == 1


def test_human_verified_fact_updates_analysis_checks_and_allows_qa(client):
    from financial_rag.models import Chunk, Document, FinancialFact

    service = api.service
    chunks = [
        Chunk(
            id="c10",
            document_id="doc-v",
            source="v.pdf",
            page=10,
            text="Doanh thu thuần: 2026-Q1: 100 VND",
            financial_rows=[{"value": 100}],
            scope="separate",
            bbox=[10, 10, 200, 30],
        ),
        Chunk(
            id="c11",
            document_id="doc-v",
            source="v.pdf",
            page=10,
            text="Giá vốn hàng bán: 2026-Q1: 40 VND",
            financial_rows=[{"value": 40}],
            scope="separate",
            bbox=[10, 40, 200, 60],
        ),
        Chunk(
            id="c20",
            document_id="doc-v",
            source="v.pdf",
            page=10,
            text="Lợi nhuận gộp: 2026-Q1: 50 VND",  # OCR misread 60 as 50
            financial_rows=[{"value": 50}],
            scope="separate",
            bbox=[10, 70, 200, 90],
        ),
    ]
    facts = [
        FinancialFact(
            id="f10",
            document_id="doc-v",
            chunk_id="c10",
            source="v.pdf",
            page=10,
            metric="Doanh thu thuần",
            metric_code="10",
            value=100,
            raw_value="100",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
            statement="income",
            confidence=0.7,
        ),
        FinancialFact(
            id="f11",
            document_id="doc-v",
            chunk_id="c11",
            source="v.pdf",
            page=10,
            metric="Giá vốn hàng bán",
            metric_code="11",
            value=40,
            raw_value="40",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
            statement="income",
            confidence=0.7,
        ),
        FinancialFact(
            id="f20",
            document_id="doc-v",
            chunk_id="c20",
            source="v.pdf",
            page=10,
            metric="Lợi nhuận gộp",
            metric_code="20",
            value=50,
            raw_value="50",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
            statement="income",
            confidence=0.7,
            quality="needs_review",
        ),
    ]
    doc = Document(id="doc-v", source="v.pdf", name="v.pdf", pages=[], scope="separate")
    service.store.save_document(doc, metadata={"checks": [{"statement": "income", "status": "fail"}]})
    service.graph.add_document(doc, chunks, facts)
    service.retriever.upsert(chunks)
    service.store.save_facts(facts)

    res = client.patch(
        "/facts/f20",
        json={"value": 60.0, "raw_value": "60", "quality": "verified"},
    )
    assert res.status_code == 200
    assert res.json()["fact"]["quality"] == "verified"
    analysis = client.get("/documents/doc-v/analysis").json()
    income_20_checks = [c for c in analysis["metadata"]["checks"] if c.get("target_code") == "20"]
    assert income_20_checks and income_20_checks[0]["status"] == "pass"

    qa = client.post(
        "/ask", json={"question": "Lợi nhuận gộp quý 1/2026 là bao nhiêu?", "document_id": "doc-v"}
    ).json()
    assert qa["answer_status"] == "answered"
    assert "60 VND" in qa["answer"]


def test_background_job_completed_and_persisted(client, monkeypatch):
    class ImmediateExecutor:
        def submit(self, function, *args):
            function(*args)

    monkeypatch.setattr(api, "executor", ImmediateExecutor())
    response = client.post(
        "/ingest", data={"background": "true"}, files={"file": ("a.txt", b"Revenue 2026: 100 VND")}
    )
    job_id = response.json()["job_id"]
    assert client.get("/jobs/" + job_id).json()["status"] == "complete"
    assert JobStore(api.jobs.path).get(job_id)["result"]["pages"] == 1
    assert client.get("/jobs").json()[0]["id"] == job_id


def test_vlm_recovery_end_to_end_suggest_then_human_approve(tmp_path, client, monkeypatch):
    import pymupdf

    from financial_rag.models import Chunk, Document, FinancialFact
    from financial_rag.quality import check_facts

    pdf_path = tmp_path / "vlm_rec.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((40, 120), "Doanh thu thuan 10 100")
        page.insert_text((40, 150), "Gia von hang ban 11 40")
        page.insert_text((40, 180), "Loi nhuan gop 20 60")
        pdf.save(pdf_path)

    service = api.service
    service.settings.colab_gpu_url = "https://demo.trycloudflare.com"
    chunks = [
        Chunk(
            id="c10",
            document_id="doc-vlm",
            source=str(pdf_path),
            page=1,
            text="Doanh thu thuần: 2026-Q1: 100 VND",
            financial_rows=[{"value": 100}],
            scope="separate",
            bbox=[30, 105, 300, 130],
        ),
        Chunk(
            id="c11",
            document_id="doc-vlm",
            source=str(pdf_path),
            page=1,
            text="Giá vốn hàng bán: 2026-Q1: 40 VND",
            financial_rows=[{"value": 40}],
            scope="separate",
            bbox=[30, 135, 300, 160],
        ),
        Chunk(
            id="c20",
            document_id="doc-vlm",
            source=str(pdf_path),
            page=1,
            text="Lợi nhuận gộp: 2026-Q1: 50 VND",
            financial_rows=[{"value": 50}],
            scope="separate",
            bbox=[30, 165, 300, 190],
        ),
    ]
    facts = [
        FinancialFact(
            id="f10",
            document_id="doc-vlm",
            chunk_id="c10",
            source=str(pdf_path),
            page=1,
            metric="Doanh thu thuần",
            metric_code="10",
            value=100,
            raw_value="100",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
            statement="income",
            bbox=[30, 105, 300, 130],
            confidence=0.7,
        ),
        FinancialFact(
            id="f11",
            document_id="doc-vlm",
            chunk_id="c11",
            source=str(pdf_path),
            page=1,
            metric="Giá vốn hàng bán",
            metric_code="11",
            value=40,
            raw_value="40",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
            statement="income",
            bbox=[30, 135, 300, 160],
            confidence=0.7,
        ),
        FinancialFact(
            id="f20",
            document_id="doc-vlm",
            chunk_id="c20",
            source=str(pdf_path),
            page=1,
            metric="Lợi nhuận gộp",
            metric_code="20",
            value=50,
            raw_value="50",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
            statement="income",
            bbox=[30, 165, 300, 190],
            confidence=0.7,
        ),
    ]
    checks = check_facts(facts, accounting_standard="tt99")
    doc = Document(
        id="doc-vlm",
        source=str(pdf_path),
        name="vlm_rec.pdf",
        pages=[],
        scope="separate",
        accounting_standard="tt99",
    )
    service.store.save_document(doc, metadata={"checks": checks, "accounting_standard": "tt99"})
    service.graph.add_document(doc, chunks, facts)
    service.retriever.upsert(chunks)
    service.store.save_facts(facts)

    monkeypatch.setattr(
        "financial_rag.colab_client.verify_table_rows_remote",
        lambda _s, _img, *, rows, statement=None: {
            "items": [
                {"metric_code": "20", "period_label": "2026-Q1", "raw_value": "60", "value": 60}
            ]
        },
    )

    rec = client.post("/documents/doc-vlm/recover-vlm")
    assert rec.status_code == 200
    assert rec.json()["suggestions_count"] == 1

    # Verify suggestion was saved WITHOUT mutating fact.value or quality
    analysis_before = client.get("/documents/doc-vlm/analysis").json()
    f20_before = next(f for f in analysis_before["facts"] if f["id"] == "f20")
    assert f20_before["value"] == 50.0
    assert f20_before["quality"] == "needs_review"
    assert f20_before["suggested_value"] == 60.0
    assert f20_before["suggested_raw_value"] == "60"

    # QA must still refuse until a human explicitly approves the suggestion
    qa_before = client.post(
        "/ask", json={"question": "Lợi nhuận gộp quý 1/2026 là bao nhiêu?", "document_id": "doc-vlm"}
    ).json()
    assert qa_before["answer_status"] == "insufficient_evidence"

    # Human clicks "Áp dụng & Duyệt" (PATCH /facts/{id})
    approved = client.patch(
        "/facts/f20",
        json={"value": 60.0, "raw_value": "60", "quality": "verified"},
    )
    assert approved.status_code == 200
    assert approved.json()["fact"]["quality"] == "verified"
    assert approved.json()["fact"]["suggested_value"] is None
    income_20 = [c for c in approved.json()["checks"] if c.get("target_code") == "20"]
    assert income_20 and income_20[0]["status"] == "pass"

    qa_after = client.post(
        "/ask", json={"question": "Lợi nhuận gộp quý 1/2026 là bao nhiêu?", "document_id": "doc-vlm"}
    ).json()
    assert qa_after["answer_status"] == "answered"
    assert qa_after["mode"] == "structured"
    assert "60 VND" in qa_after["answer"]

    # UI exposes one-click approval button and recovery trigger
    js_text = client.get("/assets/dashboard.js").text
    assert "Áp dụng & Duyệt" in js_text
    assert "/recover-vlm" in js_text
    assert "warn-box soft" in js_text
    assert "Bằng chứng gốc (Colab fallback)" in js_text


def test_colab_busy_fallback_returns_friendly_evidence_warning(client, monkeypatch):
    from financial_rag import colab_client

    service = api.service
    service.settings.colab_gpu_url = "https://demo.trycloudflare.com"
    service.settings.colab_lock_timeout = 0.05
    ingest = client.post(
        "/ingest",
        data={"ticker": "ABC", "year": 2026},
        files={"file": ("note.txt", b"Chinh sach ghi nhan doanh thu theo giao hang.")},
    )
    doc_id = ingest.json()["document_id"]
    monkeypatch.setattr(colab_client, "parse_intent", lambda *a, **k: {})

    colab_client._generation_lock.acquire()
    try:
        resp = client.post(
            "/ask",
            json={
                "question": "Chính sách ghi nhận doanh thu như thế nào?",
                "document_id": doc_id,
                "use_llm": True,
            },
        )
    finally:
        colab_client._generation_lock.release()

    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "evidence"
    assert body["answer_status"] == "evidence_only"
    assert any("bằng chứng gốc" in w for w in body["warnings"])


def test_source_page_highlights_cell_fact_bbox_and_ui_exposes_tables_and_vi_parser(tmp_path, client):
    import numpy as np
    import pymupdf

    from financial_rag.models import Chunk, Document, FinancialFact

    pdf_path = tmp_path / "cell_hl.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((40, 100), "Doanh thu thuan")
        page.insert_text((300, 100), "4.500")
        pdf.save(pdf_path)

    service = api.service
    chk = Chunk(
        id="c-tbl",
        document_id="doc-cell",
        source=str(pdf_path),
        page=1,
        text="Doanh thu thuan | 4.500",
        bbox=[20.0, 40.0, 500.0, 220.0],
        extraction_method="ocr",
    )
    fct = FinancialFact(
        id="f-cell",
        document_id="doc-cell",
        chunk_id="c-tbl",
        source=str(pdf_path),
        page=1,
        metric="Doanh thu thuan",
        value=4500.0,
        raw_value="4.500",
        unit="VND",
        period=2026,
        period_label="2026",
        period_kind="year",
        scope="separate",
        statement="table",
        bbox=[290.0, 85.0, 380.0, 115.0],
        confidence=0.9,
    )
    doc = Document(id="doc-cell", source=str(pdf_path), name="cell_hl.pdf", pages=[], scope="separate")
    service.store.save_document(doc)
    service.graph.add_document(doc, [chk], [fct])
    service.retriever.upsert([chk])
    service.store.save_facts([fct])

    # Cell highlight with fact_id must draw orange inside cell bbox [290..380], NOT table left edge x=20.
    img_fact = client.get("/documents/doc-cell/pages/1?chunk_id=c-tbl&fact_id=f-cell")
    assert img_fact.status_code == 200
    pix = pymupdf.Pixmap(img_fact.content)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    orange_mask = (arr[:, :, 0] > 200) & (arr[:, :, 1] < 160) & (arr[:, :, 2] < 50)
    _ys, xs = np.where(orange_mask)
    assert len(xs) > 0
    # 1.5x zoom scale -> cell x0=290*1.5=435..380*1.5=570 (table chunk x0=20*1.5=30)
    assert xs.min() >= 425
    assert xs.max() <= 580

    # Wrong page fact_id rejected cleanly.
    assert client.get("/documents/doc-cell/pages/2?fact_id=f-cell").status_code == 404
    with pymupdf.open(pdf_path) as raw_pdf:
        raw_pdf.new_page(width=600, height=800)
        raw_pdf.save(tmp_path / "cell_hl2.pdf")
    doc2 = Document(id="doc-cell2", source=str(tmp_path / "cell_hl2.pdf"), name="cell_hl2.pdf", pages=[], scope="separate")
    chk2 = chk.model_copy(update={"id": "c-tbl2", "document_id": "doc-cell2"})
    fct2 = fct.model_copy(update={"id": "f-cell2", "document_id": "doc-cell2", "chunk_id": "c-tbl2"})
    service.store.save_document(doc2)
    service.graph.add_document(doc2, [chk2], [fct2])
    assert client.get("/documents/doc-cell2/pages/2?fact_id=f-cell2").status_code == 400

    html_text = client.get("/").text
    assert 'id="extractedTables"' in html_text
    assert 'id="tablesCount"' in html_text
    js_text = client.get("/assets/dashboard.js").text
    assert "parseVietnameseNumberInput" in js_text
    assert "loadExtractedTables" in js_text
    assert "fact_id" in js_text


def test_export_document_graph_prioritizes_semantic_nodes_over_chunks(tmp_path):
    from financial_rag.graph import KnowledgeGraph
    from financial_rag.models import Chunk, Document, FinancialFact

    graph = KnowledgeGraph(tmp_path / "graph.json")
    doc = Document(
        id="doc-graph-prio",
        source=str(tmp_path / "prio.pdf"),
        name="prio.pdf",
        ticker="NHH",
        year=2026,
        pages=[],
        scope="consolidated",
    )

    chunks = [
        Chunk(
            id=f"c-{i:03d}",
            document_id=doc.id,
            source=doc.source,
            page=i // 4 + 1,
            text=f"Đoạn văn số {i}",
            note_ref="V.10" if i == 150 else ("V.12" if i == 180 else None),
        )
        for i in range(220)
    ]
    facts = [
        FinancialFact(
            id=f"f-{i:02d}",
            document_id=doc.id,
            chunk_id=f"c-{10 + i:03d}",
            source=doc.source,
            page=3,
            metric=f"Chỉ tiêu {i % 10}",
            metric_code=str(100 + i),
            statement="balance",
            value=float(1000 + i),
            raw_value=str(1000 + i),
            unit="VND",
            period=2026,
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            confidence=0.95,
            quality="verified" if i < 15 else "unverified",
            note_ref="V.10" if i == 0 else None,
        )
        for i in range(25)
    ]
    graph.add_document(doc, chunks, facts)

    res = graph.export_document(doc.id, limit=180)
    assert res is not None
    assert res["truncated"] is True
    assert len(res["nodes"]) == 180

    node_ids = {n["id"] for n in res["nodes"]}
    kinds = {n["kind"] for n in res["nodes"]}
    assert kinds == {"Report", "Company", "Period", "Metric", "Fact", "Chunk"}
    assert doc.id in node_ids
    assert "company:NHH" in node_ids
    assert "period:2026" in node_ids
    assert sum(1 for n in res["nodes"] if n["kind"] == "Metric") == 10
    assert sum(1 for n in res["nodes"] if n["kind"] == "Fact") == 25
    # EXPLAINED_BY note chunk and SUPPORTED_BY source chunks must come ahead of unlinked chunks.
    assert "c-150" in node_ids
    assert "c-010" in node_ids

    # Case 2: Facts alone exceed limit -> neither Facts nor linked Chunks starve the graph.
    graph2 = KnowledgeGraph(tmp_path / "graph2.json")
    doc2 = Document(
        id="doc-graph-many-facts",
        source=str(tmp_path / "many.pdf"),
        name="many.pdf",
        ticker="TNT",
        year=2026,
        pages=[],
        scope="consolidated",
    )
    chunks2 = [
        Chunk(
            id=f"mc-{i:03d}",
            document_id=doc2.id,
            source=doc2.source,
            page=i // 2 + 1,
            text=f"Chunk {i}",
            note_ref="IV.1" if i == 90 else None,
        )
        for i in range(100)
    ]
    facts2 = [
        FinancialFact(
            id=f"mf-{i:03d}",
            document_id=doc2.id,
            chunk_id=f"mc-{i % 100:03d}",
            source=doc2.source,
            page=i % 10 + 1,
            metric=f"Metric {i % 5}",
            metric_code=str(200 + i),
            statement="income",
            value=float(i),
            raw_value=str(i),
            unit="VND",
            period=2026,
            period_label="2026-Q2",
            period_kind="quarter",
            scope="consolidated",
            confidence=0.9,
            quality="verified",
            note_ref="IV.1" if i == 0 else None,
        )
        for i in range(200)
    ]
    graph2.add_document(doc2, chunks2, facts2)

    res2 = graph2.export_document(doc2.id, limit=100)
    assert res2 is not None
    assert res2["truncated"] is True
    assert len(res2["nodes"]) == 100
    kinds2 = [n["kind"] for n in res2["nodes"]]
    assert "Report" in kinds2
    assert "Company" in kinds2
    assert "Period" in kinds2
    assert kinds2.count("Metric") == 5
    assert kinds2.count("Fact") > 0
    assert kinds2.count("Chunk") >= 10
    node_ids2 = {n["id"] for n in res2["nodes"]}
    assert "mc-090" in node_ids2


def test_export_document_graph_caps_noisy_metrics_and_keeps_connected_facts(tmp_path):
    from fastapi.testclient import TestClient

    from financial_rag import api
    from financial_rag.graph import KnowledgeGraph
    from financial_rag.models import Chunk, Document, FinancialFact

    graph = KnowledgeGraph(tmp_path / "graph_noisy.json")
    doc = Document(
        id="doc-noisy-metrics",
        source=str(tmp_path / "nhh.pdf"),
        name="nhh.pdf",
        ticker="NHH",
        year=2026,
        pages=[],
        scope="consolidated",
    )

    chunks = [
        Chunk(
            id=f"nc-{i:03d}",
            document_id=doc.id,
            source=doc.source,
            page=i // 3 + 1,
            text=f"Nội dung trang {i}",
            note_ref="V.01" if i == 5 else None,
        )
        for i in range(150)
    ]

    standard_names = [
        "Doanh thu thuần",
        "Tổng tài sản",
        "Tài sản ngắn hạn",
        "Tài sản dài hạn",
        "Nợ phải trả",
        "Vốn chủ sở hữu",
        "Lợi nhuận gộp",
        "Lợi nhuận trước thuế",
        "Lợi nhuận sau thuế",
        "Hàng tồn kho",
    ]
    facts: list[FinancialFact] = []
    # 30 high-quality standard / coded metrics
    for i in range(30):
        name = standard_names[i] if i < len(standard_names) else f"Chỉ tiêu chuẩn {i}"
        facts.append(
            FinancialFact(
                id=f"sf-{i:03d}",
                document_id=doc.id,
                chunk_id=f"nc-{i % 150:03d}",
                source=doc.source,
                page=i % 20 + 1,
                metric=name,
                metric_code=str(100 + i),
                statement="balance",
                value=float(1000 + i),
                raw_value=str(1000 + i),
                unit="VND",
                period=2026,
                period_label="2026-06-30",
                period_kind="instant",
                scope="consolidated",
                confidence=0.95,
                quality="verified",
                note_ref="V.01" if i == 0 else None,
            )
        )
    # 190 noisy non-code metrics (e.g. "STAT", "Hải Dương", table header fragments)
    for i in range(190):
        noisy_name = "STAT" if i == 0 else ("Hải Dương" if i == 1 else f"Noisy Header {i}")
        facts.append(
            FinancialFact(
                id=f"nf-{i:03d}",
                document_id=doc.id,
                chunk_id=f"nc-{(30 + i) % 150:03d}",
                source=doc.source,
                page=i % 40 + 1,
                metric=noisy_name,
                metric_code=None,
                statement="unknown",
                value=float(i),
                raw_value=str(i),
                unit="",
                period=2026,
                period_label="2026",
                period_kind="year",
                scope="consolidated",
                confidence=0.5,
                quality="unverified",
            )
        )
    # Add extra facts linked to standard metrics to reach 300 facts total
    for i in range(80):
        name = standard_names[i % len(standard_names)]
        facts.append(
            FinancialFact(
                id=f"ef-{i:03d}",
                document_id=doc.id,
                chunk_id=f"nc-{(i * 2) % 150:03d}",
                source=doc.source,
                page=i % 15 + 1,
                metric=name,
                metric_code=str(100 + (i % len(standard_names))),
                statement="income",
                value=float(5000 + i),
                raw_value=str(5000 + i),
                unit="VND",
                period=2026,
                period_label="2026-Q2",
                period_kind="quarter",
                scope="consolidated",
                confidence=0.92,
                quality="consistent",
            )
        )

    graph.add_document(doc, chunks, facts)
    res = graph.export_document(doc.id, limit=250)
    assert res is not None
    assert res["truncated"] is True
    assert len(res["nodes"]) == 250

    kinds = [n["kind"] for n in res["nodes"]]
    assert set(kinds) == {"Report", "Company", "Period", "Metric", "Fact", "Chunk"}
    assert kinds.count("Metric") <= 70
    assert kinds.count("Fact") > 50
    assert kinds.count("Chunk") >= 10

    metric_names = {n.get("name") for n in res["nodes"] if n["kind"] == "Metric"}
    assert "Doanh thu thuần" in metric_names
    assert "Tổng tài sản" in metric_names

    edge_relations = {e.get("relation") for e in res["edges"]}
    assert "HAS_FACT" in edge_relations
    assert "MEASURES" in edge_relations

    # Verify cache-busting query versions and no-store headers on static assets.
    client = TestClient(api.app)
    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "/assets/dashboard.js?v=" in home_resp.text
    assert "/assets/styles.css?v=" in home_resp.text
    assert home_resp.headers.get("cache-control") == "no-store"

    js_resp = client.get("/assets/dashboard.js")
    assert js_resp.status_code == 200
    assert js_resp.headers.get("cache-control") == "no-store"
    css_resp = client.get("/assets/styles.css")
    assert css_resp.status_code == 200
    assert css_resp.headers.get("cache-control") == "no-store"



