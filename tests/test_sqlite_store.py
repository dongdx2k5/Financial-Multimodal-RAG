import sqlite3
from pathlib import Path

from financial_rag.models import Chunk, Document, FinancialFact
from financial_rag.sqlite_store import FinancialSQLiteStore


def test_sqlite_migrates_legacy_facts_table_with_note_ref(tmp_path: Path):
    db_path = tmp_path / "legacy_financial.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE facts (
                id TEXT PRIMARY KEY,
                document_id TEXT,
                chunk_id TEXT NOT NULL,
                source TEXT NOT NULL,
                ticker TEXT,
                metric TEXT NOT NULL,
                metric_code TEXT,
                value REAL NOT NULL,
                raw_value TEXT NOT NULL,
                unit TEXT,
                period INTEGER,
                period_label TEXT,
                period_kind TEXT,
                scope TEXT DEFAULT 'unknown',
                statement TEXT,
                bbox_json TEXT,
                extraction_method TEXT DEFAULT 'text',
                confidence REAL NOT NULL,
                quality TEXT DEFAULT 'unverified',
                recognition_note TEXT,
                page INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO facts (
                id, document_id, chunk_id, source, metric, value, raw_value,
                confidence, page
            ) VALUES ('old-fact', 'old-doc', 'old-chunk', 'old.pdf', 'Hàng tồn kho', 42, '42', 0.8, 3)
            """
        )

    store = FinancialSQLiteStore(db_path)
    with store._connection() as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(facts)")}
    assert "note_ref" in columns
    assert "accounting_standard" in columns
    old_fact = store.load_facts("old-doc")[0]
    assert old_fact.id == "old-fact"
    assert old_fact.value == 42
    assert old_fact.note_ref is None
    assert old_fact.accounting_standard == "unknown"


def test_sqlite_store_lifecycle(tmp_path: Path):
    db_path = tmp_path / "test_financial.db"
    store = FinancialSQLiteStore(db_path)

    # 1. Test Document Storage
    doc = Document(id="doc_vnm_2024", source="vnm_2024.pdf", name="VNM BCTC 2024", ticker="VNM", year=2024, pages=[])
    store.save_document(doc, metadata={"status": "verified"})

    docs = store.list_documents()
    assert len(docs) == 1
    assert docs[0]["id"] == "doc_vnm_2024"
    assert docs[0]["ticker"] == "VNM"

    # 2. Test Chunk Storage and FTS5 Search
    chunk1 = Chunk(
        id="chunk_1",
        document_id="doc_vnm_2024",
        source="vnm_2024.pdf",
        page=5,
        text="Doanh thu thuần bán hàng và cung cấp dịch vụ năm 2024 đạt 150000 tỷ VND",
        bbox=[10.0, 20.0, 500.0, 100.0],
    )
    chunk2 = Chunk(
        id="chunk_2",
        document_id="doc_vnm_2024",
        source="vnm_2024.pdf",
        page=6,
        text="Lợi nhuận sau thuế thu nhập doanh nghiệp đạt 12000 tỷ VND",
        bbox=[10.0, 110.0, 500.0, 200.0],
    )
    store.save_chunks([chunk1, chunk2])

    # FTS5 search
    search_res = store.search_chunks_fts("doanh thu", document_id="doc_vnm_2024")
    assert len(search_res) >= 1
    assert search_res[0]["chunk_id"] == "chunk_1"
    assert search_res[0]["page"] == 5

    search_res_profit = store.search_chunks_fts("lợi nhuận", document_id="doc_vnm_2024")
    assert len(search_res_profit) >= 1
    assert search_res_profit[0]["chunk_id"] == "chunk_2"

    # 3. Test Facts Storage and Retrieval
    fact = FinancialFact(
        id="fact_rev_2024",
        metric="Doanh thu thuần",
        metric_code="10",
        value=150000.0,
        raw_value="150.000",
        unit="tỷ VND",
        period=2024,
        period_label="2024",
        statement="income",
        document_id="doc_vnm_2024",
        chunk_id="chunk_1",
        source="vnm_2024.pdf",
        page=5,
        confidence=0.9,
        note_ref="V.10",
    )
    store.save_facts([fact])
    store.close()
    store = FinancialSQLiteStore(db_path)

    facts = store.get_facts_by_code("doc_vnm_2024", "income", "10")
    assert len(facts) == 1
    assert facts[0].value == 150000.0
    assert facts[0].metric == "Doanh thu thuần"
    assert store.load_facts("doc_vnm_2024")[0].note_ref == "V.10"

    # 4. Test Human-in-the-loop fact update, suggestion persistence & clearing, and cascading delete
    with_sug = store.update_fact(
        "fact_rev_2024",
        suggested_value=155000.0,
        suggested_raw_value="155.000",
        suggestion_note="Đề xuất VLM",
    )
    assert with_sug is not None and with_sug.suggested_value == 155000.0
    assert with_sug.value == 150000.0

    updated = store.update_fact("fact_rev_2024", value=155000.0, raw_value="155.000", quality="verified")
    assert updated is not None and updated.value == 155000.0 and updated.quality == "verified"
    assert updated.suggested_value is None and updated.suggested_raw_value is None

    deleted = store.delete_document("doc_vnm_2024")
    assert deleted is not None and deleted["id"] == "doc_vnm_2024"
    assert store.list_documents() == []
    assert store.load_chunks("doc_vnm_2024") == []
    assert store.load_facts("doc_vnm_2024") == []
    assert store.search_chunks_fts("doanh thu") == []


def test_sqlite_persists_chart_points_across_reopen(tmp_path):
    db_path = tmp_path / "charts.db"
    store = FinancialSQLiteStore(db_path)
    doc = Document(id="doc-chart", source="chart.pdf", ticker="VNM", year=2026, pages=[])
    store.save_document(doc)
    chart_chunk = Chunk(
        id="chk-chart-1",
        document_id="doc-chart",
        source="chart.pdf",
        page=4,
        text="Biểu đồ: Doanh thu 2026: 12.000 tỷ VND",
        extraction_method="chart",
        chart_points=[{"series": "Doanh thu", "value": 12000.0, "raw_value": "12.000", "period": 2026}],
    )
    store.save_chunks([chart_chunk])
    store.close()

    reopened = FinancialSQLiteStore(db_path)
    loaded = reopened.load_chunks("doc-chart")
    assert len(loaded) == 1
    assert loaded[0].chart_points == [
        {"series": "Doanh thu", "value": 12000.0, "raw_value": "12.000", "period": 2026}
    ]
