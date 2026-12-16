from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from financial_rag import api
from financial_rag.config import Settings
from financial_rag.graph import KnowledgeGraph
from financial_rag.models import Chunk, Document, FinancialFact, TableCell
from financial_rag.postgres_store import (
    FinancialPostgresStore,
    _parse_vector_literal,
    _vector_literal,
)
from financial_rag.retrieval import HybridRetriever
from financial_rag.service import FinancialRAGService


def test_vector_literal_roundtrip():
    vec = [0.25, -0.5, 0.875]
    lit = _vector_literal(vec)
    assert lit.startswith("[") and lit.endswith("]")
    assert _parse_vector_literal(lit) == pytest.approx(vec)
    assert _parse_vector_literal(vec) == pytest.approx(vec)


def test_postgres_store_requires_dsn():
    with pytest.raises(ValueError, match="POSTGRES_DSN"):
        FinancialPostgresStore(None)


def test_health_reports_custom_storage_backend(tmp_path, monkeypatch):
    service = FinancialRAGService(Settings(data_dir=tmp_path / "data", ocr_enabled=False))
    monkeypatch.setattr(service.store, "backend_name", "postgres_pgvector", raising=False)
    monkeypatch.setattr(api, "service", service)
    with TestClient(api.app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["storage_backend"] == "postgres_pgvector"


def test_hybrid_retriever_uses_store_search_embeddings(tmp_path, monkeypatch):
    graph = KnowledgeGraph(tmp_path / "graph.json")
    doc_id = "doc-vec"
    chunks = [
        Chunk(id="c1", document_id=doc_id, source="a.pdf", page=1, text="Báo cáo lưu chuyển tiền tệ"),
        Chunk(id="c2", document_id=doc_id, source="a.pdf", page=2, text="Chính sách ghi nhận doanh thu"),
    ]
    calls = []

    class FakeVectorStore:
        def load_chunks(self):
            return list(chunks)

        def load_embeddings(self):
            return {}

        def search_chunks_fts(self, query, document_id=None, limit=5):
            return []

        def search_embeddings(self, query_vector, document_id=None, limit=15):
            calls.append((query_vector, document_id, limit))
            return [{"chunk_id": "c2", "document_id": doc_id, "score": 0.9}]

    cfg = SimpleNamespace(colab_embeddings_enabled=True, colab_gpu_url="https://demo.trycloudflare.com")
    retriever = HybridRetriever(
        tmp_path / "chunks.json", graph, store=FakeVectorStore(), colab_settings=cfg
    )
    monkeypatch.setattr("financial_rag.colab_client.embed_texts", lambda settings, texts: [[0.1, 0.2, 0.3]])

    hits = retriever.search("doanh thu", top_k=2, document_id=doc_id)
    assert len(calls) == 1
    assert hits and hits[0].chunk_id == "c2"


def test_postgres_fixed_embedding_dim_creates_hnsw_and_omits_vector_dims_filter():
    class _FakeCursor:
        def __init__(self, rows=None):
            self._rows = rows or []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def executemany(self, _sql, _params):
            return None

        def fetchall(self):
            return list(self._rows)

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _FakeConn:
        def __init__(self, statements):
            self.statements = statements

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def transaction(self):
            return self

        def cursor(self):
            return _FakeCursor()

        def execute(self, sql, params=None):
            cleaned = " ".join(str(sql).split())
            self.statements.append((cleaned, params))
            if "FROM pg_attribute" in cleaned:
                return _FakeCursor([{"typmod": 1024}])
            return _FakeCursor()

    class _FakePool:
        def __init__(self):
            self.statements = []

        def connection(self):
            return _FakeConn(self.statements)

    # 1. Fixed embedding_dim=1024 -> vector(1024), HNSW index, no vector_dims() in search
    pool_fixed = _FakePool()
    store_fixed = FinancialPostgresStore(None, pool=pool_fixed, embedding_dim=1024)
    sql_init = "\n".join(s for s, _ in pool_fixed.statements)
    assert "embedding vector(1024) NOT NULL" in sql_init
    assert "CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw ON chunk_embeddings USING hnsw (embedding vector_cosine_ops)" in sql_init

    pool_fixed.statements.clear()
    assert store_fixed.search_embeddings([0.1, 0.2], document_id="d1") == []
    assert pool_fixed.statements == []  # Dimension mismatch filtered in Python before hitting DB

    with pytest.raises(ValueError, match="EMBEDDING_DIM=1024"):
        store_fixed.save_embeddings([("c1", "d1", [0.1, 0.2])])

    store_fixed.search_embeddings([0.1] * 1024, document_id="d1", limit=5)
    search_sql = pool_fixed.statements[-1][0]
    assert "vector_dims" not in search_sql
    assert "ORDER BY embedding <=> %s::vector ASC" in search_sql

    # 2. Default embedding_dim=None -> backward-compatible untyped vector + vector_dims() guard
    pool_dyn = _FakePool()
    store_dyn = FinancialPostgresStore(None, pool=pool_dyn)
    sql_dyn = "\n".join(s for s, _ in pool_dyn.statements)
    assert "embedding vector NOT NULL" in sql_dyn
    assert "idx_embeddings_hnsw" not in sql_dyn

    pool_dyn.statements.clear()
    store_dyn.search_embeddings([0.1, 0.2, 0.3], document_id="d1", limit=5)
    assert "vector_dims(embedding) = %s" in pool_dyn.statements[-1][0]


@pytest.mark.skipif(
    not os.getenv("POSTGRES_TEST_DSN"),
    reason="Set POSTGRES_TEST_DSN to run live PostgreSQL + pgvector integration test.",
)
def test_live_postgres_store_roundtrip():
    store = FinancialPostgresStore(os.environ["POSTGRES_TEST_DSN"])
    doc_id = "test-pg-doc-2026"
    job_id = "test-pg-job-2026"
    try:
        doc = Document(
            id=doc_id,
            source="/tmp/pg_test_2026.pdf",
            name="PG Test 2026",
            ticker="VNM",
            year=2026,
            scope="consolidated",
            reporting_period="Q1/2026",
            pages=[],
        )
        chunks = [
            Chunk(
                id="pg-chk-1",
                document_id=doc_id,
                source=doc.source,
                page=1,
                text="Doanh thu thuần hợp nhất quý 1 năm 2026 đạt 15.000 tỷ đồng",
                ticker="VNM",
                year=2026,
                table=[["Chỉ tiêu", "Q1/2026"], ["Doanh thu thuần", "15.000"]],
                table_unit="tỷ",
                scope="consolidated",
                bbox=[10.0, 20.0, 200.0, 80.0],
                financial_rows=[{"metric": "Doanh thu thuần", "value": 15000.0}],
                table_cells=[
                    TableCell(row=0, col=0, text="Chỉ tiêu", bbox=[10.0, 20.0, 90.0, 40.0])
                ],
            ),
            Chunk(
                id="pg-chk-2",
                document_id=doc_id,
                source=doc.source,
                page=2,
                text="Thuyết minh chi phí tài chính và lãi vay",
                ticker="VNM",
                year=2026,
                scope="consolidated",
            ),
        ]
        facts = [
            FinancialFact(
                id="pg-fact-1",
                document_id=doc_id,
                chunk_id="pg-chk-1",
                source=doc.source,
                ticker="VNM",
                page=1,
                metric="Doanh thu thuần",
                metric_code="10",
                statement="income",
                value=15000.0,
                raw_value="15.000",
                unit="tỷ đồng",
                period=2026,
                period_label="Q1/2026",
                period_kind="quarter",
                scope="consolidated",
                bbox=[10.0, 20.0, 200.0, 80.0],
                confidence=0.95,
                quality="unverified",
                note_ref="V.10",
            )
        ]
        store.save_document(doc, metadata={"checks": [{"status": "pass"}]})
        store.save_chunks(chunks)
        store.save_facts(facts)
        store.save_embeddings([("pg-chk-1", doc_id, [1.0, 0.0, 0.0]), ("pg-chk-2", doc_id, [0.0, 1.0, 0.0])])

        assert store.get_document_metadata(doc_id)["checks"] == [{"status": "pass"}]
        loaded_chunks = store.load_chunks(doc_id)
        assert len(loaded_chunks) == 2 and loaded_chunks[0].table is not None
        loaded_facts = store.load_facts(doc_id)
        assert len(loaded_facts) == 1
        assert loaded_facts[0].note_ref == "V.10"
        assert len(store.get_facts_by_code(doc_id, "income", "10")) == 1

        updated = store.update_fact("pg-fact-1", value=16000.0, raw_value="16.000", quality="verified")
        assert updated is not None and updated.value == 16000.0 and updated.quality == "verified"

        # Vietnamese accented & unaccented FTS
        assert any(h["chunk_id"] == "pg-chk-1" for h in store.search_chunks_fts("doanh thu thuan", document_id=doc_id))
        assert any(h["chunk_id"] == "pg-chk-2" for h in store.search_chunks_fts("chi phí tài chính", document_id=doc_id))

        # Native pgvector search
        vec_hits = store.search_embeddings([0.9, 0.1, 0.0], document_id=doc_id, limit=2)
        assert vec_hits[0]["chunk_id"] == "pg-chk-1"
        assert store.load_embeddings(doc_id)["pg-chk-1"] == pytest.approx([1.0, 0.0, 0.0])

        # Jobs lifecycle
        created_job = store.create_job(job_id, "pg_test.pdf")
        assert created_job["status"] == "queued"
        store.update_job(job_id, status="complete", completed_pages=2, total_pages=2, result={"ok": True})
        assert store.get_job(job_id)["status"] == "complete"

        deleted = store.delete_document(doc_id)
        assert deleted is not None and deleted["id"] == doc_id
        assert store.load_chunks(doc_id) == []
        assert store.load_facts(doc_id) == []
    finally:
        store.delete_document(doc_id)
        with store._connection() as conn:
            conn.execute("DELETE FROM jobs WHERE id = %s", (job_id,))
        store.close()
