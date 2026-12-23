"""PostgreSQL + pgvector persistent storage engine with unaccent full-text search.

Provides full interface parity with FinancialSQLiteStore plus native pgvector
cosine similarity search and multi-connection pooling via psycopg_pool.
"""

from __future__ import annotations

import json
import math
import re
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import Chunk, Document, FinancialFact, TableCell


def _vector_literal(vec: list[float]) -> str:
    values: list[str] = []
    for item in vec:
        val = float(item)
        if not math.isfinite(val):
            raise ValueError("Vector embedding contains non-finite value.")
        values.append(repr(val))
    return "[" + ",".join(values) + "]"


def _parse_vector_literal(raw: str | list[float] | tuple[float, ...]) -> list[float]:
    if isinstance(raw, (list, tuple)):
        return [float(v) for v in raw]
    cleaned = str(raw).strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if not cleaned.strip():
        return []
    return [float(part) for part in cleaned.split(",")]


def _json_val(raw: Any, default: Any = None) -> Any:
    if raw is None:
        return default
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


class FinancialPostgresStore:
    backend_name: str = "postgres_pgvector"

    def __init__(
        self,
        dsn: str | None,
        *,
        min_size: int = 1,
        max_size: int = 8,
        pool: Any = None,
        embedding_dim: int | None = None,
    ):
        self.dsn = dsn
        if embedding_dim is not None and (isinstance(embedding_dim, bool) or int(embedding_dim) <= 0):
            raise ValueError("EMBEDDING_DIM phải là số nguyên dương.")
        self.embedding_dim = int(embedding_dim) if embedding_dim is not None else None
        if pool is not None:
            self._pool = pool
            self._owns_pool = False
        else:
            if not dsn:
                raise ValueError("Thiếu POSTGRES_DSN khi bật STORAGE_BACKEND=postgres.")
            try:
                from psycopg.rows import dict_row
                from psycopg_pool import ConnectionPool
            except ImportError as exc:
                raise ImportError('Cần cài gói postgres: uv pip install -e ".[postgres]"') from exc
            self._pool = ConnectionPool(
                conninfo=dsn,
                min_size=min_size,
                max_size=max_size,
                kwargs={"row_factory": dict_row},
                open=True,
            )
            self._owns_pool = True
        self._init_db()

    @contextmanager
    def _connection(self):
        with self._pool.connection() as conn, conn.transaction():
            yield conn

    def close(self) -> None:
        if self._owns_pool and self._pool is not None:
            self._pool.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS unaccent")
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    name TEXT,
                    ticker TEXT,
                    year INTEGER,
                    scope TEXT DEFAULT 'unknown',
                    reporting_period TEXT,
                    accounting_standard TEXT DEFAULT 'unknown',
                    metadata_json JSONB DEFAULT '{}'::jsonb,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "ALTER TABLE documents ADD COLUMN IF NOT EXISTS accounting_standard TEXT DEFAULT 'unknown'"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    seq BIGSERIAL,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    source TEXT DEFAULT '',
                    page INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    ticker TEXT,
                    year INTEGER,
                    scope TEXT DEFAULT 'unknown',
                    bbox_json JSONB,
                    extraction_method TEXT DEFAULT 'text',
                    ocr_engine TEXT,
                    table_json JSONB,
                    table_unit TEXT,
                    table_structure_engine TEXT,
                    table_cells_json JSONB,
                    financial_rows_json JSONB,
                    chart_points_json JSONB,
                    note_ref TEXT,
                    accounting_standard TEXT DEFAULT 'unknown',
                    search_tsv TSVECTOR
                )
                """
            )
            conn.execute(
                "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS accounting_standard TEXT DEFAULT 'unknown'"
            )
            conn.execute(
                "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS chart_points_json JSONB"
            )
            conn.execute(
                "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS note_ref TEXT"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_doc_page ON chunks (document_id, page, seq)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv ON chunks USING GIN (search_tsv)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id TEXT PRIMARY KEY,
                    seq BIGSERIAL,
                    document_id TEXT,
                    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    source TEXT NOT NULL,
                    ticker TEXT,
                    metric TEXT NOT NULL,
                    metric_code TEXT,
                    value DOUBLE PRECISION NOT NULL,
                    raw_value TEXT NOT NULL,
                    unit TEXT,
                    period INTEGER,
                    period_label TEXT,
                    period_kind TEXT,
                    scope TEXT DEFAULT 'unknown',
                    statement TEXT,
                    bbox_json JSONB,
                    extraction_method TEXT DEFAULT 'text',
                    confidence DOUBLE PRECISION NOT NULL,
                    quality TEXT DEFAULT 'unverified',
                    recognition_note TEXT,
                    note_ref TEXT,
                    accounting_standard TEXT DEFAULT 'unknown',
                    suggested_value DOUBLE PRECISION,
                    suggested_raw_value TEXT,
                    suggestion_note TEXT,
                    page INTEGER NOT NULL
                )
                """
            )
            conn.execute("ALTER TABLE facts ADD COLUMN IF NOT EXISTS note_ref TEXT")
            conn.execute(
                "ALTER TABLE facts ADD COLUMN IF NOT EXISTS accounting_standard TEXT DEFAULT 'unknown'"
            )
            conn.execute(
                "ALTER TABLE facts ADD COLUMN IF NOT EXISTS suggested_value DOUBLE PRECISION"
            )
            conn.execute(
                "ALTER TABLE facts ADD COLUMN IF NOT EXISTS suggested_raw_value TEXT"
            )
            conn.execute("ALTER TABLE facts ADD COLUMN IF NOT EXISTS suggestion_note TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_facts_doc ON facts (document_id)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_metric_code "
                "ON facts (document_id, statement, metric_code)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_period ON facts (document_id, period_label)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_pages INTEGER DEFAULT 0,
                    total_pages INTEGER,
                    result_json JSONB,
                    error TEXT,
                    metadata_json JSONB
                )
                """
            )
            conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS metadata_json JSONB")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs (created_at DESC)"
            )
            vec_type = f"vector({self.embedding_dim})" if self.embedding_dim is not None else "vector"
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunk_embeddings (
                    chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL,
                    embedding {vec_type} NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_embeddings_doc ON chunk_embeddings (document_id)"
            )
            if self.embedding_dim is not None:
                typmod_row = conn.execute(
                    """
                    SELECT a.atttypmod AS typmod
                    FROM pg_attribute a
                    JOIN pg_class c ON c.oid = a.attrelid
                    WHERE c.relname = 'chunk_embeddings' AND a.attname = 'embedding'
                    """
                ).fetchone()
                has_fixed_dim = typmod_row is None or int(typmod_row.get("typmod", -1)) > 0
                if has_fixed_dim:
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw "
                        "ON chunk_embeddings USING hnsw (embedding vector_cosine_ops)"
                    )

    def save_document(self, doc: Document, metadata: dict[str, Any] | None = None):
        now = datetime.now(UTC).isoformat()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, source, name, ticker, year, scope, reporting_period,
                    accounting_standard, metadata_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT(id) DO UPDATE SET
                    source=EXCLUDED.source,
                    name=EXCLUDED.name,
                    ticker=EXCLUDED.ticker,
                    year=EXCLUDED.year,
                    scope=EXCLUDED.scope,
                    reporting_period=EXCLUDED.reporting_period,
                    accounting_standard=EXCLUDED.accounting_standard,
                    metadata_json=EXCLUDED.metadata_json,
                    created_at=EXCLUDED.created_at
                """,
                (
                    doc.id,
                    doc.source,
                    doc.name,
                    doc.ticker,
                    doc.year,
                    doc.scope,
                    doc.reporting_period,
                    doc.accounting_standard,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    now,
                ),
            )

    def save_chunks(self, chunks: list[Chunk]):
        if not chunks:
            return
        with self._connection() as conn:
            now = datetime.now(UTC).isoformat()
            doc_stubs: dict[str, Chunk] = {}
            for chunk in chunks:
                doc_stubs.setdefault(chunk.document_id, chunk)
            for doc_id, sample in doc_stubs.items():
                conn.execute(
                    """
                    INSERT INTO documents (
                        id, source, name, ticker, year, scope, accounting_standard, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    (
                        doc_id,
                        sample.source,
                        Path(sample.source).name if sample.source else doc_id,
                        sample.ticker,
                        sample.year,
                        sample.scope,
                        sample.accounting_standard,
                        now,
                    ),
                )
                conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))

            chunk_records = [
                (
                    c.id,
                    c.document_id,
                    c.source,
                    c.page,
                    c.text,
                    c.ticker,
                    c.year,
                    c.scope,
                    json.dumps(c.bbox) if c.bbox is not None else None,
                    c.extraction_method,
                    c.ocr_engine,
                    json.dumps(c.table, ensure_ascii=False) if c.table is not None else None,
                    c.table_unit,
                    c.table_structure_engine,
                    json.dumps([cell.model_dump() for cell in c.table_cells], ensure_ascii=False)
                    if c.table_cells
                    else None,
                    json.dumps(c.financial_rows, ensure_ascii=False) if c.financial_rows else None,
                    json.dumps(c.chart_points, ensure_ascii=False) if c.chart_points else None,
                    c.note_ref,
                    c.accounting_standard,
                    c.text,
                )
                for c in chunks
            ]
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO chunks (
                        id, document_id, source, page, text, ticker, year, scope, bbox_json,
                        extraction_method, ocr_engine, table_json, table_unit,
                        table_structure_engine, table_cells_json, financial_rows_json,
                        chart_points_json, note_ref, accounting_standard, search_tsv
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb,
                        %s, %s, %s::jsonb, %s,
                        %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, to_tsvector('simple', unaccent(%s))
                    )
                    """,
                    chunk_records,
                )

    def save_facts(self, facts: list[FinancialFact]):
        if not facts:
            return
        with self._connection() as conn:
            doc_ids = {f.document_id for f in facts if f.document_id}
            for doc_id in doc_ids:
                conn.execute("DELETE FROM facts WHERE document_id = %s", (doc_id,))

            fact_records = [
                (
                    f.id,
                    f.document_id,
                    f.chunk_id,
                    f.source,
                    f.ticker,
                    f.metric,
                    f.metric_code,
                    float(f.value),
                    f.raw_value,
                    f.unit,
                    f.period,
                    f.period_label,
                    f.period_kind,
                    f.scope,
                    f.statement,
                    json.dumps(f.bbox) if f.bbox is not None else None,
                    f.extraction_method,
                    float(f.confidence),
                    f.quality,
                    f.recognition_note,
                    f.note_ref,
                    f.accounting_standard,
                    float(f.suggested_value) if f.suggested_value is not None else None,
                    f.suggested_raw_value,
                    f.suggestion_note,
                    f.page,
                )
                for f in facts
            ]
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO facts (
                        id, document_id, chunk_id, source, ticker, metric, metric_code,
                        value, raw_value, unit, period, period_label, period_kind,
                        scope, statement, bbox_json, extraction_method, confidence,
                        quality, recognition_note, note_ref, accounting_standard,
                        suggested_value, suggested_raw_value, suggestion_note, page
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s::jsonb, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        document_id=EXCLUDED.document_id,
                        chunk_id=EXCLUDED.chunk_id,
                        source=EXCLUDED.source,
                        ticker=EXCLUDED.ticker,
                        metric=EXCLUDED.metric,
                        metric_code=EXCLUDED.metric_code,
                        value=EXCLUDED.value,
                        raw_value=EXCLUDED.raw_value,
                        unit=EXCLUDED.unit,
                        period=EXCLUDED.period,
                        period_label=EXCLUDED.period_label,
                        period_kind=EXCLUDED.period_kind,
                        scope=EXCLUDED.scope,
                        statement=EXCLUDED.statement,
                        bbox_json=EXCLUDED.bbox_json,
                        extraction_method=EXCLUDED.extraction_method,
                        confidence=EXCLUDED.confidence,
                        quality=EXCLUDED.quality,
                        recognition_note=EXCLUDED.recognition_note,
                        note_ref=EXCLUDED.note_ref,
                        accounting_standard=EXCLUDED.accounting_standard,
                        suggested_value=EXCLUDED.suggested_value,
                        suggested_raw_value=EXCLUDED.suggested_raw_value,
                        suggestion_note=EXCLUDED.suggestion_note,
                        page=EXCLUDED.page
                    """,
                    fact_records,
                )

    def load_chunks(self, document_id: str | None = None) -> list[Chunk]:
        with self._connection() as conn:
            if document_id:
                rows = conn.execute(
                    """
                    SELECT c.*, d.source AS doc_source
                    FROM chunks c
                    LEFT JOIN documents d ON d.id = c.document_id
                    WHERE c.document_id = %s
                    ORDER BY c.page, c.seq
                    """,
                    (document_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.*, d.source AS doc_source
                    FROM chunks c
                    LEFT JOIN documents d ON d.id = c.document_id
                    ORDER BY c.document_id, c.page, c.seq
                    """
                ).fetchall()
            result: list[Chunk] = []
            for row in rows:
                cells_raw = _json_val(row["table_cells_json"], [])
                result.append(
                    Chunk(
                        id=row["id"],
                        document_id=row["document_id"],
                        source=row["source"] or row["doc_source"] or "",
                        page=row["page"],
                        text=row["text"],
                        ticker=row["ticker"],
                        year=row["year"],
                        table=_json_val(row["table_json"]),
                        table_unit=row["table_unit"],
                        scope=row["scope"] or "unknown",
                        bbox=_json_val(row["bbox_json"]),
                        extraction_method=row["extraction_method"] or "text",
                        financial_rows=_json_val(row["financial_rows_json"], []),
                        table_structure_engine=row["table_structure_engine"],
                        table_cells=[TableCell.model_validate(item) for item in cells_raw],
                        ocr_engine=row["ocr_engine"],
                        chart_points=_json_val(row.get("chart_points_json"), []),
                        note_ref=row.get("note_ref"),
                        accounting_standard=row.get("accounting_standard") or "unknown",
                    )
                )
            return result

    @staticmethod
    def _row_to_fact(row: dict[str, Any]) -> FinancialFact:
        data = dict(row)
        data.pop("seq", None)
        bbox_raw = data.pop("bbox_json", None)
        data["bbox"] = _json_val(bbox_raw)
        data["accounting_standard"] = data.get("accounting_standard") or "unknown"
        return FinancialFact.model_validate(data)

    def load_facts(self, document_id: str | None = None) -> list[FinancialFact]:
        with self._connection() as conn:
            if document_id:
                rows = conn.execute(
                    "SELECT * FROM facts WHERE document_id = %s ORDER BY page, seq",
                    (document_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM facts ORDER BY document_id, page, seq").fetchall()
            return [self._row_to_fact(row) for row in rows]

    def update_fact(
        self,
        fact_id: str,
        *,
        value: float | None = None,
        raw_value: str | None = None,
        quality: str | None = None,
        recognition_note: str | None = None,
        suggested_value: float | None = None,
        suggested_raw_value: str | None = None,
        suggestion_note: str | None = None,
        clear_suggestion: bool = False,
    ) -> FinancialFact | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM facts WHERE id = %s", (fact_id,)).fetchone()
            if row is None:
                return None
            new_value = float(value) if value is not None else row["value"]
            new_raw = raw_value if raw_value is not None else row["raw_value"]
            new_quality = quality if quality is not None else row["quality"]
            new_note = recognition_note if recognition_note is not None else row["recognition_note"]
            should_clear = clear_suggestion or (quality == "verified" and suggested_value is None)
            if should_clear:
                new_sug_val = None
                new_sug_raw = None
                new_sug_note = None
            else:
                new_sug_val = (
                    float(suggested_value)
                    if suggested_value is not None
                    else row.get("suggested_value")
                )
                new_sug_raw = (
                    suggested_raw_value
                    if suggested_raw_value is not None
                    else row.get("suggested_raw_value")
                )
                new_sug_note = (
                    suggestion_note if suggestion_note is not None else row.get("suggestion_note")
                )
            conn.execute(
                """
                UPDATE facts
                SET value = %s, raw_value = %s, quality = %s, recognition_note = %s,
                    suggested_value = %s, suggested_raw_value = %s, suggestion_note = %s
                WHERE id = %s
                """,
                (
                    new_value,
                    new_raw,
                    new_quality,
                    new_note,
                    new_sug_val,
                    new_sug_raw,
                    new_sug_note,
                    fact_id,
                ),
            )
            updated = conn.execute("SELECT * FROM facts WHERE id = %s", (fact_id,)).fetchone()
            return self._row_to_fact(updated) if updated else None

    def get_document_metadata(self, document_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = %s", (document_id,)).fetchone()
            if row is None:
                return None
            meta = _json_val(row["metadata_json"], {})
            return {
                "id": row["id"],
                "source": row["source"],
                "name": row["name"],
                "ticker": row["ticker"],
                "year": row["year"],
                "scope": row["scope"],
                "reporting_period": row["reporting_period"],
                "accounting_standard": row.get("accounting_standard")
                or meta.get("accounting_standard")
                or "unknown",
                **meta,
            }

    def update_document_checks(self, document_id: str, checks: list[dict[str, Any]]):
        with self._connection() as conn:
            row = conn.execute(
                "SELECT metadata_json FROM documents WHERE id = %s", (document_id,)
            ).fetchone()
            if row is None:
                return
            meta = _json_val(row["metadata_json"], {})
            meta["checks"] = checks
            conn.execute(
                "UPDATE documents SET metadata_json = %s::jsonb WHERE id = %s",
                (json.dumps(meta, ensure_ascii=False), document_id),
            )

    def save_embeddings(self, rows: list[tuple[str, str, list[float]]]):
        if not rows:
            return
        if self.embedding_dim is not None:
            for _, _, vec in rows:
                if len(vec) != self.embedding_dim:
                    raise ValueError(
                        f"Số chiều embedding ({len(vec)}) không khớp EMBEDDING_DIM={self.embedding_dim}."
                    )
        with self._connection() as conn:
            doc_ids = {doc_id for _, doc_id, _ in rows}
            for doc_id in doc_ids:
                conn.execute("DELETE FROM chunk_embeddings WHERE document_id = %s", (doc_id,))
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO chunk_embeddings (chunk_id, document_id, embedding)
                    VALUES (%s, %s, %s::vector)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        document_id = EXCLUDED.document_id,
                        embedding = EXCLUDED.embedding
                    """,
                    [(cid, did, _vector_literal(vec)) for cid, did, vec in rows],
                )

    def load_embeddings(self, document_id: str | None = None) -> dict[str, list[float]]:
        with self._connection() as conn:
            if document_id:
                rows = conn.execute(
                    "SELECT chunk_id, embedding::text AS vec_text "
                    "FROM chunk_embeddings WHERE document_id = %s",
                    (document_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT chunk_id, embedding::text AS vec_text FROM chunk_embeddings"
                ).fetchall()
            return {row["chunk_id"]: _parse_vector_literal(row["vec_text"]) for row in rows}

    def search_embeddings(
        self, query_vector: list[float], document_id: str | None = None, limit: int = 15
    ) -> list[dict[str, Any]]:
        if not query_vector:
            return []
        dims = len(query_vector)
        if self.embedding_dim is not None and dims != self.embedding_dim:
            return []
        vec_lit = _vector_literal(query_vector)
        with self._connection() as conn:
            if self.embedding_dim is not None:
                # Fixed vector(dim) column uses HNSW index cleanly without vector_dims() predicate.
                if document_id:
                    rows = conn.execute(
                        """
                        SELECT chunk_id, document_id,
                               (1.0 - (embedding <=> %s::vector)) AS score
                        FROM chunk_embeddings
                        WHERE document_id = %s
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s
                        """,
                        (vec_lit, document_id, vec_lit, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT chunk_id, document_id,
                               (1.0 - (embedding <=> %s::vector)) AS score
                        FROM chunk_embeddings
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s
                        """,
                        (vec_lit, vec_lit, limit),
                    ).fetchall()
            elif document_id:
                rows = conn.execute(
                    """
                    SELECT chunk_id, document_id,
                           (1.0 - (embedding <=> %s::vector)) AS score
                    FROM chunk_embeddings
                    WHERE vector_dims(embedding) = %s AND document_id = %s
                    ORDER BY embedding <=> %s::vector ASC
                    LIMIT %s
                    """,
                    (vec_lit, dims, document_id, vec_lit, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT chunk_id, document_id,
                           (1.0 - (embedding <=> %s::vector)) AS score
                    FROM chunk_embeddings
                    WHERE vector_dims(embedding) = %s
                    ORDER BY embedding <=> %s::vector ASC
                    LIMIT %s
                    """,
                    (vec_lit, dims, vec_lit, limit),
                ).fetchall()
            return [
                {
                    "chunk_id": row["chunk_id"],
                    "document_id": row["document_id"],
                    "score": float(row["score"]),
                }
                for row in rows
            ]

    def delete_document(self, document_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = %s", (document_id,)).fetchone()
            if row is None:
                return None
            source = row["source"]
            conn.execute("DELETE FROM facts WHERE document_id = %s", (document_id,))
            conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
            conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
            shared_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM documents WHERE source = %s", (source,)
            ).fetchone()
            shared = int(shared_row["cnt"]) if shared_row else 0
            return {"id": document_id, "source": source, "source_shared": shared > 0}

    def search_chunks_fts(
        self, query: str, document_id: str | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        tokens = re.findall(r"\w+", query)
        if not tokens:
            return []
        cleaned = " ".join(tokens)

        with self._connection() as conn:
            def run_query(ts_func: str, q_str: str) -> list[dict[str, Any]]:
                if document_id:
                    return conn.execute(
                        f"""
                        SELECT c.id, c.document_id, c.page, c.text, c.bbox_json,
                               c.extraction_method,
                               ts_rank_cd(c.search_tsv, q) AS rank
                        FROM chunks c, {ts_func}('simple', unaccent(%s)) AS q
                        WHERE c.search_tsv @@ q AND c.document_id = %s
                        ORDER BY rank DESC
                        LIMIT %s
                        """,
                        (q_str, document_id, limit),
                    ).fetchall()
                return conn.execute(
                    f"""
                    SELECT c.id, c.document_id, c.page, c.text, c.bbox_json,
                           c.extraction_method,
                           ts_rank_cd(c.search_tsv, q) AS rank
                    FROM chunks c, {ts_func}('simple', unaccent(%s)) AS q
                    WHERE c.search_tsv @@ q
                    ORDER BY rank DESC
                    LIMIT %s
                    """,
                    (q_str, limit),
                ).fetchall()

            rows = run_query("phraseto_tsquery", cleaned)
            if not rows:
                terms = [t for t in tokens if len(t) > 1] or tokens
                or_query = " | ".join(terms)
                rows = run_query("to_tsquery", or_query)

            return [
                {
                    "chunk_id": row["id"],
                    "document_id": row["document_id"],
                    "page": row["page"],
                    "text": row["text"],
                    "bbox": _json_val(row["bbox_json"]),
                    "extraction_method": row["extraction_method"],
                    "score": float(row["rank"] or 0.0),
                }
                for row in rows
            ]

    def get_facts_by_code(
        self, document_id: str, statement: str, metric_code: str
    ) -> list[FinancialFact]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM facts
                WHERE document_id = %s AND statement = %s AND metric_code = %s
                ORDER BY period_label DESC
                """,
                (document_id, statement, metric_code),
            ).fetchall()
            return [self._row_to_fact(row) for row in rows]

    def list_distinct_metrics(
        self,
        document_id: str | None = None,
        *,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if document_id:
            clauses.append("document_id = %s")
            params.append(document_id)
        if ticker:
            clauses.append("UPPER(ticker) = UPPER(%s)")
            params.append(ticker)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT DISTINCT statement, metric_code, metric, accounting_standard, scope
                FROM facts
                {where_sql}
                """,
                tuple(params),
            ).fetchall()
            return [dict(row) for row in rows]

    def query_structured_facts(
        self,
        document_id: str | None = None,
        *,
        ticker: str | None = None,
        statement: str | None = None,
        metric_code: str | None = None,
        scope: str | None = None,
    ) -> list[FinancialFact]:
        clauses: list[str] = []
        params: list[Any] = []
        if document_id:
            clauses.append("document_id = %s")
            params.append(document_id)
        if ticker:
            clauses.append("UPPER(ticker) = UPPER(%s)")
            params.append(ticker)
        if statement:
            clauses.append("statement = %s")
            params.append(statement)
        if metric_code is not None:
            clauses.append("metric_code = %s")
            params.append(str(metric_code))
        if scope in {"consolidated", "separate"}:
            clauses.append("scope = %s")
            params.append(scope)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM facts
                {where_sql}
                ORDER BY period_label DESC NULLS LAST, confidence DESC
                """,
                tuple(params),
            ).fetchall()
            return [self._row_to_fact(row) for row in rows]

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
            out = []
            for row in rows:
                item = dict(row)
                if item.get("metadata_json") is not None and not isinstance(
                    item["metadata_json"], str
                ):
                    item["metadata_json"] = json.dumps(item["metadata_json"], ensure_ascii=False)
                out.append(item)
            return out

    # Persistent ingestion jobs
    def interrupt_stale_jobs(self):
        with self._connection() as conn:
            now = datetime.now(UTC).isoformat()
            conn.execute(
                """
                UPDATE jobs
                SET status = 'interrupted',
                    error = 'Server khởi động lại; hãy nạp lại tài liệu. Trang OCR đã lưu đệm được tái sử dụng.',
                    updated_at = %s
                WHERE status IN ('queued', 'running')
                """,
                (now,),
            )

    def create_job(
        self, job_id: str, name: str, metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        with self._connection() as conn:
            active_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM jobs WHERE status IN ('queued', 'running')"
            ).fetchone()
            active = int(active_row["cnt"]) if active_row else 0
            if active >= 8:
                raise ValueError("Hàng đợi đã đủ 8 tài liệu; chờ xử lý xong rồi thử lại.")
            now = datetime.now(UTC).isoformat()
            metadata_json = json.dumps(metadata, ensure_ascii=False) if metadata is not None else None
            conn.execute(
                """
                INSERT INTO jobs (id, name, status, created_at, updated_at, completed_pages, metadata_json)
                VALUES (%s, %s, 'queued', %s, %s, 0, %s::jsonb)
                """,
                (job_id, name, now, now, metadata_json),
            )
            conn.execute(
                """
                DELETE FROM jobs
                WHERE status NOT IN ('queued', 'running')
                  AND id NOT IN (SELECT id FROM jobs ORDER BY created_at DESC LIMIT 200)
                """
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()
            return self._row_to_job(row)

    def update_job(self, job_id: str, **values):
        now = datetime.now(UTC).isoformat()
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()
            if row is None:
                return
            status = values.get("status", row["status"])
            completed_pages = values.get("completed_pages", row["completed_pages"])
            total_pages = values.get("total_pages", row["total_pages"])
            if "result" in values:
                result_json = json.dumps(values["result"], ensure_ascii=False)
            elif row["result_json"] is not None:
                result_json = (
                    row["result_json"]
                    if isinstance(row["result_json"], str)
                    else json.dumps(row["result_json"], ensure_ascii=False)
                )
            else:
                result_json = None
            error = values.get("error", row["error"])
            conn.execute(
                """
                UPDATE jobs
                SET status = %s, updated_at = %s, completed_pages = %s, total_pages = %s,
                    result_json = %s::jsonb, error = %s
                WHERE id = %s
                """,
                (status, now, completed_pages, total_pages, result_json, error, job_id),
            )

    def import_job(self, job_row: dict[str, Any]) -> None:
        result_val = job_row.get("result")
        result_json = (
            json.dumps(result_val, ensure_ascii=False) if result_val is not None else None
        )
        metadata_val = job_row.get("metadata")
        metadata_json = (
            json.dumps(metadata_val, ensure_ascii=False) if metadata_val is not None else None
        )
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, name, status, created_at, updated_at, completed_pages,
                    total_pages, result_json, error, metadata_json
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name,
                    status = EXCLUDED.status,
                    created_at = EXCLUDED.created_at,
                    updated_at = EXCLUDED.updated_at,
                    completed_pages = EXCLUDED.completed_pages,
                    total_pages = EXCLUDED.total_pages,
                    result_json = EXCLUDED.result_json,
                    error = EXCLUDED.error,
                    metadata_json = EXCLUDED.metadata_json
                """,
                (
                    job_row["id"],
                    job_row["name"],
                    job_row["status"],
                    job_row["created_at"],
                    job_row["updated_at"],
                    job_row.get("completed_pages", 0),
                    job_row.get("total_pages"),
                    result_json,
                    job_row.get("error"),
                    metadata_json,
                ),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT %s", (limit,)
            ).fetchall()
            return [self._row_to_job(row) for row in rows]

    @staticmethod
    def _row_to_job(row: dict[str, Any]) -> dict[str, Any]:
        item = {
            "id": row["id"],
            "name": row["name"],
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "completed_pages": row["completed_pages"] or 0,
            "total_pages": row["total_pages"],
            "error": row["error"],
        }
        if row["result_json"] is not None:
            item["result"] = _json_val(row["result_json"])
        if row.get("metadata_json") is not None:
            item["metadata"] = _json_val(row["metadata_json"])
        return {
            k: v
            for k, v in item.items()
            if v is not None or k in {"id", "name", "status", "created_at", "updated_at"}
        }
