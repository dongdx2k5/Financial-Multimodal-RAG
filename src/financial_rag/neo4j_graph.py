"""Neo4j Knowledge Graph backend with batched Cypher writes and interface parity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import Chunk, Document, FinancialFact, GraphExport


def _flatten_chunk_props(chunk: Chunk) -> dict[str, Any]:
    """Return Neo4j-safe flat scalar/list properties for a Chunk node."""
    return {
        "id": chunk.id,
        "kind": "Chunk",
        "document_id": chunk.document_id,
        "source": chunk.source,
        "page": int(chunk.page),
        "text": chunk.text,
        "ticker": chunk.ticker,
        "year": int(chunk.year) if chunk.year is not None else None,
        "table_unit": chunk.table_unit,
        "scope": chunk.scope,
        "note_ref": chunk.note_ref,
        "bbox": [float(v) for v in chunk.bbox] if chunk.bbox is not None else None,
        "extraction_method": chunk.extraction_method,
        "table_structure_engine": chunk.table_structure_engine,
        "ocr_engine": chunk.ocr_engine,
        "accounting_standard": chunk.accounting_standard,
    }


def _flatten_fact_props(fact: FinancialFact) -> dict[str, Any]:
    """Return Neo4j-safe flat properties for a Fact node."""
    data = fact.model_dump()
    data["kind"] = "Fact"
    data["value"] = float(fact.value)
    data["confidence"] = float(fact.confidence)
    data["page"] = int(fact.page)
    if fact.period is not None:
        data["period"] = int(fact.period)
    if fact.bbox is not None:
        data["bbox"] = [float(v) for v in fact.bbox]
    if fact.suggested_value is not None:
        data["suggested_value"] = float(fact.suggested_value)
    return data


def _node_to_fact(props: dict[str, Any]) -> FinancialFact:
    cleaned = {k: v for k, v in props.items() if k != "kind"}
    return FinancialFact.model_validate(cleaned)


class Neo4jKnowledgeGraph:
    """Neo4j-backed KnowledgeGraph matching the NetworkX KnowledgeGraph interface."""

    backend_name: str = "neo4j"

    _CONSTRAINTS = (
        "CREATE CONSTRAINT company_id_unique IF NOT EXISTS FOR (n:Company) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT report_id_unique IF NOT EXISTS FOR (n:Report) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT period_id_unique IF NOT EXISTS FOR (n:Period) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT metric_id_unique IF NOT EXISTS FOR (n:Metric) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT fact_id_unique IF NOT EXISTS FOR (n:Fact) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (n:Chunk) REQUIRE n.id IS UNIQUE",
    )
    _INDEXES = (
        "CREATE INDEX fact_doc_id IF NOT EXISTS FOR (n:Fact) ON (n.document_id)",
        "CREATE INDEX chunk_doc_id IF NOT EXISTS FOR (n:Chunk) ON (n.document_id)",
        "CREATE INDEX metric_name_idx IF NOT EXISTS FOR (n:Metric) ON (n.name)",
        "CREATE INDEX metric_name_folded_idx IF NOT EXISTS FOR (n:Metric) ON (n.name_folded)",
    )

    def __init__(
        self,
        uri: str,
        user: str,
        password: str | None,
        database: str = "neo4j",
        *,
        driver: Any = None,
    ):
        self.uri = uri
        self.database = database
        if driver is not None:
            self._driver = driver
            self._owns_driver = False
        else:
            if not password:
                raise ValueError("Thiếu NEO4J_PASSWORD khi bật GRAPH_BACKEND=neo4j.")
            try:
                from neo4j import GraphDatabase
            except ImportError as exc:
                raise ImportError('Cần cài gói neo4j: uv pip install -e ".[neo4j]"') from exc
            self._driver = GraphDatabase.driver(uri, auth=(user, password))
            self._owns_driver = True
        self._init_schema()

    def _run_read(self, fn):
        with self._driver.session(database=self.database) as session:
            return session.execute_read(fn)

    def _run_write(self, fn):
        with self._driver.session(database=self.database) as session:
            return session.execute_write(fn)

    def _init_schema(self) -> None:
        def _apply(tx) -> None:
            for stmt in (*self._CONSTRAINTS, *self._INDEXES):
                tx.run(stmt)

        self._run_write(_apply)

    def close(self) -> None:
        if self._owns_driver and self._driver is not None:
            self._driver.close()

    def add_document(
        self, document: Document, chunks: list[Chunk], facts: list[FinancialFact]
    ) -> None:
        report_props = {
            "id": document.id,
            "kind": "Report",
            "source": document.source,
            "ticker": document.ticker,
            "year": int(document.year) if document.year is not None else None,
            "name": document.name,
            "scope": document.scope,
            "accounting_standard": document.accounting_standard,
        }
        chunk_rows = [{"id": c.id, "props": _flatten_chunk_props(c)} for c in chunks]
        next_pairs = [
            {"prev_id": chunks[i - 1].id, "next_id": chunks[i].id}
            for i in range(1, len(chunks))
        ]
        from .financial_tables import fold

        fact_rows = [
            {
                "id": f.id,
                "metric_id": f"metric:{f.metric.casefold()}",
                "metric_name": f.metric,
                "metric_name_folded": fold(f.metric),
                "chunk_id": f.chunk_id,
                "props": _flatten_fact_props(f),
            }
            for f in facts
        ]

        from .graph import extract_metric_hierarchy_edges, extract_note_links

        note_links = [
            {"fact_id": fid, "chunk_id": cid, "note_ref": ref}
            for fid, cid, ref in extract_note_links(chunks, facts)
        ]
        hierarchy_rows = [
            {
                "child_id": cid,
                "parent_id": pid,
                "child_name": cname,
                "child_name_folded": fold(cname),
                "parent_name": pname,
                "parent_name_folded": fold(pname),
            }
            for cid, pid, cname, pname in extract_metric_hierarchy_edges(facts)
        ]

        def _tx(tx) -> None:
            tx.run(
                """
                MATCH (n)
                WHERE (n:Chunk OR n:Fact)
                  AND (n.document_id = $doc_id OR (:Report {id: $doc_id})-->(n))
                DETACH DELETE n
                """,
                doc_id=document.id,
            )
            tx.run("MATCH (r:Report {id: $doc_id}) DETACH DELETE r", doc_id=document.id)
            tx.run("MERGE (r:Report {id: $doc_id}) SET r += $props", doc_id=document.id, props=report_props)
            if document.ticker:
                ticker = document.ticker.upper()
                tx.run(
                    """
                    MERGE (c:Company {id: $company_id})
                    SET c.kind = 'Company', c.ticker = $ticker
                    WITH c
                    MATCH (r:Report {id: $doc_id})
                    MERGE (c)-[:HAS_REPORT]->(r)
                    """,
                    company_id=f"company:{ticker}",
                    ticker=ticker,
                    doc_id=document.id,
                )
            if document.year:
                tx.run(
                    """
                    MERGE (p:Period {id: $period_id})
                    SET p.kind = 'Period', p.year = $year
                    WITH p
                    MATCH (r:Report {id: $doc_id})
                    MERGE (r)-[:FOR_PERIOD]->(p)
                    """,
                    period_id=f"period:{document.year}",
                    year=int(document.year),
                    doc_id=document.id,
                )
            if chunk_rows:
                tx.run(
                    """
                    UNWIND $rows AS row
                    MATCH (r:Report {id: $doc_id})
                    MERGE (c:Chunk {id: row.id})
                    SET c += row.props
                    MERGE (r)-[:MENTIONS]->(c)
                    """,
                    doc_id=document.id,
                    rows=chunk_rows,
                )
            if next_pairs:
                tx.run(
                    """
                    UNWIND $pairs AS pair
                    MATCH (a:Chunk {id: pair.prev_id}), (b:Chunk {id: pair.next_id})
                    MERGE (a)-[:NEXT]->(b)
                    """,
                    pairs=next_pairs,
                )
            if fact_rows:
                tx.run(
                    """
                    UNWIND $rows AS row
                    MATCH (r:Report {id: $doc_id})
                    MERGE (m:Metric {id: row.metric_id})
                    SET m.kind = 'Metric', m.name = row.metric_name, m.name_folded = row.metric_name_folded
                    MERGE (f:Fact {id: row.id})
                    SET f += row.props
                    MERGE (r)-[:HAS_FACT]->(f)
                    MERGE (f)-[:MEASURES]->(m)
                    WITH f, row
                    OPTIONAL MATCH (c:Chunk {id: row.chunk_id})
                    FOREACH (_ IN CASE WHEN c IS NOT NULL THEN [1] ELSE [] END |
                        MERGE (f)-[:SUPPORTED_BY]->(c)
                    )
                    """,
                    doc_id=document.id,
                    rows=fact_rows,
                )
            if note_links:
                tx.run(
                    """
                    UNWIND $links AS link
                    MATCH (f:Fact {id: link.fact_id}), (c:Chunk {id: link.chunk_id})
                    MERGE (f)-[rel:EXPLAINED_BY]->(c)
                    SET rel.note_ref = link.note_ref
                    """,
                    links=note_links,
                )
            if hierarchy_rows:
                tx.run(
                    """
                    UNWIND $rows AS row
                    MERGE (child:Metric {id: row.child_id})
                    SET child.kind = 'Metric', child.name = row.child_name, child.name_folded = row.child_name_folded
                    MERGE (parent:Metric {id: row.parent_id})
                    SET parent.kind = 'Metric', parent.name = row.parent_name, parent.name_folded = row.parent_name_folded
                    MERGE (child)-[:SUB_ITEM_OF]->(parent)
                    """,
                    rows=hierarchy_rows,
                )
            tx.run(self._PRUNE_ORPHANS_QUERY)

        self._run_write(_tx)

    _PRUNE_ORPHANS_QUERY = """
    MATCH (o)
    WHERE (o:Company OR o:Period OR o:Metric)
      AND COUNT { (o)--() } = 0
    DELETE o
    RETURN count(o) AS cnt
    """

    def prune_orphans(self) -> int:
        """Delete orphaned Company, Period, and Metric nodes with no remaining relationships."""
        def _tx(tx) -> int:
            row = tx.run(self._PRUNE_ORPHANS_QUERY).single()
            return int(row["cnt"]) if row else 0

        return self._run_write(_tx)

    def remove_document(self, document_id: str) -> None:
        def _tx(tx) -> None:
            tx.run(
                """
                MATCH (n)
                WHERE (n:Chunk OR n:Fact)
                  AND (n.document_id = $doc_id OR (:Report {id: $doc_id})-->(n))
                DETACH DELETE n
                """,
                doc_id=document_id,
            )
            tx.run("MATCH (r:Report {id: $doc_id}) DETACH DELETE r", doc_id=document_id)
            tx.run(self._PRUNE_ORPHANS_QUERY)

        self._run_write(_tx)

    def facts_for_chunk(self, chunk_id: str) -> list[FinancialFact]:
        def _tx(tx) -> list[dict[str, Any]]:
            result = tx.run(
                """
                MATCH (f:Fact)
                WHERE (f)-[:SUPPORTED_BY]->(:Chunk {id: $chunk_id}) OR f.chunk_id = $chunk_id
                RETURN DISTINCT properties(f) AS props
                """,
                chunk_id=chunk_id,
            )
            return [row["props"] for row in result.data()]

        return [_node_to_fact(props) for props in self._run_read(_tx)]

    def stats(self) -> tuple[int, int]:
        def _tx(tx) -> tuple[int, int]:
            node_row = tx.run("MATCH (n) RETURN count(n) AS cnt").single()
            edge_row = tx.run("MATCH ()-[r]->() RETURN count(r) AS cnt").single()
            return int(node_row["cnt"] if node_row else 0), int(edge_row["cnt"] if edge_row else 0)

        return self._run_read(_tx)

    def get_report(self, document_id: str) -> dict[str, Any] | None:
        def _tx(tx) -> dict[str, Any] | None:
            row = tx.run(
                "MATCH (r:Report {id: $doc_id}) RETURN properties(r) AS props",
                doc_id=document_id,
            ).single()
            if not row:
                return None
            props = dict(row["props"])
            props.setdefault("id", document_id)
            return props

        return self._run_read(_tx)

    def list_reports(self) -> list[dict[str, Any]]:
        def _tx(tx) -> list[dict[str, Any]]:
            rows = tx.run("MATCH (r:Report) RETURN properties(r) AS props").data()
            return [row["props"] for row in rows]

        reports = []
        for props in self._run_read(_tx):
            source = props.get("source") or ""
            reports.append(
                {
                    "id": props["id"],
                    "name": props.get("name") or (Path(source).name if source else props["id"]),
                    "ticker": props.get("ticker"),
                    "year": props.get("year"),
                    "scope": props.get("scope", "unknown"),
                    "accounting_standard": props.get("accounting_standard", "unknown"),
                }
            )
        return reports

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        def _tx(tx) -> dict[str, Any] | None:
            row = tx.run(
                "MATCH (c:Chunk {id: $chunk_id}) RETURN properties(c) AS props",
                chunk_id=chunk_id,
            ).single()
            if not row:
                return None
            props = dict(row["props"])
            props.setdefault("id", chunk_id)
            return props

        return self._run_read(_tx)

    def get_fact(self, fact_id: str) -> FinancialFact | None:
        def _tx(tx) -> dict[str, Any] | None:
            row = tx.run(
                "MATCH (f:Fact {id: $fact_id}) RETURN properties(f) AS props",
                fact_id=fact_id,
            ).single()
            return dict(row["props"]) if row else None

        props = self._run_read(_tx)
        return _node_to_fact(props) if props else None

    def get_facts(
        self,
        document_id: str,
        *,
        statement: str | None = None,
        metric_code: str | None = None,
    ) -> list[FinancialFact]:
        return [_node_to_fact(p) for p in self.get_fact_dicts(document_id, statement=statement, metric_code=metric_code)]

    def get_fact_dicts(
        self,
        document_id: str,
        *,
        statement: str | None = None,
        metric_code: str | None = None,
    ) -> list[dict[str, Any]]:
        def _tx(tx) -> list[dict[str, Any]]:
            rows = tx.run(
                """
                MATCH (f:Fact {document_id: $doc_id})
                WHERE ($statement IS NULL OR f.statement = $statement)
                  AND ($metric_code IS NULL OR f.metric_code = $metric_code)
                RETURN properties(f) AS props
                """,
                doc_id=document_id,
                statement=statement,
                metric_code=metric_code,
            ).data()
            return [dict(row["props"]) for row in rows]

        return self._run_read(_tx)

    def list_distinct_metrics(
        self,
        document_id: str | None = None,
        *,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        def _tx(tx) -> list[dict[str, Any]]:
            rows = tx.run(
                """
                MATCH (f:Fact)
                WHERE ($doc_id IS NULL OR f.document_id = $doc_id)
                  AND ($ticker IS NULL OR toUpper(coalesce(f.ticker, '')) = toUpper($ticker))
                RETURN DISTINCT
                    f.statement AS statement,
                    f.metric_code AS metric_code,
                    f.metric AS metric,
                    coalesce(f.accounting_standard, 'unknown') AS accounting_standard,
                    coalesce(f.scope, 'unknown') AS scope
                """,
                doc_id=document_id,
                ticker=ticker,
            ).data()
            return [dict(row) for row in rows]

        return self._run_read(_tx)

    def query_structured_facts(
        self,
        document_id: str | None = None,
        *,
        ticker: str | None = None,
        statement: str | None = None,
        metric_code: str | None = None,
        scope: str | None = None,
    ) -> list[FinancialFact]:
        eff_scope = scope if scope in {"consolidated", "separate"} else None

        def _tx(tx) -> list[dict[str, Any]]:
            rows = tx.run(
                """
                MATCH (f:Fact)
                WHERE ($doc_id IS NULL OR f.document_id = $doc_id)
                  AND ($ticker IS NULL OR toUpper(coalesce(f.ticker, '')) = toUpper($ticker))
                  AND ($statement IS NULL OR f.statement = $statement)
                  AND ($metric_code IS NULL OR f.metric_code = $metric_code)
                  AND ($scope IS NULL OR f.scope = $scope)
                RETURN properties(f) AS props
                ORDER BY coalesce(f.period_label, '') DESC, coalesce(f.confidence, 0.0) DESC
                """,
                doc_id=document_id,
                ticker=ticker,
                statement=statement,
                metric_code=str(metric_code) if metric_code is not None else None,
                scope=eff_scope,
            ).data()
            return [dict(row["props"]) for row in rows]

        return [_node_to_fact(p) for p in self._run_read(_tx)]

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
        updates: dict[str, Any] = {}
        if value is not None:
            updates["value"] = float(value)
        if raw_value is not None:
            updates["raw_value"] = raw_value
        if quality is not None:
            updates["quality"] = quality
        if recognition_note is not None:
            updates["recognition_note"] = recognition_note
        if clear_suggestion or (quality == "verified" and suggested_value is None):
            updates["suggested_value"] = None
            updates["suggested_raw_value"] = None
            updates["suggestion_note"] = None
        else:
            if suggested_value is not None:
                updates["suggested_value"] = float(suggested_value)
            if suggested_raw_value is not None:
                updates["suggested_raw_value"] = suggested_raw_value
            if suggestion_note is not None:
                updates["suggestion_note"] = suggestion_note

        def _tx(tx) -> dict[str, Any] | None:
            row = tx.run(
                """
                MATCH (f:Fact {id: $fact_id})
                SET f += $updates
                RETURN properties(f) AS props
                """,
                fact_id=fact_id,
                updates=updates,
            ).single()
            return dict(row["props"]) if row else None

        props = self._run_write(_tx)
        return _node_to_fact(props) if props else None

    def bulk_update_fact_qualities(self, updates: dict[str, str]) -> None:
        if not updates:
            return
        rows = [{"id": fid, "quality": qual} for fid, qual in updates.items()]

        def _tx(tx) -> None:
            tx.run(
                """
                UNWIND $rows AS row
                MATCH (f:Fact {id: row.id})
                SET f.quality = row.quality
                """,
                rows=rows,
            )

        self._run_write(_tx)

    def metric_boost_chunks(
        self,
        query_words: set[str],
        document_id: str | None = None,
        *,
        include_notes: bool = True,
        include_subitems: bool = False,
    ) -> dict[str, float]:
        from .financial_tables import fold

        tokens = sorted({tok for tok in query_words if tok})
        if not tokens:
            return {}

        def _tx(tx) -> list[dict[str, Any]]:
            rows = tx.run(
                """
                MATCH (m:Metric)<-[:MEASURES]-(f:Fact)-[rel:SUPPORTED_BY|EXPLAINED_BY]->(c:Chunk)
                WHERE ($doc_id IS NULL OR f.document_id = $doc_id)
                  AND (m.name_folded IS NULL OR any(tok IN $tokens WHERE m.name_folded CONTAINS tok))
                RETURN m.name AS metric_name, c.id AS chunk_id, type(rel) AS rel_type, 1.0 AS scale
                """,
                doc_id=document_id,
                tokens=tokens,
            ).data()
            if include_subitems:
                sub_rows = tx.run(
                    """
                    MATCH (parent:Metric)<-[:SUB_ITEM_OF]-(child:Metric)<-[:MEASURES]-(f:Fact)-[rel:SUPPORTED_BY|EXPLAINED_BY]->(c:Chunk)
                    WHERE ($doc_id IS NULL OR f.document_id = $doc_id)
                      AND (parent.name_folded IS NULL OR any(tok IN $tokens WHERE parent.name_folded CONTAINS tok))
                    RETURN parent.name AS metric_name, c.id AS chunk_id, type(rel) AS rel_type, 0.7 AS scale
                    """,
                    doc_id=document_id,
                    tokens=tokens,
                ).data()
                rows.extend(sub_rows)
            return rows

        boosts: dict[str, float] = {}
        for row in self._run_read(_tx):
            metric_name = row.get("metric_name") or ""
            chunk_id = row.get("chunk_id")
            rel_type = row.get("rel_type") or "SUPPORTED_BY"
            scale = float(row.get("scale") or 1.0)
            if not metric_name or not chunk_id:
                continue
            if rel_type == "EXPLAINED_BY" and not include_notes:
                continue
            words = set(fold(metric_name).split())
            match = len(words & query_words) / max(len(words), 1)
            if match >= 0.6:
                weight = 0.45 if rel_type == "EXPLAINED_BY" else 0.35
                boosts[chunk_id] = boosts.get(chunk_id, 0.0) + weight * match * scale
        return boosts

    def note_boost_chunks(
        self, query_words: set[str], document_id: str | None = None
    ) -> dict[str, float]:
        from .financial_tables import fold

        tokens = sorted({tok for tok in query_words if tok})
        if not tokens:
            return {}

        def _tx(tx) -> list[dict[str, Any]]:
            return tx.run(
                """
                MATCH (m:Metric)<-[:MEASURES]-(f:Fact)-[:EXPLAINED_BY]->(c:Chunk)
                WHERE ($doc_id IS NULL OR f.document_id = $doc_id)
                  AND (m.name_folded IS NULL OR any(tok IN $tokens WHERE m.name_folded CONTAINS tok))
                RETURN m.name AS metric_name, c.id AS chunk_id
                """,
                doc_id=document_id,
                tokens=tokens,
            ).data()

        boosts: dict[str, float] = {}
        for row in self._run_read(_tx):
            metric_name = row.get("metric_name") or ""
            chunk_id = row.get("chunk_id")
            if not metric_name or not chunk_id:
                continue
            words = set(fold(metric_name).split())
            match = len(words & query_words) / max(len(words), 1)
            if match >= 0.5:
                boosts[chunk_id] = boosts.get(chunk_id, 0.0) + 0.45 * match
        return boosts

    def linked_context_chunk_ids(
        self, chunk_ids: list[str], document_id: str | None = None, limit: int = 3
    ) -> list[str]:
        """Return 1-hop EXPLAINED_BY / SUPPORTED_BY sibling chunk IDs (note <-> table)."""
        seed_order = [cid for cid in chunk_ids if cid]
        if not seed_order or limit <= 0:
            return []
        rank = {cid: idx for idx, cid in enumerate(seed_order)}

        def _tx(tx) -> list[dict[str, Any]]:
            rows = tx.run(
                """
                MATCH (src:Chunk)<-[:SUPPORTED_BY]-(f:Fact)-[:EXPLAINED_BY]->(dst:Chunk)
                WHERE src.id IN $chunk_ids
                  AND ($doc_id IS NULL OR (f.document_id = $doc_id AND dst.document_id = $doc_id))
                  AND NOT dst.id IN $chunk_ids
                RETURN src.id AS src_id, dst.id AS dst_id, 0 AS direction
                """,
                chunk_ids=seed_order,
                doc_id=document_id,
            ).data()
            rows.extend(
                tx.run(
                    """
                    MATCH (src:Chunk)<-[:EXPLAINED_BY]-(f:Fact)-[:SUPPORTED_BY]->(dst:Chunk)
                    WHERE src.id IN $chunk_ids
                      AND ($doc_id IS NULL OR (f.document_id = $doc_id AND dst.document_id = $doc_id))
                      AND NOT dst.id IN $chunk_ids
                    RETURN src.id AS src_id, dst.id AS dst_id, 1 AS direction
                    """,
                    chunk_ids=seed_order,
                    doc_id=document_id,
                ).data()
            )
            return rows

        candidates: list[tuple[int, int, str]] = []
        for row in self._run_read(_tx):
            src_id = row.get("src_id")
            dst_id = row.get("dst_id")
            if not src_id or not dst_id or dst_id in rank:
                continue
            candidates.append(
                (rank.get(src_id, len(seed_order)), int(row.get("direction", 0)), dst_id)
            )
        candidates.sort()
        seen: set[str] = set()
        result: list[str] = []
        for _, _, dst_id in candidates:
            if dst_id in seen:
                continue
            seen.add(dst_id)
            result.append(dst_id)
            if len(result) >= limit:
                break
        return result

    def export_document(self, document_id: str, limit: int = 250) -> dict[str, Any] | None:
        clamped = min(max(limit, 1), 1000)

        def _tx(tx) -> dict[str, Any] | None:
            report_row = tx.run(
                "MATCH (r:Report {id: $doc_id}) RETURN properties(r) AS props",
                doc_id=document_id,
            ).single()
            if not report_row:
                return None

            owned_rows = tx.run(
                """
                MATCH (r:Report {id: $doc_id})
                OPTIONAL MATCH (r)-[:MENTIONS|HAS_FACT]->(direct)
                OPTIONAL MATCH (owned_by_prop)
                WHERE (owned_by_prop:Fact OR owned_by_prop:Chunk)
                  AND owned_by_prop.document_id = $doc_id
                WITH collect(DISTINCT r) + collect(DISTINCT direct) + collect(DISTINCT owned_by_prop) AS base_nodes
                UNWIND base_nodes AS n
                WITH DISTINCT n WHERE n IS NOT NULL
                OPTIONAL MATCH (n)-[rel]-(neighbor)
                WHERE neighbor:Metric OR neighbor:Company OR neighbor:Period
                WITH collect(DISTINCT n) + collect(DISTINCT neighbor) AS all_nodes
                UNWIND all_nodes AS item
                WITH DISTINCT item WHERE item IS NOT NULL
                RETURN properties(item) AS props
                """,
                doc_id=document_id,
            ).data()

            all_props = {row["props"]["id"]: dict(row["props"]) for row in owned_rows}
            ordered_ids = sorted(
                all_props,
                key=lambda nid: (
                    nid != document_id,
                    all_props[nid].get("kind", ""),
                    nid,
                ),
            )
            selected_ids = ordered_ids[:clamped]
            selected_set = set(selected_ids)
            nodes = [
                {k: v for k, v in all_props[nid].items() if k != "source"}
                for nid in selected_ids
            ]

            edge_rows = tx.run(
                """
                MATCH (a)-[rel]->(b)
                WHERE a.id IN $ids AND b.id IN $ids
                RETURN a.id AS source, b.id AS target, type(rel) AS relation
                """,
                ids=selected_ids,
            ).data()
            edges = [
                {"source": e["source"], "target": e["target"], "relation": e["relation"]}
                for e in edge_rows
                if e["source"] in selected_set and e["target"] in selected_set
            ]
            return {
                "nodes": nodes,
                "edges": edges,
                "total_nodes": len(all_props),
                "truncated": len(selected_ids) < len(all_props),
            }

        return self._run_read(_tx)

    def export(self, limit: int = 500) -> GraphExport:
        def _tx(tx) -> GraphExport:
            node_rows = tx.run(
                "MATCH (n) RETURN properties(n) AS props LIMIT $limit",
                limit=limit,
            ).data()
            nodes = [dict(row["props"]) for row in node_rows]
            ids = [n["id"] for n in nodes if "id" in n]
            edges: list[dict[str, Any]] = []
            if ids:
                edge_rows = tx.run(
                    """
                    MATCH (a)-[rel]->(b)
                    WHERE a.id IN $ids AND b.id IN $ids
                    RETURN a.id AS source, b.id AS target, type(rel) AS relation
                    LIMIT $limit
                    """,
                    ids=ids,
                    limit=limit,
                ).data()
                edges = [
                    {"source": e["source"], "target": e["target"], "relation": e["relation"]}
                    for e in edge_rows
                ]
            return GraphExport(nodes=nodes, edges=edges)

        return self._run_read(_tx)
