from __future__ import annotations

import os
from typing import Any, Self

import pytest
from fastapi.testclient import TestClient

from financial_rag import api
from financial_rag.config import Settings
from financial_rag.graph import KnowledgeGraph
from financial_rag.models import Chunk, Document, FinancialFact, TableCell
from financial_rag.neo4j_graph import Neo4jKnowledgeGraph, _flatten_chunk_props
from financial_rag.service import FinancialRAGService


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]] | None = None):
        self._rows = rows or []

    def data(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class _FakeTx:
    def __init__(self, driver: _FakeDriver):
        self.driver = driver

    def _linked_chunk_rows(
        self, params: dict[str, Any], in_rel: str, out_rel: str, direction: int
    ) -> list[dict[str, Any]]:
        seeds = set(params.get("chunk_ids") or [])
        doc_id = params.get("doc_id")
        rows: list[dict[str, Any]] = []
        for f_id, src_id, rel_in in self.driver.edges:
            if rel_in != in_rel or src_id not in seeds:
                continue
            f_props = self.driver.nodes.get(f_id, {})
            if doc_id is not None and f_props.get("document_id") != doc_id:
                continue
            for out_f, dst_id, rel_out in self.driver.edges:
                if out_f != f_id or rel_out != out_rel or dst_id in seeds:
                    continue
                d_props = self.driver.nodes.get(dst_id, {})
                if doc_id is not None and d_props.get("document_id") != doc_id:
                    continue
                rows.append({"src_id": src_id, "dst_id": dst_id, "direction": direction})
        return rows

    def run(self, query: str, **params: Any) -> _FakeResult:
        q = " ".join(query.split())
        self.driver.queries.append((q, params))

        if q.startswith(("CREATE CONSTRAINT", "CREATE INDEX")):
            return _FakeResult()

        if "DETACH DELETE n" in q:
            doc_id = params["doc_id"]
            to_delete = {
                nid
                for nid, props in self.driver.nodes.items()
                if props.get("kind") in {"Chunk", "Fact"}
                and (
                    props.get("document_id") == doc_id
                    or any(
                        src == doc_id and dst == nid for src, dst, _ in self.driver.edges
                    )
                )
            }
            for nid in to_delete:
                self.driver.nodes.pop(nid, None)
            self.driver.edges = [
                e for e in self.driver.edges if e[0] not in to_delete and e[1] not in to_delete
            ]
            return _FakeResult()

        if q == "MATCH (r:Report {id: $doc_id}) DETACH DELETE r":
            doc_id = params["doc_id"]
            self.driver.nodes.pop(doc_id, None)
            self.driver.edges = [
                e for e in self.driver.edges if e[0] != doc_id and e[1] != doc_id
            ]
            return _FakeResult()

        if "COUNT { (o)--() } = 0" in q:
            connected = {s for s, _, _ in self.driver.edges} | {t for _, t, _ in self.driver.edges}
            orphans = [
                nid
                for nid, props in list(self.driver.nodes.items())
                if props.get("kind") in {"Company", "Period", "Metric"} and nid not in connected
            ]
            for nid in orphans:
                self.driver.nodes.pop(nid, None)
            return _FakeResult([{"cnt": len(orphans)}])

        if q.startswith("MERGE (r:Report"):
            self.driver.nodes[params["doc_id"]] = dict(params["props"])
            return _FakeResult()

        if q.startswith("MERGE (c:Company"):
            cid = params["company_id"]
            self.driver.nodes[cid] = {"id": cid, "kind": "Company", "ticker": params["ticker"]}
            self.driver.add_edge(cid, params["doc_id"], "HAS_REPORT")
            return _FakeResult()

        if q.startswith("MERGE (p:Period"):
            pid = params["period_id"]
            self.driver.nodes[pid] = {"id": pid, "kind": "Period", "year": params["year"]}
            self.driver.add_edge(params["doc_id"], pid, "FOR_PERIOD")
            return _FakeResult()

        if "MERGE (c:Chunk {id: row.id})" in q:
            doc_id = params["doc_id"]
            for row in params["rows"]:
                self.driver.nodes[row["id"]] = dict(row["props"])
                self.driver.add_edge(doc_id, row["id"], "MENTIONS")
            return _FakeResult()

        if "MERGE (a)-[:NEXT]->(b)" in q:
            for pair in params["pairs"]:
                self.driver.add_edge(pair["prev_id"], pair["next_id"], "NEXT")
            return _FakeResult()

        if "MERGE (f:Fact {id: row.id})" in q:
            doc_id = params["doc_id"]
            for row in params["rows"]:
                self.driver.nodes[row["metric_id"]] = {
                    "id": row["metric_id"],
                    "kind": "Metric",
                    "name": row["metric_name"],
                    "name_folded": row.get("metric_name_folded"),
                }
                self.driver.nodes[row["id"]] = dict(row["props"])
                self.driver.add_edge(doc_id, row["id"], "HAS_FACT")
                self.driver.add_edge(row["id"], row["metric_id"], "MEASURES")
                if row["chunk_id"] in self.driver.nodes:
                    self.driver.add_edge(row["id"], row["chunk_id"], "SUPPORTED_BY")
            return _FakeResult()

        if "WHERE (f)-[:SUPPORTED_BY]->(:Chunk {id: $chunk_id})" in q:
            cid = params["chunk_id"]
            supported = {
                src
                for src, dst, rel in self.driver.edges
                if dst == cid and rel == "SUPPORTED_BY"
            }
            rows = [
                {"props": dict(props)}
                for nid, props in self.driver.nodes.items()
                if props.get("kind") == "Fact"
                and (nid in supported or props.get("chunk_id") == cid)
            ]
            return _FakeResult(rows)

        if q == "MATCH (n) RETURN count(n) AS cnt":
            return _FakeResult([{"cnt": len(self.driver.nodes)}])

        if q == "MATCH ()-[r]->() RETURN count(r) AS cnt":
            return _FakeResult([{"cnt": len(self.driver.edges)}])

        if q == "MATCH (r:Report {id: $doc_id}) RETURN properties(r) AS props":
            props = self.driver.nodes.get(params["doc_id"])
            if props and props.get("kind") == "Report":
                return _FakeResult([{"props": dict(props)}])
            return _FakeResult()

        if q == "MATCH (r:Report) RETURN properties(r) AS props":
            return _FakeResult(
                [
                    {"props": dict(props)}
                    for props in self.driver.nodes.values()
                    if props.get("kind") == "Report"
                ]
            )

        if q == "MATCH (c:Chunk {id: $chunk_id}) RETURN properties(c) AS props":
            props = self.driver.nodes.get(params["chunk_id"])
            if props and props.get("kind") == "Chunk":
                return _FakeResult([{"props": dict(props)}])
            return _FakeResult()

        if q == "MATCH (f:Fact {id: $fact_id}) RETURN properties(f) AS props":
            props = self.driver.nodes.get(params["fact_id"])
            if props and props.get("kind") == "Fact":
                return _FakeResult([{"props": dict(props)}])
            return _FakeResult()

        if "MATCH (f:Fact {document_id: $doc_id})" in q:
            rows = []
            for props in self.driver.nodes.values():
                if props.get("kind") != "Fact" or props.get("document_id") != params["doc_id"]:
                    continue
                if params["statement"] is not None and props.get("statement") != params["statement"]:
                    continue
                if (
                    params["metric_code"] is not None
                    and props.get("metric_code") != params["metric_code"]
                ):
                    continue
                rows.append({"props": dict(props)})
            return _FakeResult(rows)

        if "SET f += $updates" in q:
            props = self.driver.nodes.get(params["fact_id"])
            if not props or props.get("kind") != "Fact":
                return _FakeResult()
            props.update(params["updates"])
            return _FakeResult([{"props": dict(props)}])

        if "SET f.quality = row.quality" in q:
            for row in params["rows"]:
                props = self.driver.nodes.get(row["id"])
                if props and props.get("kind") == "Fact":
                    props["quality"] = row["quality"]
            return _FakeResult()

        if "MATCH (m:Metric)<-[:MEASURES]-(f:Fact)-[rel:SUPPORTED_BY|EXPLAINED_BY]->(c:Chunk)" in q:
            doc_id = params["doc_id"]
            tokens = params.get("tokens") or []
            rows = []
            for f_id, m_id, rel in self.driver.edges:
                if rel != "MEASURES":
                    continue
                f_props = self.driver.nodes.get(f_id, {})
                if doc_id is not None and f_props.get("document_id") != doc_id:
                    continue
                m_props = self.driver.nodes.get(m_id, {})
                m_folded = m_props.get("name_folded")
                if m_folded is not None and not any(tok in m_folded for tok in tokens):
                    continue
                for src, c_id, rel2 in self.driver.edges:
                    if src == f_id and rel2 in {"SUPPORTED_BY", "EXPLAINED_BY"}:
                        rows.append(
                            {
                                "metric_name": m_props.get("name"),
                                "chunk_id": c_id,
                                "rel_type": rel2,
                                "scale": 1.0,
                            }
                        )
            return _FakeResult(rows)

        if "MATCH (parent:Metric)<-[:SUB_ITEM_OF]-(child:Metric)" in q:
            doc_id = params["doc_id"]
            tokens = params.get("tokens") or []
            rows = []
            for child_id, parent_id, rel in self.driver.edges:
                if rel != "SUB_ITEM_OF":
                    continue
                p_props = self.driver.nodes.get(parent_id, {})
                p_folded = p_props.get("name_folded")
                if p_folded is not None and not any(tok in p_folded for tok in tokens):
                    continue
                for f_id, m_id, mrel in self.driver.edges:
                    if m_id != child_id or mrel != "MEASURES":
                        continue
                    f_props = self.driver.nodes.get(f_id, {})
                    if doc_id is not None and f_props.get("document_id") != doc_id:
                        continue
                    for src, c_id, rel2 in self.driver.edges:
                        if src == f_id and rel2 in {"SUPPORTED_BY", "EXPLAINED_BY"}:
                            rows.append(
                                {
                                    "metric_name": p_props.get("name"),
                                    "chunk_id": c_id,
                                    "rel_type": rel2,
                                    "scale": 0.7,
                                }
                            )
            return _FakeResult(rows)

        if "MATCH (m:Metric)<-[:MEASURES]-(f:Fact)-[:EXPLAINED_BY]->(c:Chunk)" in q:
            doc_id = params["doc_id"]
            tokens = params.get("tokens") or []
            rows = []
            for f_id, m_id, rel in self.driver.edges:
                if rel != "MEASURES":
                    continue
                f_props = self.driver.nodes.get(f_id, {})
                if doc_id is not None and f_props.get("document_id") != doc_id:
                    continue
                m_props = self.driver.nodes.get(m_id, {})
                m_folded = m_props.get("name_folded")
                if m_folded is not None and not any(tok in m_folded for tok in tokens):
                    continue
                for src, c_id, rel2 in self.driver.edges:
                    if src == f_id and rel2 == "EXPLAINED_BY":
                        rows.append({"metric_name": m_props.get("name"), "chunk_id": c_id})
            return _FakeResult(rows)

        if "MATCH (src:Chunk)<-[:SUPPORTED_BY]-(f:Fact)-[:EXPLAINED_BY]->(dst:Chunk)" in q:
            return _FakeResult(self._linked_chunk_rows(params, "SUPPORTED_BY", "EXPLAINED_BY", 0))

        if "MATCH (src:Chunk)<-[:EXPLAINED_BY]-(f:Fact)-[:SUPPORTED_BY]->(dst:Chunk)" in q:
            return _FakeResult(self._linked_chunk_rows(params, "EXPLAINED_BY", "SUPPORTED_BY", 1))

        if "MERGE (f)-[rel:EXPLAINED_BY]->(c)" in q:
            for link in params["links"]:
                if (link["fact_id"], link["chunk_id"], "EXPLAINED_BY") not in self.driver.edges:
                    self.driver.edges.append((link["fact_id"], link["chunk_id"], "EXPLAINED_BY"))
            return _FakeResult()

        if "MERGE (child)-[:SUB_ITEM_OF]->(parent)" in q:
            for row in params["rows"]:
                self.driver.nodes.setdefault(
                    row["child_id"],
                    {
                        "id": row["child_id"],
                        "kind": "Metric",
                        "name": row["child_name"],
                        "name_folded": row.get("child_name_folded"),
                    },
                )
                self.driver.nodes.setdefault(
                    row["parent_id"],
                    {
                        "id": row["parent_id"],
                        "kind": "Metric",
                        "name": row["parent_name"],
                        "name_folded": row.get("parent_name_folded"),
                    },
                )
                if (row["child_id"], row["parent_id"], "SUB_ITEM_OF") not in self.driver.edges:
                    self.driver.edges.append((row["child_id"], row["parent_id"], "SUB_ITEM_OF"))
            return _FakeResult()

        if "OPTIONAL MATCH (r)-[:MENTIONS|HAS_FACT]->(direct)" in q:
            doc_id = params["doc_id"]
            owned = {
                nid
                for nid, props in self.driver.nodes.items()
                if nid == doc_id
                or props.get("document_id") == doc_id
                or (
                    props.get("kind") in {"Fact", "Chunk"}
                    and any(s == doc_id and t == nid for s, t, _ in self.driver.edges)
                )
            }
            related = set(owned)
            for s, t, _ in self.driver.edges:
                if s in owned and self.driver.nodes.get(t, {}).get("kind") in {
                    "Metric",
                    "Company",
                    "Period",
                }:
                    related.add(t)
                if t in owned and self.driver.nodes.get(s, {}).get("kind") in {
                    "Metric",
                    "Company",
                    "Period",
                }:
                    related.add(s)
            return _FakeResult([{"props": dict(self.driver.nodes[nid])} for nid in related])

        if "WHERE a.id IN $ids AND b.id IN $ids" in q:
            ids = set(params["ids"])
            rows = [
                {"source": s, "target": t, "relation": r}
                for s, t, r in self.driver.edges
                if s in ids and t in ids
            ]
            if "limit" in params:
                rows = rows[: params["limit"]]
            return _FakeResult(rows)

        if q == "MATCH (n) RETURN properties(n) AS props LIMIT $limit":
            return _FakeResult(
                [{"props": dict(p)} for p in list(self.driver.nodes.values())[: params["limit"]]]
            )

        raise AssertionError(f"Unhandled query in fake Neo4j driver: {q}")


class _FakeSession:
    def __init__(self, driver: _FakeDriver):
        self.driver = driver

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        return None

    def execute_read(self, fn):
        return fn(_FakeTx(self.driver))

    def execute_write(self, fn):
        return fn(_FakeTx(self.driver))


class _FakeDriver:
    def __init__(self):
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[tuple[str, str, str]] = []
        self.queries: list[tuple[str, dict[str, Any]]] = []

    def add_edge(self, src: str, dst: str, rel: str) -> None:
        edge = (src, dst, rel)
        if edge not in self.edges:
            self.edges.append(edge)

    def session(self, database: str = "neo4j") -> _FakeSession:
        return _FakeSession(self)

    def close(self) -> None:
        return None


def _sample_bundle():
    doc = Document(
        id="doc-vnm-2026",
        source="/tmp/vnm_2026.pdf",
        name="VNM Q1 2026",
        ticker="vnm",
        year=2026,
        scope="consolidated",
        pages=[],
    )
    chunks = [
        Chunk(
            id="chk-1",
            document_id=doc.id,
            source=doc.source,
            page=1,
            text="Doanh thu thuần quý 1 năm 2026 đạt 15.000 tỷ đồng",
            ticker="VNM",
            year=2026,
            table=[["Chỉ tiêu", "Q1/2026"], ["Doanh thu thuần", "15.000"]],
            table_unit="tỷ",
            scope="consolidated",
            bbox=[10.0, 20.0, 300.0, 80.0],
            financial_rows=[{"metric": "Doanh thu thuần", "value": 15000.0}],
            table_cells=[
                TableCell(row=0, col=0, text="Chỉ tiêu", bbox=[10.0, 20.0, 100.0, 40.0])
            ],
            chart_points=[{"label": "Q1/2026", "value": 15000.0}],
        ),
        Chunk(
            id="chk-2",
            document_id=doc.id,
            source=doc.source,
            page=2,
            text="Thuyết minh chính sách ghi nhận doanh thu",
            ticker="VNM",
            year=2026,
            scope="consolidated",
        ),
    ]
    facts = [
        FinancialFact(
            id="fact-1",
            document_id=doc.id,
            chunk_id="chk-1",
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
            bbox=[10.0, 20.0, 300.0, 80.0],
            confidence=0.95,
            quality="unverified",
        )
    ]
    return doc, chunks, facts


def test_flatten_chunk_props_excludes_nested_fields():
    _, chunks, _ = _sample_bundle()
    props = _flatten_chunk_props(chunks[0])
    assert props["id"] == "chk-1"
    assert props["kind"] == "Chunk"
    assert props["bbox"] == [10.0, 20.0, 300.0, 80.0]
    for nested_key in ("table", "financial_rows", "table_cells", "chart_points"):
        assert nested_key not in props


def test_neo4j_requires_password():
    with pytest.raises(ValueError, match="NEO4J_PASSWORD"):
        Neo4jKnowledgeGraph(uri="bolt://127.0.0.1:7687", user="neo4j", password=None)


def test_neo4j_graph_interface_roundtrip_and_parity(tmp_path):
    doc, chunks, facts = _sample_bundle()
    fake = _FakeDriver()
    neo = Neo4jKnowledgeGraph("bolt://127.0.0.1:7687", "neo4j", "secret", driver=fake)
    nx_graph = KnowledgeGraph(tmp_path / "graph.json")

    neo.add_document(doc, chunks, facts)
    nx_graph.add_document(doc, chunks, facts)

    assert neo.stats() == nx_graph.stats()
    assert neo.get_report(doc.id)["ticker"] == "vnm"
    assert neo.get_report("missing") is None
    assert [r["id"] for r in neo.list_reports()] == [doc.id]
    assert neo.get_chunk("chk-1")["page"] == 1
    assert neo.get_fact("fact-1").metric_code == "10"
    assert len(neo.get_facts(doc.id, statement="income", metric_code="10")) == 1
    assert [f.id for f in neo.facts_for_chunk("chk-1")] == ["fact-1"]

    assert neo.metric_boost_chunks({"doanh", "thu", "thuan"}, document_id=doc.id) == pytest.approx(
        nx_graph.metric_boost_chunks({"doanh", "thu", "thuan"}, document_id=doc.id)
    )

    updated = neo.update_fact("fact-1", value=16000.0, raw_value="16.000", quality="verified")
    assert updated is not None and updated.value == 16000.0 and updated.quality == "verified"
    neo.bulk_update_fact_qualities({"fact-1": "consistent"})
    assert neo.get_fact("fact-1").quality == "consistent"

    exported_doc = neo.export_document(doc.id, limit=250)
    assert exported_doc is not None
    assert exported_doc["total_nodes"] == 7
    assert exported_doc["truncated"] is False
    assert all("source" not in node for node in exported_doc["nodes"])
    assert len(exported_doc["edges"]) == len(nx_graph.export_document(doc.id, limit=250)["edges"])
    truncated_neo = neo.export_document(doc.id, limit=4)
    truncated_nx = nx_graph.export_document(doc.id, limit=4)
    assert truncated_neo is not None and truncated_nx is not None
    assert [n["id"] for n in truncated_neo["nodes"]] == [n["id"] for n in truncated_nx["nodes"]]
    assert truncated_neo["truncated"] is True
    assert truncated_neo["nodes"][0]["kind"] == "Report"

    full_export = neo.export(limit=100)
    assert len(full_export.nodes) == 7

    neo.remove_document(doc.id)
    assert neo.get_report(doc.id) is None
    assert neo.get_facts(doc.id) == []
    assert neo.stats() == (0, 0)
    nx_graph.remove_document(doc.id)
    assert nx_graph.stats() == (0, 0)


def test_noise_metric_filtering():
    from financial_rag.extraction import FinancialFactExtractor, is_noise_metric
    from financial_rag.table_facts import extract_facts_from_structured_table

    assert is_noise_metric("Digitally signed by CÔNG TY CỔ PHẦN THẾ GIỚI SỐ Date")
    assert not is_noise_metric("Doanh thu thuần")

    noisy_chunk = Chunk(
        id="chk-noise",
        document_id="doc-1",
        source="x.pdf",
        page=1,
        text="Digitally signed by CONG TY A Date: 2026.\nDoanh thu thuần đạt 500 tỷ.",
        year=2026,
    )
    facts = FinancialFactExtractor().extract(noisy_chunk)
    assert [f.metric for f in facts] == ["Doanh thu thuần"]

    st_chunk = Chunk(
        id="chk-st-noise",
        document_id="doc-1",
        source="x.pdf",
        page=2,
        text="Bảng",
        table=[
            ["Chỉ tiêu", "2026"],
            ["Digitally signed by CONG TY A Date", "100"],
            ["Lợi nhuận gộp", "250"],
        ],
        table_unit="tỷ VND",
        extraction_method="ocr",
        table_structure_engine="slanet_plus",
    )
    st_facts = extract_facts_from_structured_table(st_chunk)
    assert [f.metric for f in st_facts] == ["Lợi nhuận gộp"]


def test_health_exposes_graph_backend(tmp_path, monkeypatch):
    service = FinancialRAGService(Settings(data_dir=tmp_path / "data", ocr_enabled=False))
    monkeypatch.setattr(api, "service", service)
    with TestClient(api.app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["graph_backend"] == "networkx"


def test_neo4j_name_folded_index_and_token_prefilter_parity_with_networkx(tmp_path):
    fake = _FakeDriver()
    neo = Neo4jKnowledgeGraph("bolt://127.0.0.1:7687", "neo4j", "secret", driver=fake)
    nx_graph = KnowledgeGraph(tmp_path / "graph.json")

    assert any(
        "metric_name_folded_idx" in query for query, _ in fake.queries
    )

    doc = Document(
        id="doc-hierarchy",
        source="h.pdf",
        name="H",
        ticker="VNM",
        year=2026,
        scope="consolidated",
        pages=[],
    )
    chunks = [
        Chunk(id="chk-parent", document_id=doc.id, source="h.pdf", page=3, text="Tài sản ngắn hạn 500"),
        Chunk(id="chk-inv", document_id=doc.id, source="h.pdf", page=3, text="Hàng tồn kho 120"),
        Chunk(
            id="chk-note",
            document_id=doc.id,
            source="h.pdf",
            page=15,
            text="V.10 Hàng tồn kho chi tiết nguyên vật liệu",
            note_ref="V.10",
        ),
    ]
    facts = [
        FinancialFact(
            id="f-parent",
            document_id=doc.id,
            chunk_id="chk-parent",
            source="h.pdf",
            page=3,
            metric="Tài sản ngắn hạn",
            metric_code="100",
            statement="balance",
            value=500.0,
            raw_value="500",
            confidence=0.9,
        ),
        FinancialFact(
            id="f-inv",
            document_id=doc.id,
            chunk_id="chk-inv",
            source="h.pdf",
            page=3,
            metric="Hàng tồn kho",
            metric_code="140",
            statement="balance",
            value=120.0,
            raw_value="120",
            confidence=0.9,
            note_ref="V.10",
        ),
    ]

    neo.add_document(doc, chunks, facts)
    nx_graph.add_document(doc, chunks, facts)

    assert fake.nodes["metric:hàng tồn kho"]["name_folded"] == "hang ton kho"
    assert fake.nodes["metric:tài sản ngắn hạn"]["name_folded"] == "tai san ngan han"

    for words in ({"hang", "ton", "kho"}, {"tai", "san", "ngan", "han"}):
        assert neo.metric_boost_chunks(
            words, document_id=doc.id, include_notes=True, include_subitems=True
        ) == pytest.approx(
            nx_graph.metric_boost_chunks(
                words, document_id=doc.id, include_notes=True, include_subitems=True
            )
        )
        assert neo.note_boost_chunks(words, document_id=doc.id) == pytest.approx(
            nx_graph.note_boost_chunks(words, document_id=doc.id)
        )

    # Verify $tokens prefilter is passed and legacy Metric nodes without name_folded still match.
    fake.nodes["metric:hàng tồn kho"].pop("name_folded", None)
    assert neo.note_boost_chunks({"hang", "ton", "kho"}, document_id=doc.id) == pytest.approx(
        nx_graph.note_boost_chunks({"hang", "ton", "kho"}, document_id=doc.id)
    )
    assert any("tokens" in params for query, params in fake.queries if "name_folded" in query)

    # Verify linked_context_chunk_ids parity (bidirectional 1-hop EXPLAINED_BY <-> SUPPORTED_BY).
    assert neo.linked_context_chunk_ids(["chk-inv"], document_id=doc.id) == (
        nx_graph.linked_context_chunk_ids(["chk-inv"], document_id=doc.id)
    ) == ["chk-note"]
    assert neo.linked_context_chunk_ids(["chk-note"], document_id=doc.id) == (
        nx_graph.linked_context_chunk_ids(["chk-note"], document_id=doc.id)
    ) == ["chk-inv"]
    assert neo.linked_context_chunk_ids(["chk-inv"], document_id="other-doc") == []


@pytest.mark.skipif(
    not (os.getenv("NEO4J_TEST_URI") and os.getenv("NEO4J_TEST_PASSWORD")),
    reason="Set NEO4J_TEST_URI and NEO4J_TEST_PASSWORD to run live Neo4j integration test.",
)
def test_live_neo4j_roundtrip():
    doc, chunks, facts = _sample_bundle()
    neo = Neo4jKnowledgeGraph(
        uri=os.environ["NEO4J_TEST_URI"],
        user=os.getenv("NEO4J_TEST_USER", "neo4j"),
        password=os.environ["NEO4J_TEST_PASSWORD"],
        database=os.getenv("NEO4J_TEST_DATABASE", "neo4j"),
    )
    try:
        neo.add_document(doc, chunks, facts)
        assert neo.get_report(doc.id) is not None
        assert len(neo.get_facts(doc.id)) == 1
    finally:
        neo.remove_document(doc.id)
        neo.close()
