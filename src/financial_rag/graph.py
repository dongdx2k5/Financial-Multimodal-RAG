import json
from pathlib import Path
from typing import Any

import networkx as nx

from .models import Chunk, Document, FinancialFact, GraphExport
from .storage import atomic_json


class KnowledgeGraph:
    backend_name: str = "networkx"

    def __init__(self, path: Path):
        self.path = path
        self.graph = nx.MultiDiGraph()
        self.load()

    def load(self) -> None:
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            self.graph = nx.node_link_graph(payload, edges="edges")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = nx.node_link_data(self.graph, edges="edges")
        atomic_json(self.path, payload)

    def add_document(
        self, document: Document, chunks: list[Chunk], facts: list[FinancialFact]
    ) -> None:
        if document.id in self.graph:
            # Replace only this report's derived nodes after parser improvements.
            owned = [
                n
                for n, a in self.graph.nodes(data=True)
                if a.get("kind") in {"Chunk", "Fact"}
                and (a.get("document_id") == document.id or self.graph.has_edge(document.id, n))
            ]
            self.graph.remove_nodes_from(owned + [document.id])
        self.graph.add_node(
            document.id,
            kind="Report",
            source=document.source,
            ticker=document.ticker,
            year=document.year,
            name=document.name,
            scope=document.scope,
        )
        if document.ticker:
            company_id = f"company:{document.ticker.upper()}"
            self.graph.add_node(company_id, kind="Company", ticker=document.ticker.upper())
            self.graph.add_edge(company_id, document.id, relation="HAS_REPORT")
        if document.year:
            period_id = f"period:{document.year}"
            self.graph.add_node(period_id, kind="Period", year=document.year)
            self.graph.add_edge(document.id, period_id, relation="FOR_PERIOD")
        previous_id = None
        for chunk in chunks:
            self.graph.add_node(chunk.id, kind="Chunk", **chunk.model_dump(exclude={"id"}))
            self.graph.add_edge(document.id, chunk.id, relation="MENTIONS")
            if previous_id:
                self.graph.add_edge(previous_id, chunk.id, relation="NEXT")
            previous_id = chunk.id
        for fact in facts:
            metric_id = f"metric:{fact.metric.casefold()}"
            self.graph.add_node(metric_id, kind="Metric", name=fact.metric)
            self.graph.add_node(fact.id, kind="Fact", **fact.model_dump(exclude={"id"}))
            self.graph.add_edge(document.id, fact.id, relation="HAS_FACT")
            self.graph.add_edge(fact.id, metric_id, relation="MEASURES")
            self.graph.add_edge(fact.id, fact.chunk_id, relation="SUPPORTED_BY")
        self.prune_orphans(save=False)
        self.save()

    def prune_orphans(self, *, save: bool = True) -> int:
        orphans = [
            node
            for node, attrs in self.graph.nodes(data=True)
            if attrs.get("kind") in {"Company", "Period", "Metric"}
            and self.graph.degree(node) == 0
        ]
        if orphans:
            self.graph.remove_nodes_from(orphans)
            if save:
                self.save()
        return len(orphans)

    def remove_document(self, document_id: str) -> None:
        if document_id in self.graph:
            owned = [
                n
                for n, a in self.graph.nodes(data=True)
                if a.get("kind") in {"Chunk", "Fact"}
                and (a.get("document_id") == document_id or self.graph.has_edge(document_id, n))
            ]
            self.graph.remove_nodes_from(owned + [document_id])
            self.prune_orphans(save=False)
            self.save()

    def facts_for_chunk(self, chunk_id: str) -> list[FinancialFact]:
        result = []
        if chunk_id in self.graph:
            for node_id in self.graph.predecessors(chunk_id):
                attrs = self.graph.nodes[node_id]
                if attrs.get("kind") == "Fact":
                    result.append(
                        FinancialFact(id=node_id, **{k: v for k, v in attrs.items() if k != "kind"})
                    )
            if result:
                return result
        for node_id, attrs in self.graph.nodes(data=True):
            if attrs.get("kind") == "Fact" and attrs.get("chunk_id") == chunk_id:
                result.append(
                    FinancialFact(id=node_id, **{k: v for k, v in attrs.items() if k != "kind"})
                )
        return result

    def export(self, limit: int = 500) -> GraphExport:
        nodes = [
            {"id": node_id, **attrs} for node_id, attrs in list(self.graph.nodes(data=True))[:limit]
        ]
        allowed = {node["id"] for node in nodes}
        edges = [
            {"source": source, "target": target, **attrs}
            for source, target, attrs in self.graph.edges(data=True)
            if source in allowed and target in allowed
        ]
        return GraphExport(nodes=nodes, edges=edges[:limit])

    def stats(self) -> tuple[int, int]:
        return self.graph.number_of_nodes(), self.graph.number_of_edges()

    def get_report(self, document_id: str) -> dict[str, Any] | None:
        attrs = self.graph.nodes.get(document_id)
        if not attrs or attrs.get("kind") != "Report":
            return None
        return {"id": document_id, **attrs}

    def list_reports(self) -> list[dict[str, Any]]:
        return [
            {
                "id": node,
                "name": attrs.get("name") or Path(attrs["source"]).name,
                "ticker": attrs.get("ticker"),
                "year": attrs.get("year"),
                "scope": attrs.get("scope", "unknown"),
            }
            for node, attrs in self.graph.nodes(data=True)
            if attrs.get("kind") == "Report"
        ]

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        attrs = self.graph.nodes.get(chunk_id)
        if not attrs or attrs.get("kind") != "Chunk":
            return None
        return {"id": chunk_id, **attrs}

    def get_fact(self, fact_id: str) -> FinancialFact | None:
        attrs = self.graph.nodes.get(fact_id)
        if not attrs or attrs.get("kind") != "Fact":
            return None
        return FinancialFact(id=fact_id, **{k: v for k, v in attrs.items() if k != "kind"})

    def get_facts(
        self,
        document_id: str,
        *,
        statement: str | None = None,
        metric_code: str | None = None,
    ) -> list[FinancialFact]:
        facts: list[FinancialFact] = []
        for node, attrs in self.graph.nodes(data=True):
            if attrs.get("kind") != "Fact" or attrs.get("document_id") != document_id:
                continue
            if statement is not None and attrs.get("statement") != statement:
                continue
            if metric_code is not None and attrs.get("metric_code") != metric_code:
                continue
            facts.append(FinancialFact(id=node, **{k: v for k, v in attrs.items() if k != "kind"}))
        return facts

    def get_fact_dicts(self, document_id: str) -> list[dict[str, Any]]:
        return [
            {"id": node, **attrs}
            for node, attrs in self.graph.nodes(data=True)
            if attrs.get("kind") == "Fact" and attrs.get("document_id") == document_id
        ]

    def update_fact(
        self,
        fact_id: str,
        *,
        value: float | None = None,
        raw_value: str | None = None,
        quality: str | None = None,
        recognition_note: str | None = None,
    ) -> FinancialFact | None:
        attrs = self.graph.nodes.get(fact_id)
        if not attrs or attrs.get("kind") != "Fact":
            return None
        if value is not None:
            attrs["value"] = float(value)
        if raw_value is not None:
            attrs["raw_value"] = raw_value
        if quality is not None:
            attrs["quality"] = quality
        if recognition_note is not None:
            attrs["recognition_note"] = recognition_note
        self.save()
        return FinancialFact(id=fact_id, **{k: v for k, v in attrs.items() if k != "kind"})

    def bulk_update_fact_qualities(self, updates: dict[str, str]) -> None:
        changed = False
        for fact_id, quality in updates.items():
            attrs = self.graph.nodes.get(fact_id)
            if attrs and attrs.get("kind") == "Fact":
                attrs["quality"] = quality
                changed = True
        if changed:
            self.save()

    def metric_boost_chunks(
        self, query_words: set[str], document_id: str | None = None
    ) -> dict[str, float]:
        from .financial_tables import fold

        boosts: dict[str, float] = {}
        for node, attrs in self.graph.nodes(data=True):
            if attrs.get("kind") != "Metric":
                continue
            words = set(fold(attrs["name"]).split())
            match = len(words & query_words) / max(len(words), 1)
            if match < 0.6:
                continue
            for fact in self.graph.predecessors(node):
                if document_id and self.graph.nodes[fact].get("document_id") != document_id:
                    continue
                for target in self.graph.successors(fact):
                    if self.graph.nodes[target].get("kind") == "Chunk":
                        boosts[target] = boosts.get(target, 0.0) + 0.35 * match
        return boosts

    def export_document(self, document_id: str, limit: int = 250) -> dict[str, Any] | None:
        graph = self.graph
        if graph.nodes.get(document_id, {}).get("kind") != "Report":
            return None
        owned = [
            node
            for node, attrs in graph.nodes(data=True)
            if attrs.get("document_id") == document_id
            or node == document_id
            or (attrs.get("kind") in {"Fact", "Chunk"} and graph.has_edge(document_id, node))
        ]
        related = set(owned)
        for node in owned:
            for neighbor in list(graph.successors(node)) + list(graph.predecessors(node)):
                if graph.nodes[neighbor].get("kind") in {"Metric", "Company", "Period"}:
                    related.add(neighbor)
        ordered = sorted(
            related,
            key=lambda node: (node != document_id, graph.nodes[node].get("kind", ""), node),
        )
        selected = set(ordered[: min(max(limit, 1), 1000)])
        nodes = [
            {"id": node, **{k: v for k, v in graph.nodes[node].items() if k != "source"}}
            for node in ordered
            if node in selected
        ]
        edges = [
            {"source": a, "target": b, **attrs}
            for a, b, attrs in graph.edges(data=True)
            if a in selected and b in selected
        ]
        return {
            "nodes": nodes,
            "edges": edges,
            "total_nodes": len(related),
            "truncated": len(selected) < len(related),
        }

    def close(self) -> None:
        return None
