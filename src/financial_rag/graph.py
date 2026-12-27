import json
import re
from pathlib import Path
from typing import Any

import networkx as nx

from .models import Chunk, Document, FinancialFact, GraphExport
from .storage import atomic_json

METRIC_HIERARCHY: dict[str, str] = {
    "Tiền và các khoản tương đương tiền": "Tài sản ngắn hạn",
    "Đầu tư tài chính ngắn hạn": "Tài sản ngắn hạn",
    "Phải thu ngắn hạn": "Tài sản ngắn hạn",
    "Hàng tồn kho": "Tài sản ngắn hạn",
    "Tài sản ngắn hạn khác": "Tài sản ngắn hạn",
    "Phải thu dài hạn": "Tài sản dài hạn",
    "Tài sản cố định": "Tài sản dài hạn",
    "Bất động sản đầu tư": "Tài sản dài hạn",
    "Tài sản dở dang dài hạn": "Tài sản dài hạn",
    "Đầu tư tài chính dài hạn": "Tài sản dài hạn",
    "Tài sản dài hạn khác": "Tài sản dài hạn",
    "Tài sản ngắn hạn": "Tổng tài sản",
    "Tài sản dài hạn": "Tổng tài sản",
    "Nợ ngắn hạn": "Nợ phải trả",
    "Nợ dài hạn": "Nợ phải trả",
    "Nợ phải trả": "Tổng nguồn vốn",
    "Vốn chủ sở hữu": "Tổng nguồn vốn",
    "Doanh thu thuần": "Lợi nhuận gộp",
    "Giá vốn hàng bán": "Lợi nhuận gộp",
    "Lợi nhuận gộp": "Lợi nhuận thuần từ hoạt động kinh doanh",
    "Lãi/lỗ của hoạt động bán, thanh lý bất động sản đầu tư": "Lợi nhuận thuần từ hoạt động kinh doanh",
    "Doanh thu hoạt động tài chính": "Lợi nhuận thuần từ hoạt động kinh doanh",
    "Chi phí tài chính": "Lợi nhuận thuần từ hoạt động kinh doanh",
    "Chi phí lãi vay": "Chi phí tài chính",
    "Chi phí bán hàng": "Lợi nhuận thuần từ hoạt động kinh doanh",
    "Chi phí quản lý doanh nghiệp": "Lợi nhuận thuần từ hoạt động kinh doanh",
    "Thu nhập khác": "Lợi nhuận khác",
    "Chi phí khác": "Lợi nhuận khác",
    "Lợi nhuận thuần từ hoạt động kinh doanh": "Lợi nhuận trước thuế",
    "Lợi nhuận khác": "Lợi nhuận trước thuế",
    "Lợi nhuận trước thuế": "Lợi nhuận sau thuế",
    "Thuế TNDN hiện hành": "Lợi nhuận sau thuế",
    "Thuế TNDN hoãn lại": "Lợi nhuận sau thuế",
    "Lưu chuyển tiền thuần từ hoạt động kinh doanh": "Lưu chuyển tiền thuần trong kỳ",
    "Lưu chuyển tiền thuần từ hoạt động đầu tư": "Lưu chuyển tiền thuần trong kỳ",
    "Lưu chuyển tiền thuần từ hoạt động tài chính": "Lưu chuyển tiền thuần trong kỳ",
    "Ảnh hưởng thay đổi tỷ giá đối với tiền": "Lưu chuyển tiền thuần trong kỳ",
}

_NOTE_HEADING_RE = re.compile(
    r"(?<![\w])(?P<ref>(?:[IVXLC]{1,4}\.\d+[a-z]?|\d+\.\d+[a-z]?))\b[\s.:–-]*(?=[A-ZÀ-Ỹa-zà-ỹ])"
)


def _normalize_note_ref(ref: str | None) -> str | None:
    cleaned = (ref or "").strip().rstrip(".,;:")
    if not cleaned:
        return None
    return cleaned.upper() if cleaned[0].isalpha() else cleaned


def extract_note_links(
    chunks: list[Chunk], facts: list[FinancialFact]
) -> list[tuple[str, str, str]]:
    """Match facts to every chunk belonging to their referenced Note section."""
    note_chunks: dict[str, list[str]] = {}
    for chunk in chunks:
        if chunk.financial_rows:
            continue
        ref = _normalize_note_ref(chunk.note_ref)
        if ref:
            note_chunks.setdefault(ref, []).append(chunk.id)
    if not note_chunks:
        return []
    links: list[tuple[str, str, str]] = []
    for fact in facts:
        ref = _normalize_note_ref(getattr(fact, "note_ref", None))
        if not ref:
            continue
        for target_chunk_id in note_chunks.get(ref, []):
            if target_chunk_id != fact.chunk_id:
                links.append((fact.id, target_chunk_id, ref))
    return links


def extract_metric_hierarchy_edges(
    facts: list[FinancialFact],
) -> list[tuple[str, str, str, str]]:
    """Return (child_metric_id, parent_metric_id, child_name, parent_name) present in facts."""
    present_ids = {f"metric:{f.metric.casefold()}" for f in facts}
    edges: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for child, parent in METRIC_HIERARCHY.items():
        cid = f"metric:{child.casefold()}"
        pid = f"metric:{parent.casefold()}"
        if cid in present_ids and pid in present_ids and (cid, pid) not in seen:
            seen.add((cid, pid))
            edges.append((cid, pid, child, parent))
    return edges


def select_document_graph_nodes(
    document_id: str, nodes_by_id: dict[str, dict[str, Any]], limit: int
) -> list[str]:
    """Select document graph node IDs prioritizing a connected semantic subgraph."""
    clamped = min(max(limit, 1), 1000)
    report_ids = [document_id] if document_id in nodes_by_id else []
    company_ids: list[str] = []
    period_ids: list[str] = []
    metric_ids: list[str] = []
    fact_ids: list[str] = []
    chunk_ids: list[str] = []
    other_ids: list[str] = []

    for nid, attrs in nodes_by_id.items():
        if nid == document_id:
            continue
        kind = attrs.get("kind", "")
        if kind == "Company":
            company_ids.append(nid)
        elif kind == "Period":
            period_ids.append(nid)
        elif kind == "Metric":
            metric_ids.append(nid)
        elif kind == "Fact":
            fact_ids.append(nid)
        elif kind == "Chunk":
            chunk_ids.append(nid)
        else:
            other_ids.append(nid)

    company_ids.sort()
    period_ids.sort()
    other_ids.sort()

    hierarchy_names = {k.casefold() for k in METRIC_HIERARCHY} | {
        v.casefold() for v in METRIC_HIERARCHY.values()
    }
    metric_has_code: dict[str, bool] = {}
    metric_verified_count: dict[str, int] = {}
    metric_fact_count: dict[str, int] = {}
    for fid in fact_ids:
        attrs = nodes_by_id[fid]
        m_name = str(attrs.get("metric") or "").casefold()
        if not m_name:
            continue
        mid = f"metric:{m_name}"
        if attrs.get("metric_code"):
            metric_has_code[mid] = True
        if attrs.get("quality") in {"verified", "consistent"}:
            metric_verified_count[mid] = metric_verified_count.get(mid, 0) + 1
        metric_fact_count[mid] = metric_fact_count.get(mid, 0) + 1

    metric_ids.sort(
        key=lambda mid: (
            0 if str(nodes_by_id[mid].get("name") or "").casefold() in hierarchy_names else 1,
            0 if metric_has_code.get(mid) else 1,
            -metric_verified_count.get(mid, 0),
            -metric_fact_count.get(mid, 0),
            mid,
        )
    )

    def _chunk_default_key(cid: str) -> tuple[int, int, str]:
        attrs = nodes_by_id[cid]
        return (0 if attrs.get("note_ref") else 1, int(attrs.get("page") or 0), cid)

    def _fact_default_key(fid: str) -> tuple[int, int, int, str, str, str]:
        attrs = nodes_by_id[fid]
        return (
            0 if attrs.get("metric_code") else 1,
            0 if attrs.get("quality") in {"verified", "consistent"} else 1,
            0 if attrs.get("note_ref") else 1,
            str(attrs.get("statement") or ""),
            str(attrs.get("metric_code") or ""),
            fid,
        )

    meta = report_ids + company_ids + period_ids
    ordered = meta[:clamped]
    rem = clamped - len(ordered)
    if rem <= 0:
        return ordered

    if len(metric_ids) + len(fact_ids) + len(chunk_ids) <= rem:
        ordered.extend(metric_ids)
        ordered.extend(sorted(fact_ids, key=_fact_default_key))
        ordered.extend(sorted(chunk_ids, key=_chunk_default_key))
        if len(ordered) < clamped and other_ids:
            ordered.extend(other_ids[: clamped - len(ordered)])
        return ordered

    if fact_ids or chunk_ids:
        metric_cap = (
            max(12, rem // 4)
            if rem >= 32
            else max(1, rem // 4 if rem >= 4 else rem)
        )
        metric_budget = min(len(metric_ids), metric_cap)
    else:
        metric_budget = min(len(metric_ids), rem)

    chosen_metrics = list(metric_ids[:metric_budget])
    chosen_metric_set = set(chosen_metrics)
    after_metrics = rem - len(chosen_metrics)

    if fact_ids and chunk_ids:
        if len(fact_ids) + len(chunk_ids) <= after_metrics:
            fact_budget = len(fact_ids)
            chunk_budget = len(chunk_ids)
        else:
            chunk_budget = (
                min(len(chunk_ids), max(10, after_metrics // 4))
                if after_metrics >= 20
                else min(len(chunk_ids), after_metrics // 3)
            )
            fact_budget = min(len(fact_ids), after_metrics - chunk_budget)
            leftover = after_metrics - fact_budget - chunk_budget
            if leftover > 0:
                extra_chunks = min(len(chunk_ids) - chunk_budget, leftover)
                chunk_budget += extra_chunks
                leftover -= extra_chunks
            if leftover > 0 and len(chosen_metrics) < len(metric_ids):
                extra_metrics = min(len(metric_ids) - len(chosen_metrics), leftover)
                chosen_metrics.extend(metric_ids[len(chosen_metrics) : len(chosen_metrics) + extra_metrics])
                chosen_metric_set = set(chosen_metrics)
    elif fact_ids:
        fact_budget = min(len(fact_ids), after_metrics)
        chunk_budget = 0
    else:
        fact_budget = 0
        chunk_budget = min(len(chunk_ids), after_metrics)

    chosen_facts: list[str] = []
    if fact_budget > 0:
        ranked_facts = sorted(
            fact_ids,
            key=lambda fid: (
                0
                if f"metric:{str(nodes_by_id[fid].get('metric') or '').casefold()}"
                in chosen_metric_set
                else 1,
                *_fact_default_key(fid),
            ),
        )
        picked: set[str] = set()
        covered_metrics: set[str] = set()
        for fid in ranked_facts:
            if len(chosen_facts) >= fact_budget:
                break
            mid = f"metric:{str(nodes_by_id[fid].get('metric') or '').casefold()}"
            if mid in chosen_metric_set and mid not in covered_metrics:
                chosen_facts.append(fid)
                picked.add(fid)
                covered_metrics.add(mid)
        if len(chosen_facts) < fact_budget:
            for fid in ranked_facts:
                if fid in picked:
                    continue
                chosen_facts.append(fid)
                if len(chosen_facts) >= fact_budget:
                    break

    chosen_chunks: list[str] = []
    if chunk_budget > 0:
        chosen_fact_chunk_ids = {
            nodes_by_id[fid].get("chunk_id")
            for fid in chosen_facts
            if nodes_by_id[fid].get("chunk_id")
        }
        chosen_fact_note_refs = {
            _normalize_note_ref(nodes_by_id[fid].get("note_ref"))
            for fid in chosen_facts
            if _normalize_note_ref(nodes_by_id[fid].get("note_ref"))
        }

        def _chunk_priority_key(cid: str) -> tuple[int, int, str]:
            attrs = nodes_by_id[cid]
            note_ref = _normalize_note_ref(attrs.get("note_ref"))
            if note_ref and note_ref in chosen_fact_note_refs:
                prio = 0
            elif cid in chosen_fact_chunk_ids:
                prio = 1
            elif note_ref:
                prio = 2
            else:
                prio = 3
            return (prio, int(attrs.get("page") or 0), cid)

        chosen_chunks = sorted(chunk_ids, key=_chunk_priority_key)[:chunk_budget]

    ordered.extend(chosen_metrics)
    ordered.extend(chosen_facts)
    ordered.extend(chosen_chunks)

    if len(ordered) < clamped and other_ids:
        ordered.extend(other_ids[: clamped - len(ordered)])
    return ordered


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
            accounting_standard=document.accounting_standard,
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
            self.graph.add_node(
                chunk.id,
                kind="Chunk",
                **chunk.model_dump(exclude={"id", "table_cells", "chart_points"}),
            )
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
        for fact_id, note_chunk_id, note_ref in extract_note_links(chunks, facts):
            if fact_id in self.graph and note_chunk_id in self.graph:
                self.graph.add_edge(
                    fact_id, note_chunk_id, relation="EXPLAINED_BY", note_ref=note_ref
                )
        for child_id, parent_id, child_name, parent_name in extract_metric_hierarchy_edges(facts):
            if child_id not in self.graph:
                self.graph.add_node(child_id, kind="Metric", name=child_name)
            if parent_id not in self.graph:
                self.graph.add_node(parent_id, kind="Metric", name=parent_name)
            if not any(
                edata.get("relation") == "SUB_ITEM_OF"
                for edata in self.graph.get_edge_data(child_id, parent_id, default={}).values()
            ):
                self.graph.add_edge(child_id, parent_id, relation="SUB_ITEM_OF")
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
                "accounting_standard": attrs.get("accounting_standard", "unknown"),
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

    def list_distinct_metrics(
        self,
        document_id: str | None = None,
        *,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        seen: set[tuple[Any, ...]] = set()
        items: list[dict[str, Any]] = []
        ticker_up = ticker.upper() if ticker else None
        for _, attrs in self.graph.nodes(data=True):
            if attrs.get("kind") != "Fact":
                continue
            if document_id and attrs.get("document_id") != document_id:
                continue
            if ticker_up and str(attrs.get("ticker") or "").upper() != ticker_up:
                continue
            key = (
                attrs.get("statement"),
                attrs.get("metric_code"),
                attrs.get("metric"),
                attrs.get("accounting_standard", "unknown"),
                attrs.get("scope", "unknown"),
            )
            if key not in seen:
                seen.add(key)
                items.append(
                    {
                        "statement": key[0],
                        "metric_code": key[1],
                        "metric": key[2],
                        "accounting_standard": key[3],
                        "scope": key[4],
                    }
                )
        return items

    def query_structured_facts(
        self,
        document_id: str | None = None,
        *,
        ticker: str | None = None,
        statement: str | None = None,
        metric_code: str | None = None,
        scope: str | None = None,
    ) -> list[FinancialFact]:
        facts: list[FinancialFact] = []
        ticker_up = ticker.upper() if ticker else None
        for node, attrs in self.graph.nodes(data=True):
            if attrs.get("kind") != "Fact":
                continue
            if document_id and attrs.get("document_id") != document_id:
                continue
            if ticker_up and str(attrs.get("ticker") or "").upper() != ticker_up:
                continue
            if statement and attrs.get("statement") != statement:
                continue
            if metric_code is not None and str(attrs.get("metric_code") or "") != str(metric_code):
                continue
            if scope in {"consolidated", "separate"} and attrs.get("scope") != scope:
                continue
            facts.append(FinancialFact(id=node, **{k: v for k, v in attrs.items() if k != "kind"}))
        facts.sort(key=lambda f: (f.period_label or "", f.confidence), reverse=True)
        return facts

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
        if clear_suggestion or (quality == "verified" and suggested_value is None):
            attrs["suggested_value"] = None
            attrs["suggested_raw_value"] = None
            attrs["suggestion_note"] = None
        else:
            if suggested_value is not None:
                attrs["suggested_value"] = float(suggested_value)
            if suggested_raw_value is not None:
                attrs["suggested_raw_value"] = suggested_raw_value
            if suggestion_note is not None:
                attrs["suggestion_note"] = suggestion_note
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
        self,
        query_words: set[str],
        document_id: str | None = None,
        *,
        include_notes: bool = True,
        include_subitems: bool = False,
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
            self._boost_metric_node(
                node, match, boosts, document_id=document_id, include_notes=include_notes, scale=1.0
            )
            if include_subitems:
                for child in self.graph.predecessors(node):
                    if self.graph.nodes[child].get("kind") != "Metric":
                        continue
                    if any(
                        edata.get("relation") == "SUB_ITEM_OF"
                        for edata in self.graph.get_edge_data(child, node, default={}).values()
                    ):
                        self._boost_metric_node(
                            child,
                            match,
                            boosts,
                            document_id=document_id,
                            include_notes=include_notes,
                            scale=0.7,
                        )
        return boosts

    def _boost_metric_node(
        self,
        metric_node: str,
        match: float,
        boosts: dict[str, float],
        *,
        document_id: str | None,
        include_notes: bool,
        scale: float,
    ) -> None:
        for fact in self.graph.predecessors(metric_node):
            if self.graph.nodes[fact].get("kind") != "Fact":
                continue
            if document_id and self.graph.nodes[fact].get("document_id") != document_id:
                continue
            for target in self.graph.successors(fact):
                if self.graph.nodes[target].get("kind") != "Chunk":
                    continue
                rels = {
                    edata.get("relation")
                    for edata in self.graph.get_edge_data(fact, target, default={}).values()
                }
                if "SUPPORTED_BY" in rels:
                    boosts[target] = boosts.get(target, 0.0) + 0.35 * match * scale
                if include_notes and "EXPLAINED_BY" in rels:
                    boosts[target] = boosts.get(target, 0.0) + 0.45 * match * scale

    def note_boost_chunks(
        self, query_words: set[str], document_id: str | None = None
    ) -> dict[str, float]:
        from .financial_tables import fold

        boosts: dict[str, float] = {}
        for node, attrs in self.graph.nodes(data=True):
            if attrs.get("kind") != "Metric":
                continue
            words = set(fold(attrs["name"]).split())
            match = len(words & query_words) / max(len(words), 1)
            if match < 0.5:
                continue
            for fact in self.graph.predecessors(node):
                if self.graph.nodes[fact].get("kind") != "Fact":
                    continue
                if document_id and self.graph.nodes[fact].get("document_id") != document_id:
                    continue
                for target in self.graph.successors(fact):
                    if self.graph.nodes[target].get("kind") != "Chunk":
                        continue
                    if any(
                        edata.get("relation") == "EXPLAINED_BY"
                        for edata in self.graph.get_edge_data(fact, target, default={}).values()
                    ):
                        boosts[target] = boosts.get(target, 0.0) + 0.45 * match
        return boosts

    def linked_context_chunk_ids(
        self, chunk_ids: list[str], document_id: str | None = None, limit: int = 3
    ) -> list[str]:
        """Return 1-hop EXPLAINED_BY / SUPPORTED_BY sibling chunk IDs (note <-> table)."""
        if not chunk_ids or limit <= 0:
            return []
        seed_order = [cid for cid in chunk_ids if cid]
        seed_set = set(seed_order)
        rank = {cid: idx for idx, cid in enumerate(seed_order)}
        candidates: list[tuple[int, int, str]] = []
        for src_id in seed_order:
            if src_id not in self.graph or self.graph.nodes[src_id].get("kind") != "Chunk":
                continue
            src_rank = rank[src_id]
            for fact_id in self.graph.predecessors(src_id):
                f_attrs = self.graph.nodes.get(fact_id, {})
                if f_attrs.get("kind") != "Fact":
                    continue
                if document_id is not None and f_attrs.get("document_id") != document_id:
                    continue
                in_rels = {
                    edata.get("relation")
                    for edata in self.graph.get_edge_data(fact_id, src_id, default={}).values()
                }
                for direction, required_in, required_out in (
                    (0, "SUPPORTED_BY", "EXPLAINED_BY"),
                    (1, "EXPLAINED_BY", "SUPPORTED_BY"),
                ):
                    if required_in not in in_rels:
                        continue
                    for dst_id in self.graph.successors(fact_id):
                        if dst_id in seed_set:
                            continue
                        d_attrs = self.graph.nodes.get(dst_id, {})
                        if d_attrs.get("kind") != "Chunk":
                            continue
                        if document_id is not None and d_attrs.get("document_id") != document_id:
                            continue
                        out_rels = {
                            edata.get("relation")
                            for edata in self.graph.get_edge_data(fact_id, dst_id, default={}).values()
                        }
                        if required_out in out_rels:
                            candidates.append((src_rank, direction, dst_id))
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
        nodes_by_id = {node: dict(graph.nodes[node]) for node in related}
        ordered = select_document_graph_nodes(document_id, nodes_by_id, limit)
        selected = set(ordered)
        nodes = [
            {"id": node, **{k: v for k, v in nodes_by_id[node].items() if k != "source"}}
            for node in ordered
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
