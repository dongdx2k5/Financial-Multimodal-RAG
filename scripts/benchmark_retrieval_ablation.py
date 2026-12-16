"""Retrieval Ablation Study: compare lexical_only vs hybrid_dense vs hybrid_graph.

Usage:
    python scripts/benchmark_retrieval_ablation.py --synthetic
    python scripts/benchmark_retrieval_ablation.py --dataset path/to/ablation.json --output work/retrieval-ablation
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from financial_rag import colab_client
from financial_rag.config import Settings
from financial_rag.extraction import FinancialFactExtractor
from financial_rag.financial_tables import fold
from financial_rag.graph import KnowledgeGraph
from financial_rag.ingestion import Chunker
from financial_rag.models import Chunk, Document, FinancialFact, PageContent
from financial_rag.retrieval import HybridRetriever
from financial_rag.sqlite_store import FinancialSQLiteStore

CONFIGS = ("lexical_only", "hybrid_dense", "hybrid_graph")

_SEMANTIC_CONCEPTS: list[tuple[str, tuple[str, ...]]] = [
    ("inventory", ("hang ton kho", "ton kho", "nguyen vat lieu", "thanh pham", "du phong giam gia")),
    ("receivables", ("phai thu", "cong no khach hang", "thu hoi no")),
    ("interest", ("lai vay", "vay ngan hang", "lai suat", "du no vay", "chi phi tai chinh")),
    ("revenue_policy", ("chinh sach ke toan", "nguyen tac ghi nhan", "chuyen giao rui ro", "doanh thu")),
    ("current_assets", ("tai san ngan han", "tien", "thanh khoan", "von luu dong")),
    ("equity", ("von chu so huu", "co tuc", "loi nhuan chua phan phoi")),
    ("cashflow", ("luu chuyen tien", "dong tien", "hoat dong kinh doanh")),
    ("assets", ("tong tai san", "tai san dai han", "tai san co dinh")),
]


def _offline_concept_embedding(text: str) -> list[float]:
    folded = fold(text)
    vec = [
        float(sum(1 for kw in kws if kw in folded))
        for _, kws in _SEMANTIC_CONCEPTS
    ]
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0:
        return [1.0 / math.sqrt(len(vec))] * len(vec)
    return [v / norm for v in vec]


def score_retrieval_query(retrieved_ids: list[str], relevant_ids: set[str]) -> dict[str, float]:
    """Compute Recall@1, Recall@3, Recall@5, and MRR for a single ranked list."""
    if not relevant_ids:
        return {"recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "mrr": 0.0}
    total_rel = len(relevant_ids)
    r1 = len(set(retrieved_ids[:1]) & relevant_ids) / total_rel
    r3 = len(set(retrieved_ids[:3]) & relevant_ids) / total_rel
    r5 = len(set(retrieved_ids[:5]) & relevant_ids) / total_rel
    mrr = 0.0
    for rank, cid in enumerate(retrieved_ids[:5], 1):
        if cid in relevant_ids:
            mrr = 1.0 / rank
            break
    return {"recall@1": r1, "recall@3": r3, "recall@5": r5, "mrr": mrr}


def aggregate_ablation_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate query scores overall and split by EXPLAINED_BY / SUB_ITEM_OF groups."""
    def _mean(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if not n:
            return {"count": 0, "recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "mrr": 0.0}
        return {
            "count": n,
            "recall@1": round(sum(x["recall@1"] for x in items) / n, 4),
            "recall@3": round(sum(x["recall@3"] for x in items) / n, 4),
            "recall@5": round(sum(x["recall@5"] for x in items) / n, 4),
            "mrr": round(sum(x["mrr"] for x in items) / n, 4),
        }

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row.get("group") or "general"].append(row)

    return {
        "overall": _mean(rows),
        "by_group": {group: _mean(items) for group, items in sorted(by_group.items())},
    }


def build_synthetic_ablation_dataset() -> dict[str, Any]:
    """Build a deterministic offline TT200 + TT99 corpus with EXPLAINED_BY and SUB_ITEM_OF links."""
    # Document 1: TT200 (2025)
    doc_tt200 = {
        "id": "syn-tt200-2025",
        "source": "syn_tt200_2025.pdf",
        "name": "TT200 2025",
        "ticker": "VNM",
        "year": 2025,
        "scope": "separate",
        "accounting_standard": "tt200",
        "chunks": [
            {
                "id": "tt200-bs-100",
                "document_id": "syn-tt200-2025",
                "source": "syn_tt200_2025.pdf",
                "page": 3,
                "text": "Tài sản ngắn hạn (mã 100; separate): 2025-12-31: 12.000.000.000 VND",
                "scope": "separate",
                "accounting_standard": "tt200",
                "financial_rows": [{"metric_code": "100", "value": 12000000000}],
            },
            {
                "id": "tt200-bs-140",
                "document_id": "syn-tt200-2025",
                "source": "syn_tt200_2025.pdf",
                "page": 3,
                "text": "Hàng tồn kho (mã 140; separate): 2025-12-31: 4.500.000.000 VND",
                "scope": "separate",
                "accounting_standard": "tt200",
                "financial_rows": [{"metric_code": "140", "value": 4500000000}],
            },
            {
                "id": "tt200-bs-130",
                "document_id": "syn-tt200-2025",
                "source": "syn_tt200_2025.pdf",
                "page": 3,
                "text": "Phải thu ngắn hạn (mã 130; separate): 2025-12-31: 3.200.000.000 VND",
                "scope": "separate",
                "accounting_standard": "tt200",
                "financial_rows": [{"metric_code": "130", "value": 3200000000}],
            },
            {
                "id": "tt200-is-23",
                "document_id": "syn-tt200-2025",
                "source": "syn_tt200_2025.pdf",
                "page": 4,
                "text": "Chi phí lãi vay (mã 23; separate): 2025: 180.000.000 VND",
                "scope": "separate",
                "accounting_standard": "tt200",
                "financial_rows": [{"metric_code": "23", "value": 180000000}],
            },
            {
                "id": "tt200-note-v10",
                "document_id": "syn-tt200-2025",
                "source": "syn_tt200_2025.pdf",
                "page": 15,
                "text": "V.10 Nguyên vật liệu chính 2.500 triệu VND, thành phẩm tồn kho 2.000 triệu VND, dự phòng giảm giá 0 VND.",
                "scope": "separate",
                "note_ref": "V.10",
                "accounting_standard": "tt200",
            },
            {
                "id": "tt200-note-v06",
                "document_id": "syn-tt200-2025",
                "source": "syn_tt200_2025.pdf",
                "page": 14,
                "text": "V.06 Công nợ khách hàng nội địa 2.200 triệu VND và đối tác xuất khẩu 1.000 triệu VND.",
                "scope": "separate",
                "note_ref": "V.06",
                "accounting_standard": "tt200",
            },
            {
                "id": "tt200-note-v18",
                "document_id": "syn-tt200-2025",
                "source": "syn_tt200_2025.pdf",
                "page": 20,
                "text": "V.18 Hợp đồng tín dụng ngân hàng thương mại với mức lãi suất bình quân 7,2%/năm.",
                "scope": "separate",
                "note_ref": "V.18",
                "accounting_standard": "tt200",
            },
            {
                "id": "tt200-policy-rev",
                "document_id": "syn-tt200-2025",
                "source": "syn_tt200_2025.pdf",
                "page": 12,
                "text": "Nguyên tắc kế toán: Doanh thu được xác định khi chuyển giao rủi ro và lợi ích sở hữu cho bên mua.",
                "scope": "separate",
                "accounting_standard": "tt200",
            },
            {
                "id": "tt200-distractor",
                "document_id": "syn-tt200-2025",
                "source": "syn_tt200_2025.pdf",
                "page": 2,
                "text": "NỘI DUNG TRANG thuyết minh chi tiết hàng tồn kho tài sản ngắn hạn chi phí lãi vay.",
                "scope": "separate",
                "accounting_standard": "tt200",
            },
        ],
        "facts": [
            {
                "id": "f-200-100",
                "document_id": "syn-tt200-2025",
                "chunk_id": "tt200-bs-100",
                "source": "syn_tt200_2025.pdf",
                "page": 3,
                "metric": "Tài sản ngắn hạn",
                "metric_code": "100",
                "statement": "balance",
                "value": 12000000000.0,
                "raw_value": "12.000.000.000",
                "unit": "VND",
                "period": 2025,
                "period_label": "2025-12-31",
                "period_kind": "instant",
                "scope": "separate",
                "confidence": 0.95,
                "accounting_standard": "tt200",
            },
            {
                "id": "f-200-140",
                "document_id": "syn-tt200-2025",
                "chunk_id": "tt200-bs-140",
                "source": "syn_tt200_2025.pdf",
                "page": 3,
                "metric": "Hàng tồn kho",
                "metric_code": "140",
                "statement": "balance",
                "value": 4500000000.0,
                "raw_value": "4.500.000.000",
                "unit": "VND",
                "period": 2025,
                "period_label": "2025-12-31",
                "period_kind": "instant",
                "scope": "separate",
                "confidence": 0.95,
                "note_ref": "V.10",
                "accounting_standard": "tt200",
            },
            {
                "id": "f-200-130",
                "document_id": "syn-tt200-2025",
                "chunk_id": "tt200-bs-130",
                "source": "syn_tt200_2025.pdf",
                "page": 3,
                "metric": "Phải thu ngắn hạn",
                "metric_code": "130",
                "statement": "balance",
                "value": 3200000000.0,
                "raw_value": "3.200.000.000",
                "unit": "VND",
                "period": 2025,
                "period_label": "2025-12-31",
                "period_kind": "instant",
                "scope": "separate",
                "confidence": 0.95,
                "note_ref": "V.06",
                "accounting_standard": "tt200",
            },
            {
                "id": "f-200-23",
                "document_id": "syn-tt200-2025",
                "chunk_id": "tt200-is-23",
                "source": "syn_tt200_2025.pdf",
                "page": 4,
                "metric": "Chi phí lãi vay",
                "metric_code": "23",
                "statement": "income",
                "value": 180000000.0,
                "raw_value": "180.000.000",
                "unit": "VND",
                "period": 2025,
                "period_label": "2025",
                "period_kind": "year",
                "scope": "separate",
                "confidence": 0.95,
                "note_ref": "V.18",
                "accounting_standard": "tt200",
            },
        ],
    }

    # Document 2: TT99 (2026)
    doc_tt99 = {
        "id": "syn-tt99-2026",
        "source": "syn_tt99_2026.pdf",
        "name": "TT99 2026",
        "ticker": "VNM",
        "year": 2026,
        "scope": "consolidated",
        "accounting_standard": "tt99",
        "chunks": [
            {
                "id": "tt99-is-23",
                "document_id": "syn-tt99-2026",
                "source": "syn_tt99_2026.pdf",
                "page": 5,
                "text": "Chi phí tài chính (mã 23; consolidated): 2026-Q1: 210.000.000 VND",
                "scope": "consolidated",
                "accounting_standard": "tt99",
                "financial_rows": [{"metric_code": "23", "value": 210000000}],
            },
            {
                "id": "tt99-is-24",
                "document_id": "syn-tt99-2026",
                "source": "syn_tt99_2026.pdf",
                "page": 5,
                "text": "Chi phí lãi vay (mã 24; consolidated): 2026-Q1: 150.000.000 VND",
                "scope": "consolidated",
                "accounting_standard": "tt99",
                "financial_rows": [{"metric_code": "24", "value": 150000000}],
            },
            {
                "id": "tt99-note-vi5",
                "document_id": "syn-tt99-2026",
                "source": "syn_tt99_2026.pdf",
                "page": 22,
                "text": "VI.5 Dư nợ trái phiếu và vay ngắn hạn kỳ I/2026 phát sinh chi phí lãi phải trả 150 triệu VND.",
                "scope": "consolidated",
                "note_ref": "VI.5",
                "accounting_standard": "tt99",
            },
            {
                "id": "tt99-bs-280",
                "document_id": "syn-tt99-2026",
                "source": "syn_tt99_2026.pdf",
                "page": 4,
                "text": "Tổng tài sản (mã 280; consolidated): 2026-03-31: 47.775.000.000 VND",
                "scope": "consolidated",
                "accounting_standard": "tt99",
                "financial_rows": [{"metric_code": "280", "value": 47775000000}],
            },
            {
                "id": "tt99-bs-200",
                "document_id": "syn-tt99-2026",
                "source": "syn_tt99_2026.pdf",
                "page": 4,
                "text": "Tài sản dài hạn (mã 200; consolidated): 2026-03-31: 18.000.000.000 VND",
                "scope": "consolidated",
                "accounting_standard": "tt99",
                "financial_rows": [{"metric_code": "200", "value": 18000000000}],
            },
            {
                "id": "tt99-note-vi2",
                "document_id": "syn-tt99-2026",
                "source": "syn_tt99_2026.pdf",
                "page": 19,
                "text": "VI.2 Nhà xưởng máy móc thiết bị sản xuất và tài sản cố định vô hình.",
                "scope": "consolidated",
                "note_ref": "VI.2",
                "accounting_standard": "tt99",
            },
        ],
        "facts": [
            {
                "id": "f-99-23",
                "document_id": "syn-tt99-2026",
                "chunk_id": "tt99-is-23",
                "source": "syn_tt99_2026.pdf",
                "page": 5,
                "metric": "Chi phí tài chính",
                "metric_code": "23",
                "statement": "income",
                "value": 210000000.0,
                "raw_value": "210.000.000",
                "unit": "VND",
                "period": 2026,
                "period_label": "2026-Q1",
                "period_kind": "quarter",
                "scope": "consolidated",
                "confidence": 0.95,
                "accounting_standard": "tt99",
            },
            {
                "id": "f-99-24",
                "document_id": "syn-tt99-2026",
                "chunk_id": "tt99-is-24",
                "source": "syn_tt99_2026.pdf",
                "page": 5,
                "metric": "Chi phí lãi vay",
                "metric_code": "24",
                "statement": "income",
                "value": 150000000.0,
                "raw_value": "150.000.000",
                "unit": "VND",
                "period": 2026,
                "period_label": "2026-Q1",
                "period_kind": "quarter",
                "scope": "consolidated",
                "confidence": 0.95,
                "note_ref": "VI.5",
                "accounting_standard": "tt99",
            },
            {
                "id": "f-99-280",
                "document_id": "syn-tt99-2026",
                "chunk_id": "tt99-bs-280",
                "source": "syn_tt99_2026.pdf",
                "page": 4,
                "metric": "Tổng tài sản",
                "metric_code": "280",
                "statement": "balance",
                "value": 47775000000.0,
                "raw_value": "47.775.000.000",
                "unit": "VND",
                "period": 2026,
                "period_label": "2026-03-31",
                "period_kind": "instant",
                "scope": "consolidated",
                "confidence": 0.95,
                "accounting_standard": "tt99",
            },
            {
                "id": "f-99-200",
                "document_id": "syn-tt99-2026",
                "chunk_id": "tt99-bs-200",
                "source": "syn_tt99_2026.pdf",
                "page": 4,
                "metric": "Tài sản dài hạn",
                "metric_code": "200",
                "statement": "balance",
                "value": 18000000000.0,
                "raw_value": "18.000.000.000",
                "unit": "VND",
                "period": 2026,
                "period_label": "2026-03-31",
                "period_kind": "instant",
                "scope": "consolidated",
                "confidence": 0.95,
                "note_ref": "VI.2",
                "accounting_standard": "tt99",
            },
        ],
    }

    queries = [
        # EXPLAINED_BY group (note queries where note chunk text doesn't necessarily echo exact heading words)
        {
            "id": "exp-1",
            "question": "Chính sách ghi nhận hàng tồn kho chi tiết ra sao?",
            "document_id": "syn-tt200-2025",
            "group": "explained_by",
            "relevant_chunk_ids": ["tt200-note-v10"],
        },
        {
            "id": "exp-2",
            "question": "Thuyết minh chi tiết phải thu ngắn hạn gồm những gì?",
            "document_id": "syn-tt200-2025",
            "group": "explained_by",
            "relevant_chunk_ids": ["tt200-note-v06"],
        },
        {
            "id": "exp-3",
            "question": "Chính sách ghi nhận chi phí lãi vay là gì?",
            "document_id": "syn-tt200-2025",
            "group": "explained_by",
            "relevant_chunk_ids": ["tt200-note-v18"],
        },
        {
            "id": "exp-4",
            "question": "Thuyết minh chi phí lãi vay quý 1 năm 2026",
            "document_id": "syn-tt99-2026",
            "group": "explained_by",
            "relevant_chunk_ids": ["tt99-note-vi5"],
        },
        # SUB_ITEM_OF group (breakdown queries targeting parent metric whose children hold the details)
        {
            "id": "sub-1",
            "question": "Tài sản ngắn hạn gồm những khoản mục nào?",
            "document_id": "syn-tt200-2025",
            "group": "sub_item_of",
            "relevant_chunk_ids": ["tt200-note-v10", "tt200-note-v06"],
        },
        {
            "id": "sub-2",
            "question": "Cơ cấu chi phí tài chính gồm những thành phần nào?",
            "document_id": "syn-tt99-2026",
            "group": "sub_item_of",
            "relevant_chunk_ids": ["tt99-note-vi5", "tt99-is-24"],
        },
        {
            "id": "sub-3",
            "question": "Tổng tài sản gồm những khoản mục nào?",
            "document_id": "syn-tt99-2026",
            "group": "sub_item_of",
            "relevant_chunk_ids": ["tt99-note-vi2", "tt99-bs-200"],
        },
        # General / semantic queries
        {
            "id": "gen-1",
            "question": "Nguyên tắc kế toán chuyển giao rủi ro và lợi ích sở hữu",
            "document_id": "syn-tt200-2025",
            "group": "general",
            "relevant_chunk_ids": ["tt200-policy-rev"],
        },
        {
            "id": "gen-2",
            "question": "Tổng tài sản hợp nhất quý 1 năm 2026",
            "document_id": "syn-tt99-2026",
            "group": "general",
            "relevant_chunk_ids": ["tt99-bs-280"],
        },
    ]
    return {"documents": [doc_tt200, doc_tt99], "queries": queries}


def _load_dataset_into_retriever(
    dataset: dict[str, Any],
    work_dir: Path,
    *,
    use_offline_dense: bool,
    colab_settings: Settings | None,
) -> tuple[HybridRetriever, dict[tuple[str, int], list[str]], bool]:
    store = FinancialSQLiteStore(work_dir / "ablation.db")
    graph = KnowledgeGraph(work_dir / "ablation_graph.json")
    retriever = HybridRetriever(
        work_dir / "chunks.json",
        graph,
        store=store,
        colab_settings=colab_settings,
    )

    page_index: dict[tuple[str, int], list[str]] = defaultdict(list)
    all_chunks: list[Chunk] = []
    all_facts: list[FinancialFact] = []

    for raw_doc in dataset.get("documents", []):
        pages = [PageContent.model_validate(p) for p in raw_doc.get("pages", [])]
        doc = Document(
            id=raw_doc["id"],
            source=raw_doc.get("source") or f"{raw_doc['id']}.pdf",
            name=raw_doc.get("name") or raw_doc["id"],
            ticker=raw_doc.get("ticker"),
            year=raw_doc.get("year"),
            scope=raw_doc.get("scope") or "unknown",
            accounting_standard=raw_doc.get("accounting_standard") or "unknown",
            pages=pages,
        )
        if raw_doc.get("chunks"):
            chunks = [Chunk.model_validate(c) for c in raw_doc["chunks"]]
        else:
            chunks = Chunker(900, 120).split(doc)

        if raw_doc.get("facts"):
            facts = [FinancialFact.model_validate(f) for f in raw_doc["facts"]]
        else:
            extractor = FinancialFactExtractor()
            facts = [f for c in chunks for f in extractor.extract(c)]

        store.save_document(doc, metadata={"accounting_standard": doc.accounting_standard})
        graph.add_document(doc, chunks, facts)
        all_chunks.extend(chunks)
        all_facts.extend(facts)
        for c in chunks:
            page_index[(c.document_id, c.page)].append(c.id)

    if all_chunks:
        retriever.upsert(all_chunks)
    if all_facts:
        store.save_facts(all_facts)

    dense_ready = False
    if use_offline_dense and all_chunks:
        emb_rows = [
            (c.id, c.document_id, _offline_concept_embedding(c.text)) for c in all_chunks
        ]
        retriever.upsert_embeddings(emb_rows)
        dense_ready = True
    elif (
        colab_settings
        and getattr(colab_settings, "colab_embeddings_enabled", False)
        and getattr(colab_settings, "colab_gpu_url", None)
        and all_chunks
    ):
        try:
            for start in range(0, len(all_chunks), 32):
                batch = all_chunks[start : start + 32]
                vecs = colab_client.embed_texts(colab_settings, [c.text for c in batch])
                retriever.upsert_embeddings(
                    [(c.id, c.document_id, v) for c, v in zip(batch, vecs, strict=True)]
                )
            dense_ready = True
        except colab_client.ColabGPUError:
            dense_ready = False

    return retriever, page_index, dense_ready


def run_ablation(
    dataset: dict[str, Any],
    *,
    synthetic_dense: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run lexical_only, hybrid_dense, and hybrid_graph ablation on a dataset."""
    orig_embed = colab_client.embed_texts
    use_offline_dense = synthetic_dense
    effective_settings = settings or Settings(_env_file=None)
    if use_offline_dense:
        effective_settings = effective_settings.model_copy(
            update={
                "colab_gpu_url": "https://offline-synthetic.local",
                "colab_embeddings_enabled": True,
            }
        )
        colab_client.embed_texts = lambda _cfg, texts: [
            _offline_concept_embedding(t) for t in texts
        ]

    try:
        with tempfile.TemporaryDirectory() as tmp:
            retriever, page_index, dense_ready = _load_dataset_into_retriever(
                dataset,
                Path(tmp),
                use_offline_dense=use_offline_dense,
                colab_settings=effective_settings,
            )

            mode_flags = {
                "lexical_only": {"enable_dense": False, "enable_graph": False},
                "hybrid_dense": {"enable_dense": True, "enable_graph": False},
                "hybrid_graph": {"enable_dense": True, "enable_graph": True},
            }

            results_by_config: dict[str, Any] = {}
            for cfg_name in CONFIGS:
                flags = mode_flags[cfg_name]
                query_rows: list[dict[str, Any]] = []
                for q in dataset.get("queries", []):
                    rel_ids = set(q.get("relevant_chunk_ids") or [])
                    if not rel_ids and q.get("relevant_pages") and q.get("document_id"):
                        for p in q["relevant_pages"]:
                            rel_ids.update(page_index.get((q["document_id"], int(p)), []))
                    hits = retriever.search(
                        q["question"],
                        top_k=5,
                        document_id=q.get("document_id"),
                        **flags,
                    )
                    retrieved_ids = [h.chunk_id for h in hits]
                    metrics = score_retrieval_query(retrieved_ids, rel_ids)
                    query_rows.append(
                        {
                            "id": q.get("id") or q["question"],
                            "question": q["question"],
                            "group": q.get("group") or "general",
                            "relevant_chunk_ids": sorted(rel_ids),
                            "retrieved_chunk_ids": retrieved_ids,
                            **metrics,
                        }
                    )
                summary = aggregate_ablation_metrics(query_rows)
                results_by_config[cfg_name] = {
                    **summary,
                    "dense_active": bool(dense_ready and flags["enable_dense"]),
                    "graph_active": bool(flags["enable_graph"]),
                    "queries": query_rows,
                }
    finally:
        colab_client.embed_texts = orig_embed

    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dense_mode": "offline_synthetic" if use_offline_dense else (
            "colab" if dense_ready else "unavailable"
        ),
        "configs": results_by_config,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Retrieval Ablation Study",
        "",
        f"Created: `{report['created_at_utc']}` · Dense mode: `{report['dense_mode']}`",
        "",
        "## Tổng hợp (Overall)",
        "",
        "| Cấu hình | Số câu | Recall@1 | Recall@3 | Recall@5 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS:
        ov = report["configs"][cfg]["overall"]
        lines.append(
            f"| {cfg} | {ov['count']} | {ov['recall@1']:.4f} | "
            f"{ov['recall@3']:.4f} | {ov['recall@5']:.4f} | {ov['mrr']:.4f} |"
        )

    for group_key, title in [
        ("explained_by", "Nhóm Thuyết minh (`EXPLAINED_BY`)"),
        ("sub_item_of", "Nhóm Khoản mục con (`SUB_ITEM_OF`)"),
    ]:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Cấu hình | Số câu | Recall@1 | Recall@3 | Recall@5 | MRR |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for cfg in CONFIGS:
            gm = report["configs"][cfg]["by_group"].get(
                group_key,
                {"count": 0, "recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "mrr": 0.0},
            )
            lines.append(
                f"| {cfg} | {gm['count']} | {gm['recall@1']:.4f} | "
                f"{gm['recall@3']:.4f} | {gm['recall@5']:.4f} | {gm['mrr']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def _validate_output_dir(output: Path) -> Path:
    resolved = output.resolve()
    if resolved == ROOT or resolved.is_relative_to(ROOT / "data"):
        raise ValueError("Không ghi báo cáo benchmark vào thư mục gốc hoặc data/.")
    return resolved


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true", help="Chạy trên corpus giả lập offline.")
    group.add_argument("--dataset", type=Path, help="File JSON dữ liệu truy xuất.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "work" / "retrieval-ablation",
        help="Thư mục xuất report.md và report.json.",
    )
    parser.add_argument(
        "--mock-dense",
        action="store_true",
        help="Dùng vector ngữ nghĩa giả lập offline cho hybrid_dense khi không kết nối Colab.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    out_dir = _validate_output_dir(args.output)
    if args.synthetic:
        dataset = build_synthetic_ablation_dataset()
        synthetic_dense = True
    else:
        if not args.dataset.is_file():
            raise FileNotFoundError(args.dataset)
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        synthetic_dense = bool(args.mock_dense)

    report = run_ablation(dataset, synthetic_dense=synthetic_dense)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render_markdown_report(report), encoding="utf-8")
    print(json.dumps({k: v["overall"] for k, v in report["configs"].items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
