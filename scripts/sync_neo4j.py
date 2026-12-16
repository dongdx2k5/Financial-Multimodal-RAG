"""Sync existing SQLite documents, chunks, and facts into Neo4j (idempotent)."""

from __future__ import annotations

import argparse
from pathlib import Path

from financial_rag.config import settings
from financial_rag.models import Document
from financial_rag.neo4j_graph import Neo4jKnowledgeGraph
from financial_rag.sqlite_store import FinancialSQLiteStore


def sync_sqlite_to_neo4j(*, db_path: Path, dry_run: bool = False) -> dict[str, int]:
    if not db_path.exists():
        raise FileNotFoundError(f"Không tìm thấy SQLite database tại {db_path}")

    store = FinancialSQLiteStore(db_path)
    docs = store.list_documents()
    summary = {"documents": len(docs), "chunks": 0, "facts": 0, "nodes": 0, "edges": 0}

    if dry_run:
        for doc_row in docs:
            doc_id = doc_row["id"]
            chunks = store.load_chunks(doc_id)
            facts = store.load_facts(doc_id)
            summary["chunks"] += len(chunks)
            summary["facts"] += len(facts)
            print(
                f"[dry-run] {doc_id} | {doc_row.get('name') or doc_row['source']} "
                f"| chunks={len(chunks)} | facts={len(facts)}"
            )
        return summary

    graph = Neo4jKnowledgeGraph(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
    )
    try:
        for doc_row in docs:
            doc_id = doc_row["id"]
            chunks = store.load_chunks(doc_id)
            facts = store.load_facts(doc_id)
            summary["chunks"] += len(chunks)
            summary["facts"] += len(facts)
            document = Document(
                id=doc_id,
                source=doc_row["source"],
                name=doc_row.get("name") or "",
                ticker=doc_row.get("ticker"),
                year=doc_row.get("year"),
                scope=doc_row.get("scope") or "unknown",
                reporting_period=doc_row.get("reporting_period"),
                accounting_standard=doc_row.get("accounting_standard") or "unknown",
                pages=[],
            )
            graph.add_document(document, chunks, facts)
            print(
                f"[synced] {doc_id} | {document.name or document.source} "
                f"| chunks={len(chunks)} | facts={len(facts)}"
            )
        nodes, edges = graph.stats()
        summary["nodes"] = nodes
        summary["edges"] = edges
        print(f"Neo4j tổng kết: {nodes} nodes, {edges} edges.")
    finally:
        graph.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Đồng bộ Knowledge Graph từ SQLite sang Neo4j.")
    parser.add_argument(
        "--db",
        type=Path,
        default=settings.index_dir / "financial.db",
        help="Đường dẫn tới financial.db",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ thống kê dữ liệu trong SQLite, không kết nối Neo4j.",
    )
    args = parser.parse_args()
    sync_sqlite_to_neo4j(db_path=args.db, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
