"""Migrate documents, chunks, facts, embeddings, and jobs from SQLite to PostgreSQL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_rag.config import settings
from financial_rag.models import Document
from financial_rag.postgres_store import FinancialPostgresStore
from financial_rag.sqlite_store import FinancialSQLiteStore


def migrate_sqlite_to_postgres(*, db_path: Path, dry_run: bool = False) -> dict[str, int]:
    if not db_path.exists():
        raise FileNotFoundError(f"Không tìm thấy SQLite database tại {db_path}")

    src = FinancialSQLiteStore(db_path)
    docs = src.list_documents()
    jobs = src.list_jobs(200)
    summary = {
        "documents": len(docs),
        "chunks": 0,
        "facts": 0,
        "embeddings": 0,
        "jobs": len(jobs),
    }

    if dry_run:
        for row in docs:
            doc_id = row["id"]
            chunks = src.load_chunks(doc_id)
            facts = src.load_facts(doc_id)
            embs = src.load_embeddings(doc_id)
            summary["chunks"] += len(chunks)
            summary["facts"] += len(facts)
            summary["embeddings"] += len(embs)
            print(
                f"[dry-run] {doc_id} | {row.get('name') or row['source']} "
                f"| chunks={len(chunks)} | facts={len(facts)} | embeddings={len(embs)}"
            )
        print(f"[dry-run] jobs={len(jobs)}")
        return summary

    dst = FinancialPostgresStore(settings.postgres_dsn)
    try:
        for row in docs:
            doc_id = row["id"]
            chunks = src.load_chunks(doc_id)
            facts = src.load_facts(doc_id)
            embs = src.load_embeddings(doc_id)
            raw_meta = row.get("metadata_json")
            metadata = json.loads(raw_meta) if isinstance(raw_meta, str) and raw_meta else {}

            summary["chunks"] += len(chunks)
            summary["facts"] += len(facts)
            summary["embeddings"] += len(embs)

            document = Document(
                id=doc_id,
                source=row["source"],
                name=row.get("name") or "",
                ticker=row.get("ticker"),
                year=row.get("year"),
                scope=row.get("scope") or "unknown",
                reporting_period=row.get("reporting_period"),
                accounting_standard=row.get("accounting_standard")
                or metadata.get("accounting_standard")
                or "unknown",
                pages=[],
            )
            dst.save_document(document, metadata=metadata)
            dst.save_chunks(chunks)
            dst.save_facts(facts)
            if embs:
                dst.save_embeddings([(cid, doc_id, vec) for cid, vec in embs.items()])
            print(
                f"[migrated] {doc_id} | {document.name or document.source} "
                f"| chunks={len(chunks)} | facts={len(facts)} | embeddings={len(embs)}"
            )

        for job in jobs:
            dst.import_job(job)

        pg_docs = len(dst.list_documents())
        pg_chunks = len(dst.load_chunks())
        pg_facts = len(dst.load_facts())
        pg_embs = len(dst.load_embeddings())
        pg_jobs = len(dst.list_jobs(200))
        print(
            "Đối chiếu PostgreSQL: "
            f"documents={pg_docs}/{summary['documents']}, "
            f"chunks={pg_chunks}/{summary['chunks']}, "
            f"facts={pg_facts}/{summary['facts']}, "
            f"embeddings={pg_embs}/{summary['embeddings']}, "
            f"jobs={pg_jobs}/{summary['jobs']}"
        )
    finally:
        dst.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuyển dữ liệu từ SQLite sang PostgreSQL.")
    parser.add_argument(
        "--db",
        type=Path,
        default=settings.index_dir / "financial.db",
        help="Đường dẫn tới financial.db",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ thống kê dữ liệu trong SQLite, không kết nối PostgreSQL.",
    )
    args = parser.parse_args()
    migrate_sqlite_to_postgres(db_path=args.db, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
