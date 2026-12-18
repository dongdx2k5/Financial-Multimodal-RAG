"""Offline quantitative benchmark on ingested real reports & cached OCR pages.

Measures table extraction quality (engines, empty metrics, suspicious merged cells)
and accounting statement extraction / check pass rates BEFORE vs AFTER parser upgrades
using cached OCR JSON pages in memory (never mutates DB or index).

Usage:
    python scripts/benchmark_real_reports.py --reprocess-cache
    python scripts/benchmark_real_reports.py --data-dir data --output work/benchmark-real.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from financial_rag.extraction import FinancialFactExtractor
from financial_rag.financial_tables import detect_accounting_standard
from financial_rag.ingestion import Chunker
from financial_rag.models import Document, PageContent
from financial_rag.quality import check_facts

_SUSPICIOUS_MERGED_CELL_RE = re.compile(
    r"^\(?\s*\d{1,3}\s+\d{1,3}(?:[.,]\d{3})+\s*\)?$"
)


def _count_checks(checks: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"pass": 0, "fail": 0, "incomplete": 0}
    for chk in checks or []:
        status = str(chk.get("status") or "").lower()
        if status in counts:
            counts[status] += 1
    return counts


def _analyze_tables_json(tables_path: Path) -> dict[str, Any]:
    if not tables_path.is_file():
        return {
            "tables_count": 0,
            "engines": {},
            "total_rows": 0,
            "empty_metric_rows": 0,
            "empty_metric_ratio": 0.0,
            "suspicious_merged_cells": 0,
        }
    payload = json.loads(tables_path.read_text(encoding="utf-8"))
    tables = payload.get("tables") or []
    engines: Counter[str] = Counter()
    total_rows = 0
    empty_metric_rows = 0
    suspicious_merged_cells = 0

    for tbl in tables:
        engines[str(tbl.get("engine") or "unknown")] += 1
        rows = tbl.get("rows") or []
        for row in rows:
            total_rows += 1
            metric = str(row.get("metric") or "").strip()
            if not metric:
                empty_metric_rows += 1
            for cell in row.get("cells") or []:
                cell_str = re.sub(r"\s+", " ", str(cell or "")).strip()
                if _SUSPICIOUS_MERGED_CELL_RE.fullmatch(cell_str):
                    suspicious_merged_cells += 1

    return {
        "tables_count": len(tables),
        "engines": dict(engines),
        "total_rows": total_rows,
        "empty_metric_rows": empty_metric_rows,
        "empty_metric_ratio": round(empty_metric_rows / total_rows, 4) if total_rows else 0.0,
        "suspicious_merged_cells": suspicious_merged_cells,
    }


def _find_ocr_cache_dir(ocr_root: Path, meta: dict[str, Any]) -> Path | None:
    if not ocr_root.is_dir():
        return None
    source = str(meta.get("source") or "")
    stem = Path(source).stem if source else ""
    if not stem:
        return None
    matches = sorted(
        (d for d in ocr_root.iterdir() if d.is_dir() and d.name.startswith(stem)),
        key=lambda d: len(list(d.glob("*.json"))),
        reverse=True,
    )
    return matches[0] if matches else None


def _reprocess_from_cache(ocr_dir: Path, meta: dict[str, Any]) -> dict[str, Any] | None:
    page_files = sorted(
        (p for p in ocr_dir.glob("*.json") if p.stem.isdigit()),
        key=lambda p: int(p.stem),
    )
    if not page_files:
        return None
    pages = [PageContent.model_validate_json(p.read_text(encoding="utf-8")) for p in page_files]
    doc = Document(
        id=str(meta.get("id") or "bench"),
        source=str(meta.get("source") or "cached.pdf"),
        ticker=meta.get("ticker"),
        year=meta.get("year"),
        pages=pages,
        name=str(meta.get("name") or ""),
        scope=str(meta.get("scope") or "unknown"),
        accounting_standard=str(meta.get("accounting_standard") or "unknown"),
    )
    if doc.accounting_standard not in {"tt99", "tt200"}:
        doc.accounting_standard = detect_accounting_standard(doc)
    chunks = Chunker().split(doc)
    extractor = FinancialFactExtractor(allow_structured_table_facts=False)
    facts = [fact for chunk in chunks for fact in extractor.extract(chunk)]
    checks = check_facts(facts, accounting_standard=doc.accounting_standard)
    return {
        "accounting_standard": doc.accounting_standard,
        "after_statement_rows": sum(bool(c.financial_rows) for c in chunks),
        "after_facts_count": len(facts),
        "after_checks": _count_checks(checks),
    }


def run_benchmark(data_dir: Path, *, reprocess_cache: bool = True) -> dict[str, Any]:
    """Evaluate all ingested reports in ``data_dir/processed``."""
    reports_dir = data_dir / "processed" / "reports"
    tables_dir = data_dir / "processed" / "tables"
    ocr_dir = data_dir / "processed" / "ocr"

    if not reports_dir.is_dir():
        return {"reports": [], "summary": {"report_count": 0}}

    report_results: list[dict[str, Any]] = []
    for report_file in sorted(reports_dir.glob("*.json")):
        meta = json.loads(report_file.read_text(encoding="utf-8"))
        doc_id = str(meta.get("id") or report_file.stem)
        table_stats = _analyze_tables_json(tables_dir / f"{doc_id}.json")
        before_checks = _count_checks(meta.get("checks") or [])

        entry: dict[str, Any] = {
            "report_id": doc_id,
            "ticker": meta.get("ticker"),
            "name": meta.get("name"),
            "accounting_standard": meta.get("accounting_standard") or "unknown",
            "pages": meta.get("pages", 0),
            "before_statement_rows": meta.get("statement_rows", 0),
            "before_checks": before_checks,
            **table_stats,
        }
        if reprocess_cache:
            cache_dir = _find_ocr_cache_dir(ocr_dir, meta)
            if cache_dir is not None:
                reproc = _reprocess_from_cache(cache_dir, meta)
                if reproc is not None:
                    entry.update(reproc)
        report_results.append(entry)

    summary = {
        "report_count": len(report_results),
        "total_tables": sum(r["tables_count"] for r in report_results),
        "before_statement_rows_total": sum(r["before_statement_rows"] for r in report_results),
        "after_statement_rows_total": sum(
            r.get("after_statement_rows", r["before_statement_rows"]) for r in report_results
        ),
        "before_checks_pass_total": sum(r["before_checks"]["pass"] for r in report_results),
        "after_checks_pass_total": sum(
            r.get("after_checks", r["before_checks"])["pass"] for r in report_results
        ),
    }
    return {"reports": report_results, "summary": summary}


def _print_summary(payload: dict[str, Any]) -> None:
    reports = payload.get("reports") or []
    if not reports:
        print("Không tìm thấy báo cáo nào trong data/processed/reports.")
        return
    header = (
        f"{'ID':<16} {'Ticker':<6} {'Std':<6} {'Tbls':>4} {'EmptyRatio':>10} "
        f"{'Merged':>6} {'Rows(B->A)':>12} {'Pass(B->A)':>12} {'Inc(B->A)':>11} {'Fail(B->A)':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        bc = r["before_checks"]
        ac = r.get("after_checks", bc)
        b_rows = r["before_statement_rows"]
        a_rows = r.get("after_statement_rows", b_rows)
        ticker_col = str(r.get("ticker") or "-")
        std_col = str(r.get("accounting_standard") or "-")
        rows_col = f"{b_rows}->{a_rows}"
        pass_col = f"{bc['pass']}->{ac['pass']}"
        inc_col = f"{bc['incomplete']}->{ac['incomplete']}"
        fail_col = f"{bc['fail']}->{ac['fail']}"
        print(
            f"{str(r['report_id'])[:16]:<16} "
            f"{ticker_col:<6} "
            f"{std_col:<6} "
            f"{r['tables_count']:>4} "
            f"{r['empty_metric_ratio']:>10.2%} "
            f"{r['suspicious_merged_cells']:>6} "
            f"{rows_col:>12} "
            f"{pass_col:>12} "
            f"{inc_col:>11} "
            f"{fail_col:>11}"
        )
        print(f"   engines={r['engines']} | {r.get('name', '')}")
    s = payload["summary"]
    print(
        f"\nSummary: {s['report_count']} reports | "
        f"statement_rows: {s['before_statement_rows_total']} -> {s['after_statement_rows_total']} | "
        f"checks_pass: {s['before_checks_pass_total']} -> {s['after_checks_pass_total']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ingested real financial reports.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--reprocess-cache",
        action="store_true",
        default=False,
        help="Re-run statement extraction & checks on cached OCR pages in memory.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    result = run_benchmark(args.data_dir, reprocess_cache=args.reprocess_cache)
    _print_summary(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
