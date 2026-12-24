import json
import logging
import re
import shutil
from decimal import Decimal
from pathlib import Path
from threading import RLock
from typing import Any

from .calculator import _unit_scale, calculate, evaluate_formula
from .config import Settings
from .extraction import FinancialFactExtractor
from .graph import KnowledgeGraph
from .ingestion import Chunker, DocumentLoader, _sha256_file
from .models import AskResponse, Evidence, FinancialFact
from .retrieval import HybridRetriever
from .sqlite_store import FinancialSQLiteStore
from .storage import atomic_json

logger = logging.getLogger(__name__)

_QUALITATIVE_REASONING_TERMS: tuple[str, ...] = (
    "tai sao",
    "vi sao",
    "nguyen nhan",
    "rui ro",
    "trien vong",
    "phan tich",
    "danh gia",
    "nhan xet",
    "binh luan",
    "an toan khong",
    "co an toan",
    "co tot khong",
    "co on khong",
    "suc khoe tai chinh",
    "xu huong",
    "bien dong",
    "dien bien",
    "chinh sach",
    "ghi nhan",
    "khi nao",
    "dieu kien",
    "tom tat",
    "quy dinh",
    "giai thich",
)

_MISSING_DATA_ANSWER_PREFIXES: tuple[str, ...] = (
    "Không tìm thấy chỉ tiêu đúng kỳ",
    "Không có số liệu đúng ngày",
    "Phạm vi câu hỏi không khớp",
    "Chưa có số liệu trích xuất",
    "Thiếu doanh thu cùng kỳ",
    "Thiếu lợi nhuận sau thuế",
    "Thiếu chỉ tiêu mẫu số",
    "Không đủ các năm cần so sánh",
    "Báo cáo không đủ ít nhất hai kỳ",
    "Chỉ có một kỳ số liệu",
    "Không tìm thấy báo cáo tài chính của mã",
)

_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "la",
        "bao",
        "nhieu",
        "cua",
        "trong",
        "nam",
        "quy",
        "ky",
        "thang",
        "ngay",
        "tai",
        "va",
        "voi",
        "so",
        "sanh",
        "cho",
        "biet",
        "hay",
        "tinh",
        "toan",
        "cao",
        "chinh",
        "cong",
        "ty",
        "doanh",
        "nghiep",
        "hop",
        "nhat",
        "rieng",
        "nhu",
        "the",
        "nao",
        "co",
        "khong",
        "gi",
        "vi",
        "sao",
        "nguyen",
        "nhan",
        "danh",
        "gia",
        "xet",
        "phan",
        "tich",
        "xu",
        "huong",
        "an",
        "ve",
        "tu",
        "den",
        "theo",
        "tren",
        "duoi",
        "qua",
        "do",
        "boi",
    }
)

_GENERIC_METRIC_HEAD_WORDS: frozenset[str] = frozenset(
    {
        "chi",
        "phi",
        "tai",
        "san",
        "no",
        "von",
        "loi",
        "nhuan",
        "doanh",
        "thu",
        "tien",
        "thue",
        "tong",
        "he",
        "ty",
        "le",
        "gia",
        "tri",
        "khoan",
        "muc",
        "hinh",
        "ra",
    }
)

_DERIVED_COMPOSITE_CONCEPTS: tuple[str, ...] = (
    "von luu dong",
    "ebitda",
    "ebit",
    "roa",
    "roe",
    "ros",
    "thanh toan",
    "don bay",
    "vong quay",
    "he so",
    "ty so",
    "ty le",
    "ty suat",
    "ty trong",
    "bien loi nhuan",
    "bien lai",
)

_CALCULATION_RE = re.compile(
    r"(?:\btinh\s+toan\b|\bty\s+le\b|\bty\s+suat\b|\bty\s+trong\b|\bhe\s+so\b"
    r"|\bbien\s+(?:loi\s+nhuan|lai|hoat\s+dong)\b"
    r"|\broa\b|\broe\b|\bros\b|\bebitda?\b|\bvon\s+luu\s+dong\b"
    r"|\btang\s+truong\b|\bchenh\s+lech\b|\bso\s+voi\b|\bso\s+sanh\b"
    r"|\bphan\s+tram\b|%|\btrung\s+binh\b|\bbinh\s+quan\b"
    r"|\btong\s+.+\s+(?:va|voi)\b|\bhieu\s+.+\s+(?:va|voi)\b)"
)


def _looks_like_calculation_question(folded_q: str, raw_question: str = "") -> bool:
    if _CALCULATION_RE.search(folded_q):
        return True
    raw_low = raw_question.lower()
    if "tình " in raw_low or "vệ tinh" in raw_low or "tinh hinh" in folded_q or "tinh trang" in folded_q:
        return False
    if any(ord(ch) > 127 for ch in raw_low) and "tính" not in raw_low:
        return False
    return bool(
        re.search(r"(?<!ve\s)\btinh\b(?!\s+hinh\b|\s+trang\b)", folded_q)
        and (
            re.search(r"\s/\s", folded_q)
            or any(term in folded_q for term in ("bao nhieu", "tang ", "giam ", "gia tri"))
        )
    )


def _truncate_clean_boundary(text: str, max_chars: int) -> str:
    """Truncate text on a line, sentence, or whitespace boundary without cutting mid-sentence."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    min_cut = int(max_chars * 0.5)
    nl_pos = window.rfind("\n")
    if nl_pos >= min_cut:
        return window[:nl_pos].rstrip()
    sent_matches = list(re.finditer(r"(?<!\d)[.;!?](?:\s|$)", window))
    if sent_matches and sent_matches[-1].start() >= min_cut:
        return window[: sent_matches[-1].start() + 1].rstrip()
    ws_pos = window.rfind(" ")
    if ws_pos >= int(max_chars * 0.35):
        return window[:ws_pos].rstrip()
    return window.rstrip()


def _focus_evidence_text(question: str, text: str, max_chars: int = 650) -> str:
    """Keep the most relevant lines/sentences of an evidence chunk on clean boundaries."""
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    from .answers import expand_query
    from .extraction import is_noise_metric
    from .financial_tables import fold
    from .retrieval import _bilingual_expand

    query_tokens = {
        tok
        for tok in re.findall(r"\w+", fold(_bilingual_expand(expand_query(question))))
        if len(tok) >= 2
    }
    raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    units: list[str] = []
    for ln in raw_lines:
        if len(ln) > max(320, max_chars // 2) and not ln.startswith("|"):
            parts = [p.strip() for p in re.split(r"(?<=(?<!\d)[.!?])\s+", ln) if p.strip()]
            units.extend(parts or [ln])
        else:
            units.append(ln)
    if len(units) <= 2:
        return _truncate_clean_boundary(cleaned, max_chars)

    scored: list[tuple[int, int, str]] = []
    for idx, line in enumerate(units):
        if is_noise_metric(line):
            continue
        folded_line = fold(line)
        line_tokens = set(re.findall(r"\w+", folded_line))
        overlap = len(query_tokens & line_tokens)
        has_num = 1 if re.search(r"\d", line) else 0
        is_header = 1 if idx == 0 or line.startswith("|") else 0
        scored.append((overlap * 4 + has_num + is_header, idx, line))

    if not scored:
        return _truncate_clean_boundary(cleaned, max_chars)

    top = sorted(scored, key=lambda item: (-item[0], item[1]))
    chosen_indices: set[int] = set()
    budget = 0
    for _, idx, line in top:
        if len(line) > max_chars and not chosen_indices:
            return _truncate_clean_boundary(line, max_chars)
        if budget + len(line) + 1 > max_chars and chosen_indices:
            continue
        if budget + len(line) + 1 > max_chars:
            continue
        chosen_indices.add(idx)
        budget += len(line) + 1
        if (
            idx > 0
            and idx - 1 not in chosen_indices
            and not is_noise_metric(units[idx - 1])
            and budget + len(units[idx - 1]) + 1 <= max_chars
        ):
            chosen_indices.add(idx - 1)
            budget += len(units[idx - 1]) + 1
    if not chosen_indices:
        return _truncate_clean_boundary(cleaned, max_chars)
    return "\n".join(units[i] for i in sorted(chosen_indices))


class FinancialRAGService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = RLock()
        self._ingest_lock = RLock()
        if settings.storage_backend == "postgres":
            from .postgres_store import FinancialPostgresStore

            self.store = FinancialPostgresStore(
                settings.postgres_dsn, embedding_dim=settings.embedding_dim
            )
        else:
            self.store = FinancialSQLiteStore(settings.index_dir / "financial.db")
        if settings.graph_backend == "neo4j":
            from .neo4j_graph import Neo4jKnowledgeGraph

            self.graph = Neo4jKnowledgeGraph(
                uri=settings.neo4j_uri,
                user=settings.neo4j_user,
                password=settings.neo4j_password,
                database=settings.neo4j_database,
            )
        else:
            self.graph = KnowledgeGraph(settings.index_dir / "graph.json")
        self.retriever = HybridRetriever(
            settings.index_dir / "chunks.json",
            self.graph,
            store=self.store,
            colab_settings=settings,
        )
        self.loader = DocumentLoader(
            settings.ocr_enabled,
            settings.ocr_language,
            settings.tessdata_prefix,
            settings.data_dir / "processed" / "ocr",
            settings.tessdata_best_prefix,
            ocr_backend=settings.ocr_backend,
            fallback_to_tesseract=settings.ocr_fallback_to_tesseract,
            vietocr_weights=settings.vietocr_weights,
            detector_path=settings.ocr_detector_path,
            table_backend=settings.table_backend,
            table_model_path=settings.table_model_path,
            table_cell_ocr_fallback=settings.table_cell_ocr_fallback,
            layout_backend=settings.layout_backend,
            layout_model_path=settings.layout_model_path,
            layout_format=settings.layout_format,
            chart_extraction_enabled=settings.chart_extraction_enabled,
            colab_table_pipeline_enabled=settings.colab_table_pipeline_enabled,
            colab_settings=settings,
        )
        self.chunker = Chunker(settings.chunk_size, settings.chunk_overlap)
        self.extractor = FinancialFactExtractor(
            allow_structured_table_facts=settings.extract_structured_table_facts
        )

    def ingest(
        self, path, ticker: str | None = None, year: int | None = None, name=None, progress=None
    ) -> dict:
        with self._ingest_lock:
            return self._ingest(Path(path), ticker, year, name, progress)

    def _ingest(self, path: Path, ticker, year, name=None, progress=None):
        original_name = name or path.name
        digest = _sha256_file(path)
        destination = self.settings.data_dir / "uploads" / (digest + path.suffix.lower())
        destination.parent.mkdir(parents=True, exist_ok=True)
        if path.resolve() != destination.resolve():
            shutil.copyfile(path, destination)
        path = destination

        # Heavy PDF/OCR/layout extraction runs without holding self.lock so API reads stay responsive.
        document = self.loader.load(path, ticker=ticker, year=year, progress=progress)
        document.name = original_name
        if document.accounting_standard not in {"tt99", "tt200"}:
            from .financial_tables import detect_accounting_standard

            document.accounting_standard = detect_accounting_standard(document)
        chunks = self.chunker.split(document)
        warnings = [w for page in document.pages for w in page.warnings]
        if not chunks:
            raise ValueError("Không đọc được văn bản. PDF scan cần OCR. " + " ".join(warnings))
        scan_warn_pages = sum(
            any("cần bật OCR" in w for w in page.warnings) for page in document.pages
        )
        if (
            not self.settings.ocr_enabled
            and document.pages
            and scan_warn_pages >= max(1, len(document.pages) - 1)
            and sum(len(c.text) for c in chunks) < 400
            and not any(c.financial_rows or c.table for c in chunks)
        ):
            raise ValueError(
                "Tài liệu chủ yếu là ảnh scan (chỉ đọc được phần chữ ký/tiêu đề ngắn); "
                "hãy bật OCR_ENABLED=true trong .env rồi nạp lại."
            )
        facts = [fact for chunk in chunks for fact in self.extractor.extract(chunk)]
        from .quality import check_facts

        checks = check_facts(facts, accounting_standard=document.accounting_standard)
        vlm_suggestions: dict[str, dict] = {}
        if (
            self.settings.colab_vlm_recovery_enabled
            and self.settings.colab_gpu_url
            and path.suffix.lower() == ".pdf"
        ):
            from .ocr_recovery import suggest_vlm_recovery_for_failed_checks

            vlm_suggestions, rec_warnings = suggest_vlm_recovery_for_failed_checks(
                path, facts, checks, self.settings
            )
            warnings.extend(rec_warnings)
        embedding_rows: list[tuple[str, str, list[float]]] = []
        if self.settings.colab_embeddings_enabled and self.settings.colab_gpu_url and chunks:
            from .colab_client import ColabGPUError, embed_texts

            try:
                for start in range(0, len(chunks), 32):
                    batch = chunks[start : start + 32]
                    vectors = embed_texts(self.settings, [c.text for c in batch])
                    for chunk, vec in zip(batch, vectors, strict=True):
                        embedding_rows.append((chunk.id, document.id, vec))
            except ColabGPUError as exc:
                warnings.append(f"Chưa tạo được embedding trên Colab GPU ({exc}); dùng chỉ mục cục bộ.")

        from .table_facts import structured_table_to_json

        exported_tables: list[dict] = []
        for page in document.pages:
            if page.structured_tables:
                for idx, st in enumerate(page.structured_tables):
                    exported_tables.append(
                        structured_table_to_json(
                            st, page=page.page, table_index=idx, page_text=page.text
                        )
                    )
            elif page.tables:
                for idx, raw_tbl in enumerate(page.tables):
                    exported_tables.append(
                        {
                            "page": page.page,
                            "table_index": idx,
                            "bbox": page.table_bboxes[idx] if idx < len(page.table_bboxes) else None,
                            "engine": "pymupdf",
                            "region_source": "pymupdf",
                            "grid": raw_tbl,
                        }
                    )

        metadata = {
            **document.model_dump(exclude={"pages"}),
            "checks": checks,
            "warnings": warnings,
            "ocr_pages": sum(p.extraction_method == "ocr" for p in document.pages),
            "pages": len(document.pages),
            "statement_rows": sum(bool(c.financial_rows) for c in chunks),
            "ocr_engines": sorted({p.ocr_engine for p in document.pages if p.ocr_engine}),
            "structured_tables": sum(len(p.structured_tables) for p in document.pages),
            "tables_exported": len(exported_tables),
            "charts": sum(len(p.chart_results) for p in document.pages),
            "embeddings": len(embedding_rows),
            "vlm_suggestions": len(vlm_suggestions),
        }
        meta_path = self.settings.data_dir / "processed" / "reports" / f"{document.id}.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tables_path = self.settings.data_dir / "processed" / "tables" / f"{document.id}.json"
        tables_path.parent.mkdir(parents=True, exist_ok=True)

        with self.lock:
            atomic_json(meta_path, metadata)
            atomic_json(tables_path, {"document_id": document.id, "tables": exported_tables})
            self.store.save_document(document, metadata=metadata)
            self.graph.add_document(document, chunks, facts)
            self.retriever.upsert(chunks)
            self.store.save_facts(facts)
            if embedding_rows:
                self.retriever.upsert_embeddings(embedding_rows)

        return {
            "document_id": document.id,
            "pages": len(document.pages),
            "chunks": len(chunks),
            "facts": len(facts),
            "tables": sum(len(page.tables) for page in document.pages),
            "charts": metadata["charts"],
            "warnings": warnings,
            "source_url": f"/documents/{document.id}/file",
            "ocr_pages": metadata["ocr_pages"],
            "statement_rows": metadata["statement_rows"],
            "checks": checks,
            "scope": document.scope,
            "accounting_standard": document.accounting_standard,
            "ocr_engines": metadata["ocr_engines"],
            "structured_tables": metadata["structured_tables"],
            "tables_exported": metadata["tables_exported"],
            "vlm_suggestions": metadata["vlm_suggestions"],
        }

    def close(self) -> None:
        self.graph.close()
        if hasattr(self.store, "close"):
            self.store.close()

    def delete_document(self, document_id: str) -> bool:
        with self.lock:
            attrs = self.graph.get_report(document_id) or {}
            if not attrs and not self.store.get_document_metadata(document_id):
                return False
            deleted = self.store.delete_document(document_id)
            source_path = Path(deleted["source"]) if deleted else (
                Path(attrs["source"]) if attrs.get("source") else None
            )
            self.graph.remove_document(document_id)
            self.retriever.remove_document(document_id)
            meta_path = self.settings.data_dir / "processed" / "reports" / f"{document_id}.json"
            meta_path.unlink(missing_ok=True)
            tables_path = self.settings.data_dir / "processed" / "tables" / f"{document_id}.json"
            tables_path.unlink(missing_ok=True)
            if (
                source_path
                and (not deleted or not deleted.get("source_shared"))
                and source_path.is_file()
            ):
                uploads_dir = (self.settings.data_dir / "uploads").resolve()
                if source_path.resolve().is_relative_to(uploads_dir):
                    source_path.unlink(missing_ok=True)
            return True

    def verify_fact(
        self,
        fact_id: str,
        *,
        value: float | None = None,
        raw_value: str | None = None,
        quality: str | None = None,
        recognition_note: str | None = None,
        clear_suggestion: bool = False,
    ) -> dict | None:
        with self.lock:
            effective_raw = raw_value if raw_value is not None else (
                str(value) if value is not None else None
            )
            effective_note = (
                recognition_note
                if recognition_note is not None
                else ("Đã chỉnh sửa số liệu thủ công." if value is not None else None)
            )
            updated = self.store.update_fact(
                fact_id,
                value=value,
                raw_value=effective_raw,
                quality=quality,
                recognition_note=effective_note,
                clear_suggestion=clear_suggestion,
            )
            graph_updated = self.graph.update_fact(
                fact_id,
                value=value,
                raw_value=effective_raw,
                quality=quality,
                recognition_note=effective_note,
                clear_suggestion=clear_suggestion,
            )
            if updated is None:
                updated = graph_updated
            if updated is None:
                return None
            doc_id = updated.document_id
            checks = []
            if doc_id:
                from .quality import check_facts

                doc_facts = self.store.load_facts(doc_id)
                if not doc_facts:
                    doc_facts = self.graph.get_facts(doc_id)
                doc_meta = self.store.get_document_metadata(doc_id) or self.graph.get_report(doc_id) or {}
                prior_verified = {f.id for f in doc_facts if f.quality == "verified"}
                for item in doc_facts:
                    if item.quality == "needs_review" and not (
                        item.id == fact_id and quality == "needs_review"
                    ):
                        item.quality = (
                            "ocr_unverified" if item.extraction_method == "ocr" else "unverified"
                        )
                checks = check_facts(
                    doc_facts, accounting_standard=doc_meta.get("accounting_standard")
                )
                quality_updates: dict[str, str] = {}
                for item in doc_facts:
                    if item.id == fact_id and quality == "needs_review":
                        item.quality = "needs_review"
                    elif item.id in prior_verified and item.quality != "needs_review":
                        item.quality = "verified"
                    if item.id == updated.id:
                        updated.quality = item.quality
                    quality_updates[item.id] = item.quality
                    self.store.update_fact(item.id, quality=item.quality)
                if quality_updates:
                    self.graph.bulk_update_fact_qualities(quality_updates)
                self.store.update_document_checks(doc_id, checks)
                meta_path = self.settings.data_dir / "processed" / "reports" / f"{doc_id}.json"
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    meta["checks"] = checks
                    atomic_json(meta_path, meta)
            return {"fact": updated.model_dump(), "checks": checks}

    def recover_failed_facts_with_vlm(self, document_id: str) -> dict | None:
        with self.lock:
            meta = self.store.get_document_metadata(document_id) or self.graph.get_report(
                document_id
            )
            if meta is None:
                return None
            if not self.settings.colab_gpu_url:
                raise ValueError("Chưa cấu hình COLAB_GPU_URL để chạy VLM recovery.")
            source_path = Path(meta["source"]) if meta.get("source") else None
            if not source_path or not source_path.is_file() or source_path.suffix.lower() != ".pdf":
                raise ValueError("Không tìm thấy file PDF gốc của báo cáo để cắt vùng VLM.")
            doc_facts = self.store.load_facts(document_id) or self.graph.get_facts(document_id)
            doc_std = meta.get("accounting_standard")

        from .ocr_recovery import suggest_vlm_recovery_for_failed_checks
        from .quality import check_facts

        checks = check_facts(doc_facts, accounting_standard=doc_std)
        suggestions, rec_warnings = suggest_vlm_recovery_for_failed_checks(
            source_path, doc_facts, checks, self.settings
        )
        with self.lock:
            for fact_id, payload in suggestions.items():
                self.store.update_fact(
                    fact_id,
                    suggested_value=payload["suggested_value"],
                    suggested_raw_value=payload["suggested_raw_value"],
                    suggestion_note=payload["suggestion_note"],
                )
                self.graph.update_fact(
                    fact_id,
                    suggested_value=payload["suggested_value"],
                    suggested_raw_value=payload["suggested_raw_value"],
                    suggestion_note=payload["suggestion_note"],
                )
        return {
            "document_id": document_id,
            "suggestions_count": len(suggestions),
            "suggestions": suggestions,
            "checks": checks,
            "warnings": rec_warnings,
        }

    def compare_documents(
        self,
        left_document_id: str,
        right_document_id: str,
        statement: str,
        metric_code: str,
        operation: str = "difference",
        period_label: str | None = None,
        canonical_metric: str | None = None,
    ) -> dict:
        with self.lock:
            from .financial_tables import infer_standard_from_facts, resolve_code_for_standard

            def doc_standard(doc_id: str) -> str:
                meta = self.store.get_document_metadata(doc_id) or self.graph.get_report(doc_id) or {}
                std = meta.get("accounting_standard")
                if std in {"tt99", "tt200"}:
                    return std
                all_doc_facts = self.store.load_facts(doc_id) or self.graph.get_facts(doc_id)
                return infer_standard_from_facts(all_doc_facts)

            left_std = doc_standard(left_document_id)
            right_std = doc_standard(right_document_id)
            if canonical_metric:
                left_pair = resolve_code_for_standard(
                    statement, metric_code, left_std, canonical_metric=canonical_metric
                )
                right_pair = resolve_code_for_standard(
                    statement, metric_code, right_std, canonical_metric=canonical_metric
                )
            elif (
                left_std != right_std
                and left_std in {"tt99", "tt200"}
                and right_std in {"tt99", "tt200"}
            ):
                left_pair = resolve_code_for_standard(
                    statement, metric_code, left_std, source_standard=left_std
                )
                right_pair = resolve_code_for_standard(
                    statement, metric_code, right_std, source_standard=left_std
                )
            else:
                left_pair = (statement, metric_code)
                right_pair = (statement, metric_code)

            if left_pair is None:
                raise ValueError(
                    f"Chỉ tiêu không tồn tại trong chuẩn {left_std} của báo cáo {left_document_id}."
                )
            if right_pair is None:
                raise ValueError(
                    f"Chỉ tiêu không tồn tại trong chuẩn {right_std} của báo cáo {right_document_id}."
                )

            def pick_fact(doc_id: str, target_stmt: str, target_code: str) -> FinancialFact:
                facts = self.store.get_facts_by_code(doc_id, target_stmt, target_code)
                if not facts:
                    facts = self.graph.get_facts(
                        doc_id, statement=target_stmt, metric_code=target_code
                    )
                if period_label:
                    facts = [f for f in facts if f.period_label == period_label]
                if not facts:
                    raise ValueError(
                        f"Thiếu chỉ tiêu {target_stmt}.{target_code} ở báo cáo {doc_id}."
                    )
                facts.sort(key=lambda f: f.period_label or "", reverse=True)
                target_period = facts[0].period_label
                same_period = [f for f in facts if f.period_label == target_period]
                if len(same_period) != 1:
                    raise ValueError(f"Có nhiều số liệu trùng kỳ tại báo cáo {doc_id}.")
                return same_period[0]

            left = pick_fact(left_document_id, *left_pair)
            right = pick_fact(right_document_id, *right_pair)
            if operation in {"growth", "difference"} and left.period_label == right.period_label:
                # Cross-report comparison at the same period enforces scope, period_kind, and unit scaling.
                if "needs_review" in {left.quality, right.quality}:
                    raise ValueError("Có số liệu chưa khớp kiểm tra kế toán.")
                if left.scope != right.scope:
                    raise ValueError("Không trộn phạm vi báo cáo hoặc loại kỳ kế toán.")
                if left.period_kind != right.period_kind:
                    raise ValueError("Không trộn phạm vi báo cáo hoặc loại kỳ kế toán.")
                if not left.unit or not right.unit:
                    raise ValueError("Hai báo cáo thiếu đơn vị; cần đối chiếu đơn vị trước.")
                left_scale = _unit_scale(left.unit)
                right_scale = _unit_scale(right.unit)
                if left.unit == right.unit:
                    scale_left = Decimal(1)
                    scale_right = Decimal(1)
                    diff_unit = left.unit
                elif left_scale is not None and right_scale is not None:
                    scale_left = left_scale
                    scale_right = right_scale
                    diff_unit = left.unit
                else:
                    raise ValueError("Hai báo cáo khác đơn vị; cần đối chiếu đơn vị trước.")
                raw_a, raw_b = Decimal(str(left.value)), Decimal(str(right.value))
                if not raw_a.is_finite() or not raw_b.is_finite():
                    raise ValueError("Số liệu không hữu hạn; cần đối chiếu nguồn.")
                a, b = raw_a * scale_left, raw_b * scale_right
                if operation == "difference":
                    result = (a - b) / scale_left
                    formula = (
                        f"{raw_a} - {raw_b}"
                        if scale_left == scale_right
                        else f"({a} - {b}) / {scale_left}"
                    )
                    return {
                        "operation": "difference",
                        "value": str(result),
                        "formula": formula,
                        "unit": diff_unit,
                        "facts": [left.model_dump(), right.model_dump()],
                    }
                if b == 0:
                    raise ValueError("Không thể chia cho 0.")
                if b < 0:
                    raise ValueError("Nền âm: không tự diễn giải phần trăm chênh lệch.")
                return {
                    "operation": "growth",
                    "value": str((a - b) / b * 100),
                    "formula": f"({a} - {b}) / {b} * 100",
                    "unit": "%",
                    "facts": [left.model_dump(), right.model_dump()],
                }
            return calculate(operation, left, right, allow_cross_document=True)

    def get_metric_timeseries(
        self,
        ticker: str,
        statement: str,
        metric_code: str,
        *,
        canonical_metric: str | None = None,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Collect an ordered Decimal time series for a ticker across all ingested reports."""
        from decimal import Decimal

        from .calculator import CURRENCY_SCALES
        from .financial_tables import infer_standard_from_facts, resolve_code_for_standard

        clean_ticker = (ticker or "").strip().upper()
        if not clean_ticker:
            raise ValueError("Cần cung cấp mã cổ phiếu (ticker).")

        with self.lock:
            reports = [
                r
                for r in self.graph.list_reports()
                if str(r.get("ticker") or "").strip().upper() == clean_ticker
            ]
            if not reports:
                raise ValueError(f"Không tìm thấy báo cáo nào cho mã {clean_ticker}.")

            points_map: dict[tuple[str, str], FinancialFact] = {}
            for rep in sorted(reports, key=lambda r: (int(r.get("year") or 0), str(r.get("id")))):
                doc_id = str(rep["id"])
                meta = self.store.get_document_metadata(doc_id) or rep
                doc_std = meta.get("accounting_standard")
                all_facts = self.store.load_facts(doc_id) or self.graph.get_facts(doc_id)
                if doc_std not in {"tt99", "tt200"}:
                    doc_std = infer_standard_from_facts(all_facts)
                resolved = resolve_code_for_standard(
                    statement,
                    metric_code,
                    doc_std,
                    canonical_metric=canonical_metric,
                )
                if resolved is None:
                    continue
                tgt_stmt, tgt_code = resolved
                facts = self.store.get_facts_by_code(doc_id, tgt_stmt, tgt_code)
                if not facts:
                    facts = self.graph.get_facts(doc_id, statement=tgt_stmt, metric_code=tgt_code)
                for fact in facts:
                    if fact.quality == "needs_review":
                        continue
                    if scope and fact.scope != scope:
                        continue
                    p_label = fact.period_label or (str(fact.period) if fact.period else "")
                    if not p_label:
                        continue
                    key = (p_label, fact.scope or "unknown")
                    existing = points_map.get(key)
                    if existing is None or (
                        fact.quality == "verified" and existing.quality != "verified"
                    ):
                        points_map[key] = fact

            ordered = sorted(
                points_map.values(),
                key=lambda f: (f.period_label or str(f.period or ""), f.scope or ""),
            )
            growth_steps: list[dict[str, Any]] = []
            for idx in range(1, len(ordered)):
                prev_f, cur_f = ordered[idx - 1], ordered[idx]
                if prev_f.scope != cur_f.scope or prev_f.period_kind != cur_f.period_kind:
                    continue
                s1 = CURRENCY_SCALES.get(" ".join((prev_f.unit or "").casefold().split()))
                s2 = CURRENCY_SCALES.get(" ".join((cur_f.unit or "").casefold().split()))
                if not prev_f.unit or not cur_f.unit or (
                    prev_f.unit != cur_f.unit and (s1 is None or s2 is None)
                ):
                    continue
                scale1 = s1 if s1 is not None and s2 is not None else Decimal(1)
                scale2 = s2 if s1 is not None and s2 is not None else Decimal(1)
                v1 = Decimal(str(prev_f.value)) * scale1
                v2 = Decimal(str(cur_f.value)) * scale2
                diff = (v2 - v1) / scale1
                pct = ((v2 - v1) / v1 * Decimal(100)) if v1 > 0 else None
                growth_steps.append(
                    {
                        "from_period": prev_f.period_label,
                        "to_period": cur_f.period_label,
                        "scope": cur_f.scope,
                        "difference": str(diff),
                        "growth_percent": str(pct.quantize(Decimal("0.01"))) if pct is not None else None,
                        "unit": prev_f.unit,
                    }
                )
            return {
                "ticker": clean_ticker,
                "statement": statement,
                "metric_code": metric_code,
                "canonical_metric": canonical_metric,
                "points": [f.model_dump() for f in ordered],
                "growth_steps": growth_steps,
            }

    def _summarize_document_availability(
        self, document_id: str | None
    ) -> tuple[str, set[str], set[int], set[str]]:
        if not document_id:
            return "", set(), set(), set()
        scopes: set[str] = set()
        years: set[int] = set()
        period_labels: set[str] = set()
        for f in self.graph.get_facts(document_id):
            if f.scope in {"consolidated", "separate"}:
                scopes.add(f.scope)
            if f.period is not None:
                years.add(int(f.period))
            if f.period_label:
                period_labels.add(str(f.period_label))
        for ch in self.retriever.chunks:
            if ch.document_id != document_id:
                continue
            if ch.scope in {"consolidated", "separate"}:
                scopes.add(ch.scope)
            if ch.year is not None:
                years.add(int(ch.year))
        if hasattr(self.graph, "list_reports"):
            for rep in self.graph.list_reports():
                if str(rep.get("id")) == document_id:
                    if rep.get("scope") in {"consolidated", "separate"}:
                        scopes.add(str(rep["scope"]))
                    if rep.get("year") is not None:
                        years.add(int(rep["year"]))
        scope_text = (
            ", ".join(
                "báo cáo hợp nhất" if s == "consolidated" else "báo cáo riêng"
                for s in sorted(scopes)
            )
            if scopes
            else "báo cáo đã nạp"
        )
        periods_text = (
            ", ".join(sorted(period_labels))
            if period_labels
            else (", ".join(str(y) for y in sorted(years)) if years else "")
        )
        summary = f"Tài liệu '{document_id}' hiện có {scope_text}"
        if periods_text:
            summary += f" (các kỳ: {periods_text})"
        summary += "."
        return summary, scopes, years, period_labels

    @staticmethod
    def _classify_missing_data_response(resp: AskResponse, avail_summary: str) -> bool:
        if resp.reason_code == "company_not_found" or any(
            prefix in (resp.answer or "") for prefix in _MISSING_DATA_ANSWER_PREFIXES
        ):
            resp.answer_status = "insufficient_data"
            resp.reason_code = resp.reason_code or "missing_structured_data"
            if avail_summary and avail_summary not in resp.answer:
                resp.answer = f"{resp.answer.rstrip()} {avail_summary}"
            return True
        return False

    def _precheck_document_sufficiency(
        self,
        *,
        document_id: str | None,
        question: str,
        parsed_query: Any,
        evidence: list[Evidence],
        avail_summary: str,
        scopes: set[str],
        years: set[int],
        period_labels: set[str],
        warnings: list[str],
        rerank_used: bool,
        dense_used: bool,
        effective_use_llm: bool = False,
    ) -> AskResponse | None:
        from .financial_tables import fold
        from .metric_linking import build_metric_catalog, link_metric, normalize_metric_phrase

        # 1. Explicit scope mismatch ("riêng" vs "hợp nhất")
        if (
            parsed_query is not None
            and parsed_query.explicit_scope
            and not parsed_query.ambiguous_scope
            and scopes
            and parsed_query.scope not in scopes
        ):
            req_vi = "riêng" if parsed_query.scope == "separate" else "hợp nhất"
            return AskResponse(
                answer=(
                    f"Không đủ dữ liệu trong báo cáo: câu hỏi yêu cầu số liệu báo cáo {req_vi}, "
                    f"nhưng {avail_summary}"
                ),
                evidence=evidence,
                mode="evidence",
                answer_status="insufficient_data",
                reason_code="scope_not_in_document",
                warnings=warnings,
            )

        ev_blob = fold(" ".join(ev.text for ev in evidence))

        # 2. Requested reporting period / year does not exist in document facts or retrieved evidence
        if parsed_query is not None and parsed_query.period is not None:
            p = parsed_query.period
            year_in_facts = p.year in years
            year_in_ev = bool(re.search(rf"(?<!\d){p.year}(?!\d)", ev_blob))
            if (years or period_labels or evidence) and not year_in_facts and not year_in_ev:
                return AskResponse(
                    answer=(
                        f"Không đủ dữ liệu trong báo cáo: kỳ '{p.raw_text}' (năm {p.year}) "
                        f"không tồn tại trong tài liệu. {avail_summary}"
                    ),
                    evidence=evidence,
                    mode="evidence",
                    answer_status="insufficient_data",
                    reason_code="period_not_in_document",
                    warnings=warnings,
                )
            if p.kind in {"quarter", "half_year", "nine_months", "date"} and period_labels:
                cand_labels = (
                    set(p.flow_labels) | set(p.instant_end_labels) | set(p.instant_start_labels)
                )
                if not (cand_labels & period_labels):
                    sub_in_ev = False
                    if p.kind == "quarter" and p.quarter is not None:
                        q = p.quarter
                        roman = {1: "i", 2: "ii", 3: "iii", 4: "iv"}.get(q, str(q))
                        mmdd = {1: "31[/-]0?3", 2: "30[/-]0?6", 3: "30[/-]0?9", 4: "31[/-]12"}.get(
                            q, ""
                        )
                        sub_in_ev = bool(
                            re.search(rf"\b(?:q\s*{q}|quy\s*(?:{q}|{roman}))\b", ev_blob)
                            or (mmdd and re.search(rf"\b{mmdd}[/-]{p.year}\b", ev_blob))
                        )
                    elif p.kind == "half_year":
                        sub_in_ev = bool(
                            re.search(
                                r"\b(?:6\s*thang|6t\d*|ban\s*nien|nua\s*dau\s*nam|h1|30[/-]0?6)\b",
                                ev_blob,
                            )
                        )
                    elif p.kind == "nine_months":
                        sub_in_ev = bool(
                            re.search(r"\b(?:9\s*thang|9t\d*|9m|30[/-]0?9)\b", ev_blob)
                        )
                    elif p.kind == "date" and p.iso_date:
                        parts = p.iso_date.split("-")
                        if len(parts) == 3:
                            yyyy, mm, dd = parts
                            sub_in_ev = (
                                p.iso_date in ev_blob
                                or bool(
                                    re.search(
                                        rf"\b0?{int(dd)}[/-]0?{int(mm)}[/-]{yyyy}\b", ev_blob
                                    )
                                )
                            )
                    if not sub_in_ev:
                        return AskResponse(
                            answer=(
                                f"Không đủ dữ liệu trong báo cáo: kỳ '{p.raw_text}' "
                                f"không có trong tài liệu. {avail_summary}"
                            ),
                            evidence=evidence,
                            mode="evidence",
                            answer_status="insufficient_data",
                            reason_code="period_not_in_document",
                            warnings=warnings,
                        )

        if not evidence:
            return None

        # 3. Low retrieval/reranker relevance & zero matching FinancialFact
        folded_q = fold(question)
        is_calc_q = _looks_like_calculation_question(folded_q, question)
        norm_q_str = normalize_metric_phrase(question)
        q_content_toks = {
            t
            for t in re.findall(r"[a-z0-9]+", norm_q_str)
            if len(t) >= 2 and t not in _QUERY_STOPWORDS and not t.isdigit()
        }
        distinctive_q_toks = q_content_toks - _GENERIC_METRIC_HEAD_WORDS

        has_matching_fact = False
        has_any_doc_facts = False
        if document_id:
            with self.lock:
                doc_facts = self.graph.get_facts(document_id)
                has_any_doc_facts = bool(doc_facts)
                if doc_facts and parsed_query is not None and parsed_query.normalized_metric_query:
                    candidates, _ = build_metric_catalog(
                        self, document_id, ticker=parsed_query.ticker
                    )
                    db_candidates = [c for c in candidates if c.in_db]
                    linked = link_metric(
                        parsed_query.normalized_metric_query, db_candidates, threshold=0.72
                    )[:1]
                    if linked:
                        has_matching_fact = True
                if not has_matching_fact and doc_facts and distinctive_q_toks:
                    for f in doc_facts:
                        f_toks = set(
                            re.findall(r"[a-z0-9]+", normalize_metric_phrase(f.metric))
                        ) - _GENERIC_METRIC_HEAD_WORDS
                        if distinctive_q_toks & f_toks:
                            has_matching_fact = True
                            break

        # Derived composite financial concepts (e.g., Vốn lưu động, EBITDA, ROA/ROE) are checked by plan_formula
        is_composite_concept = any(term in folded_q for term in _DERIVED_COMPOSITE_CONCEPTS)
        if is_calc_q and is_composite_concept and has_any_doc_facts:
            return None

        max_score = max((float(ev.score) for ev in evidence), default=0.0)
        ev_toks = set(re.findall(r"[a-z0-9]+", normalize_metric_phrase(ev_blob)))
        content_overlap = len(q_content_toks & ev_toks)
        distinctive_overlap = len(distinctive_q_toks & ev_toks)

        low_conf = not has_matching_fact and (
            (rerank_used and max_score < -1.5)
            or (not rerank_used and max_score < 0.08)
            or (not dense_used and bool(q_content_toks) and content_overlap == 0)
            or (
                effective_use_llm
                and not dense_used
                and bool(distinctive_q_toks)
                and distinctive_overlap == 0
            )
        )

        if low_conf:
            missing_target = (
                parsed_query.metric_query
                if (parsed_query is not None and parsed_query.metric_query)
                else question.strip()
            )
            return AskResponse(
                answer=(
                    f"Không đủ dữ liệu trong báo cáo: không tìm thấy chỉ tiêu hoặc thông tin "
                    f"liên quan tới '{missing_target}'. {avail_summary}"
                ),
                evidence=evidence,
                mode="evidence",
                answer_status="insufficient_data",
                reason_code="low_retrieval_confidence",
                warnings=warnings,
            )
        return None

    @staticmethod
    def _select_planner_candidate_facts(
        all_doc_facts: list[FinancialFact],
        folded_q: str,
        parsed_query: Any,
    ) -> list[FinancialFact]:
        from .financial_tables import fold
        from .metric_linking import normalize_metric_phrase

        valid = [f for f in all_doc_facts if f.quality != "needs_review"] or list(all_doc_facts)
        avail_scopes = {f.scope for f in valid if f.scope in {"consolidated", "separate"}}
        if (
            parsed_query is not None
            and parsed_query.explicit_scope
            and parsed_query.scope in avail_scopes
        ):
            scoped = [f for f in valid if f.scope == parsed_query.scope]
        elif "consolidated" in avail_scopes and len(avail_scopes) > 1:
            scoped = [f for f in valid if f.scope == "consolidated"]
        else:
            scoped = valid

        q_tokens = {
            tok
            for tok in re.findall(r"\w+", f"{folded_q} {normalize_metric_phrase(folded_q)}")
            if len(tok) >= 2
        }
        main_scored: list[tuple[int, int, FinancialFact]] = []
        extra_scored: list[tuple[int, int, FinancialFact]] = []
        for idx_f, fact in enumerate(scoped):
            f_tokens = set(re.findall(r"\w+", fold(fact.metric)))
            if fact.period_label:
                f_tokens.update(re.findall(r"\w+", fold(fact.period_label)))
            overlap = len(q_tokens & f_tokens)
            verified_bonus = 2 if fact.quality != "needs_review" else -5
            item = (overlap * 3 + verified_bonus, -idx_f, fact)
            if fact.statement in {"balance", "income", "cashflow"}:
                main_scored.append(item)
            else:
                extra_scored.append(item)
        main_scored.sort(key=lambda it: (-it[0], -it[1]))
        extra_scored.sort(key=lambda it: (-it[0], -it[1]))
        # Send the ENTIRE main financial statements catalog (plus top relevant note table/chart facts)
        # so multi-step formulas never drop required components and missing variables are detected reliably.
        selected = [it[2] for it in main_scored[:120]]
        remaining_budget = max(0, 150 - len(selected))
        if remaining_budget:
            selected.extend(it[2] for it in extra_scored[: min(40, remaining_budget)])
        return selected

    def _prepare_compute_then_synthesize(
        self,
        document_id: str,
        question: str,
        parsed_query: Any,
        evidence: list[Evidence],
    ) -> tuple[list[Evidence], list[str], set[str]]:
        """Pre-compute local Decimal metrics/ratios & expand 1-hop EXPLAINED_BY notes for reasoning."""
        from .answers import decimal_vi, matches_numeric_source, number, safe_quantize_str
        from .financial_tables import fold
        from .metric_linking import build_metric_catalog, link_metric, normalize_metric_phrase

        computed_lines: list[str] = []
        precomputed_numbers: set[str] = set()

        def _record_decimal(dec_val: Decimal, unit: str | None) -> None:
            if not dec_val.is_finite():
                return
            precomputed_numbers.add(str(dec_val))
            precomputed_numbers.add(safe_quantize_str(dec_val))
            sc = _unit_scale(unit)
            if sc is not None:
                scaled = dec_val * sc
                precomputed_numbers.add(str(scaled))
                precomputed_numbers.add(safe_quantize_str(scaled))

        with self.lock:
            chunk_map = {c.id: c for c in self.retriever.chunks if c.document_id == document_id}
            valid_facts = [
                f
                for f in self.graph.get_facts(document_id)
                if f.quality != "needs_review"
                and f.unit
                and f.scope in {"consolidated", "separate"}
                and f.period_label
                and f.period is not None
                and f.chunk_id in chunk_map
                and matches_numeric_source(f, chunk_map[f.chunk_id])
            ]
            if not valid_facts:
                if self.settings.graph_expand_context and evidence:
                    evidence = self.retriever.expand_with_graph_context(
                        evidence, document_id=document_id, max_extra=3
                    )
                return evidence, [], set()

            avail_scopes = {f.scope for f in valid_facts}
            if (
                parsed_query is not None
                and parsed_query.explicit_scope
                and parsed_query.scope in avail_scopes
            ):
                scoped_facts = [f for f in valid_facts if f.scope == parsed_query.scope]
            elif "consolidated" in avail_scopes:
                scoped_facts = [f for f in valid_facts if f.scope == "consolidated"]
            else:
                scoped_facts = valid_facts

            norm_q = normalize_metric_phrase(question)
            folded_q = fold(question)
            q_toks = {
                t
                for t in re.findall(r"[a-z0-9]+", norm_q)
                if len(t) >= 2 and t not in _QUERY_STOPWORDS and not t.isdigit()
            }

            leverage_intent = any(
                k in norm_q or k in folded_q
                for k in (
                    "no",
                    "von chu so huu",
                    "don bay",
                    "an toan",
                    "suc khoe",
                    "thanh toan",
                    "rui ro",
                    "co cau nguon von",
                )
            )
            profit_intent = any(
                k in norm_q or k in folded_q
                for k in (
                    "loi nhuan",
                    "doanh thu",
                    "bien",
                    "hieu qua",
                    "sinh loi",
                    "suc khoe",
                    "xu huong",
                    "ket qua kinh doanh",
                )
            )

            target_keys: set[tuple[str, str]] = set()
            if leverage_intent:
                target_keys.update(
                    {
                        ("balance", "100"),
                        ("balance", "270"),
                        ("balance", "280"),
                        ("balance", "300"),
                        ("balance", "310"),
                        ("balance", "400"),
                    }
                )
            if profit_intent:
                target_keys.update({("income", "10"), ("income", "20"), ("income", "60")})

            if parsed_query is not None and parsed_query.normalized_metric_query:
                candidates, _ = build_metric_catalog(
                    self, document_id, ticker=parsed_query.ticker
                )
                for lm in link_metric(
                    parsed_query.normalized_metric_query, candidates, threshold=0.60
                )[:4]:
                    if lm.candidate.metric_code:
                        target_keys.add((lm.candidate.statement, str(lm.candidate.metric_code)))

            ev_chunk_ids = {ev.chunk_id for ev in evidence}
            matched_facts: list[FinancialFact] = []
            seen_fact_ids: set[str] = set()
            for f in scoped_facts:
                key = (f.statement, str(f.metric_code or ""))
                f_toks = {
                    t
                    for t in re.findall(r"[a-z0-9]+", normalize_metric_phrase(f.metric))
                    if len(t) >= 2 and t not in _QUERY_STOPWORDS
                }
                if (
                    key in target_keys
                    or bool(q_toks and (q_toks & f_toks))
                    or (f.chunk_id in ev_chunk_ids and len(matched_facts) < 8)
                ) and f.id not in seen_fact_ids:
                    seen_fact_ids.add(f.id)
                    matched_facts.append(f)

            # Ensure supporting chunks of matched facts are in evidence, then expand 1-hop EXPLAINED_BY notes.
            added_chunks = 0
            for f in matched_facts:
                if f.chunk_id not in ev_chunk_ids and f.chunk_id in chunk_map and added_chunks < 4:
                    evidence = [*evidence, self.retriever._build_evidence(chunk_map[f.chunk_id], 0.55)]
                    ev_chunk_ids.add(f.chunk_id)
                    added_chunks += 1

            evidence = self.retriever.expand_with_graph_context(
                evidence, document_id=document_id, max_extra=4
            )
            cid_to_cite = {ev.chunk_id: idx for idx, ev in enumerate(evidence, 1)}

            # Group matched facts by metric and sort newest period first
            groups: dict[tuple[str, str], list[FinancialFact]] = {}
            for f in matched_facts:
                gkey = (f.statement, str(f.metric_code or fold(f.metric)))
                groups.setdefault(gkey, []).append(f)

            for gkey, gfacts in list(groups.items())[:8]:
                gfacts.sort(key=lambda x: x.period_label or "", reverse=True)
                dedup_periods: list[FinancialFact] = []
                seen_pl: set[str] = set()
                for gf in gfacts:
                    if gf.period_label and gf.period_label not in seen_pl:
                        seen_pl.add(gf.period_label)
                        dedup_periods.append(gf)
                for gf in dedup_periods[:2]:
                    cite = cid_to_cite.get(gf.chunk_id)
                    cite_tag = f" [{cite}]" if cite else ""
                    code_str = f" (mã {gf.metric_code})" if gf.metric_code else ""
                    computed_lines.append(
                        f"- Dữ kiện gốc: {gf.metric}{code_str} — kỳ {gf.period_label}: "
                        f"{number(gf.value)} {gf.unit}{cite_tag}"
                    )
                    _record_decimal(Decimal(str(gf.value)), gf.unit)

                if len(dedup_periods) >= 2:
                    curr, prev = dedup_periods[0], dedup_periods[1]
                    if curr.period_kind == prev.period_kind:
                        c1 = cid_to_cite.get(curr.chunk_id)
                        c2 = cid_to_cite.get(prev.chunk_id)
                        cites = " ".join(f"[{c}]" for c in dict.fromkeys([c1, c2]) if c)
                        cite_suffix = f" {cites}" if cites else ""
                        try:
                            diff_res = calculate("difference", curr, prev)
                            d_val = Decimal(diff_res["value"])
                            _record_decimal(d_val, diff_res["unit"])
                            sign_p = "+" if d_val > 0 else ""
                            computed_lines.append(
                                f"- Chênh lệch {curr.metric} ({curr.period_label} so với {prev.period_label}): "
                                f"{sign_p}{decimal_vi(d_val)} {diff_res['unit']}{cite_suffix}"
                            )
                            if Decimal(str(prev.value)) > 0:
                                gr_res = calculate("growth", curr, prev)
                                g_val = Decimal(gr_res["value"])
                                _record_decimal(g_val, "%")
                                g_sign = "+" if g_val > 0 else ""
                                computed_lines.append(
                                    f"- Tăng trưởng {curr.metric} ({curr.period_label} so với {prev.period_label}): "
                                    f"{g_sign}{decimal_vi(g_val)} %{cite_suffix}"
                                )
                        except ValueError:
                            pass

            def _latest_fact(
                stmt: str, codes: set[str], period_lbl: str | None = None
            ) -> FinancialFact | None:
                cands = [
                    f
                    for f in scoped_facts
                    if f.statement == stmt
                    and str(f.metric_code or "") in codes
                    and (period_lbl is None or f.period_label == period_lbl)
                ]
                if not cands:
                    return None
                cands.sort(key=lambda x: x.period_label or "", reverse=True)
                return cands[0]

            def _ensure_cited(fact: FinancialFact) -> int | None:
                nonlocal evidence
                if fact.chunk_id not in cid_to_cite and fact.chunk_id in chunk_map:
                    evidence = [
                        *evidence,
                        self.retriever._build_evidence(chunk_map[fact.chunk_id], 0.50),
                    ]
                    cid_to_cite[fact.chunk_id] = len(evidence)
                return cid_to_cite.get(fact.chunk_id)

            # Pre-compute key financial ratios with evaluate_formula using Decimal
            if leverage_intent:
                f_debt = _latest_fact("balance", {"300"})
                if f_debt is not None:
                    f_eq = _latest_fact("balance", {"400"}, f_debt.period_label)
                    if f_eq is not None and Decimal(str(f_eq.value)) > 0:
                        try:
                            de_times = evaluate_formula(
                                "f_debt / f_eq",
                                {f_debt.id: f_debt, f_eq.id: f_eq},
                                result_unit="lần",
                                var_to_fact_id={"f_debt": f_debt.id, "f_eq": f_eq.id},
                            )
                            de_pct = evaluate_formula(
                                "f_debt / f_eq * 100",
                                {f_debt.id: f_debt, f_eq.id: f_eq},
                                result_unit="%",
                                var_to_fact_id={"f_debt": f_debt.id, "f_eq": f_eq.id},
                            )
                            v_times = Decimal(de_times["value"])
                            v_pct = Decimal(de_pct["value"])
                            _record_decimal(v_times, "lần")
                            _record_decimal(v_pct, "%")
                            c1, c2 = _ensure_cited(f_debt), _ensure_cited(f_eq)
                            ct = " ".join(f"[{c}]" for c in dict.fromkeys([c1, c2]) if c)
                            computed_lines.append(
                                f"- Hệ số Nợ phải trả / Vốn chủ sở hữu (kỳ {f_debt.period_label}): "
                                f"{decimal_vi(v_times)} lần (tương đương {decimal_vi(v_pct)} %) {ct}".rstrip()
                            )
                        except ValueError:
                            pass
                    f_assets = _latest_fact("balance", {"280", "270"}, f_debt.period_label)
                    if (
                        f_assets is not None
                        and Decimal(str(f_assets.value)) > 0
                        and ("tong" in fold(f_assets.metric) or str(f_assets.metric_code) == "280")
                    ):
                        try:
                            da_pct = evaluate_formula(
                                "f_debt / f_assets * 100",
                                {f_debt.id: f_debt, f_assets.id: f_assets},
                                result_unit="%",
                                var_to_fact_id={"f_debt": f_debt.id, "f_assets": f_assets.id},
                            )
                            v_da = Decimal(da_pct["value"])
                            _record_decimal(v_da, "%")
                            c1, c2 = _ensure_cited(f_debt), _ensure_cited(f_assets)
                            ct = " ".join(f"[{c}]" for c in dict.fromkeys([c1, c2]) if c)
                            computed_lines.append(
                                f"- Tỷ trọng Nợ phải trả / Tổng tài sản (kỳ {f_debt.period_label}): "
                                f"{decimal_vi(v_da)} % {ct}".rstrip()
                            )
                        except ValueError:
                            pass

                f_ca = _latest_fact("balance", {"100"})
                if f_ca is not None:
                    f_cl = _latest_fact("balance", {"310"}, f_ca.period_label)
                    if f_cl is not None and Decimal(str(f_cl.value)) > 0:
                        try:
                            cr_res = evaluate_formula(
                                "f_ca / f_cl",
                                {f_ca.id: f_ca, f_cl.id: f_cl},
                                result_unit="lần",
                                var_to_fact_id={"f_ca": f_ca.id, "f_cl": f_cl.id},
                            )
                            wc_res = evaluate_formula(
                                "f_ca - f_cl",
                                {f_ca.id: f_ca, f_cl.id: f_cl},
                                result_unit=f_ca.unit,
                                var_to_fact_id={"f_ca": f_ca.id, "f_cl": f_cl.id},
                            )
                            v_cr = Decimal(cr_res["value"])
                            v_wc = Decimal(wc_res["value"])
                            _record_decimal(v_cr, "lần")
                            _record_decimal(v_wc, wc_res["unit"])
                            c1, c2 = _ensure_cited(f_ca), _ensure_cited(f_cl)
                            ct = " ".join(f"[{c}]" for c in dict.fromkeys([c1, c2]) if c)
                            computed_lines.append(
                                f"- Hệ số thanh toán hiện hành TSNH / Nợ ngắn hạn (kỳ {f_ca.period_label}): "
                                f"{decimal_vi(v_cr)} lần; Vốn lưu động ròng: {decimal_vi(v_wc)} {wc_res['unit']} {ct}".rstrip()
                            )
                        except ValueError:
                            pass

            if profit_intent:
                f_rev = _latest_fact("income", {"10"})
                if f_rev is not None and Decimal(str(f_rev.value)) > 0:
                    for code_m, label_m in (("20", "Biên lợi nhuận gộp"), ("60", "Biên lợi nhuận ròng (ROS)")):
                        f_num = _latest_fact("income", {code_m}, f_rev.period_label)
                        if f_num is not None:
                            try:
                                m_res = evaluate_formula(
                                    "f_num / f_rev * 100",
                                    {f_num.id: f_num, f_rev.id: f_rev},
                                    result_unit="%",
                                    var_to_fact_id={"f_num": f_num.id, "f_rev": f_rev.id},
                                )
                                v_m = Decimal(m_res["value"])
                                _record_decimal(v_m, "%")
                                c1, c2 = _ensure_cited(f_num), _ensure_cited(f_rev)
                                ct = " ".join(f"[{c}]" for c in dict.fromkeys([c1, c2]) if c)
                                computed_lines.append(
                                    f"- {label_m} (kỳ {f_rev.period_label}): {decimal_vi(v_m)} % {ct}".rstrip()
                                )
                            except ValueError:
                                pass

        return evidence, computed_lines, precomputed_numbers

    @staticmethod
    def _enrich_all_qualitative_query(question: str) -> str:
        from .financial_tables import fold

        qf = fold(question)
        extras: list[str] = []
        if any(t in qf for t in ("kiem toan", "y kien")):
            extras.append(
                "báo cáo kiểm toán soát xét ý kiến chấp nhận toàn phần ngoại trừ nhấn mạnh"
            )
        if any(t in qf for t in ("nhan su", "nhan vien", "lao dong")):
            extras.append("số lượng nhân viên lao động cán bộ nhân sự cuối kỳ đầu kỳ")
        if any(t in qf for t in ("no xau", "kho doi", "du phong")):
            extras.append("nợ xấu phải thu khó đòi dự phòng phải thu ngắn hạn dài hạn")
        if any(t in qf for t in ("su kien sau", "sau ngay ket thuc")):
            extras.append("sự kiện phát sinh sau ngày kết thúc kỳ kế toán")
        if not extras:
            return question
        return f"{question}\n{' '.join(extras)}"

    def _ask_all_companies_qualitative(
        self,
        question: str,
        targets: list[dict[str, Any]],
        *,
        effective_use_llm: bool,
        explicit_use_llm: bool,
        warnings: list[str],
        lexical_label: str,
        graph_label: str,
    ) -> AskResponse:
        """Branch 2 (ALL_MAP_REDUCE_QUALITATIVE): local per-doc Map + single-shot Reduce."""
        from . import colab_client
        from .answers import ALL_MISSING_LABEL
        from .financial_tables import fold

        search_query = self._enrich_all_qualitative_query(question)
        # Meaningful tokens used to reject unrelated noise chunks during per-doc Map.
        q_norm_toks = {
            tok
            for tok in re.findall(r"[a-z0-9]+", fold(search_query))
            if len(tok) >= 2 and tok not in _QUERY_STOPWORDS and not tok.isdigit()
        }
        generic_all_toks = {
            "doanh", "nghiep", "cong", "ty", "bao", "cao", "cac", "trong", "giua",
            "tat", "ca", "toan", "bo", "so", "sanh", "xep", "hang", "top", "bottom",
            "thong", "ke", "tong", "hop", "liet", "doi", "chieu", "nhung", "nao",
            "nhat", "thap", "lon", "nho", "nam", "quy", "ky", "sau", "nguoi",
            "hoat", "dong", "tinh", "hinh", "luong", "ngay", "cuoi", "dau", "tai",
            "ban", "cho", "den", "cua", "voi", "muc", "chi", "tieu", "kinh", "thu",
            "phan", "can", "nhu", "the", "khac", "tu", "va", "co",
        }
        q_signal_toks = q_norm_toks - generic_all_toks or q_norm_toks

        precomputed_vec: list[float] | None = None
        if (
            self.settings.colab_embeddings_enabled
            and self.settings.colab_gpu_url
            and (self.retriever.embeddings or hasattr(self.store, "search_embeddings"))
        ):
            try:
                q_vecs = colab_client.embed_texts(self.settings, [search_query])
                if q_vecs:
                    precomputed_vec = q_vecs[0]
            except colab_client.ColabGPUError:
                precomputed_vec = None

        per_doc_chars = max(320, min(750, 10200 // max(len(targets), 1)))
        all_evidence: list[Evidence] = []
        map_records: list[dict[str, Any]] = []

        # Map phase: retrieve top_k=2 strictly inside each document_id (no per-doc LLM calls).
        with self.lock:
            for target in targets:
                doc_id = target["document_id"]
                ticker = target["ticker"]
                hits = self.retriever.search(
                    search_query,
                    2,
                    doc_id,
                    enable_dense=precomputed_vec is not None,
                    dense_query_vector=precomputed_vec,
                    enable_rerank=False,
                    enable_graph_expand=False,
                )
                relevant: list[Evidence] = []
                for ev in hits:
                    ev_toks = set(re.findall(r"[a-z0-9]+", fold(ev.text)))
                    overlap = len(q_signal_toks & ev_toks)
                    if precomputed_vec is not None:
                        ok = float(ev.score) >= 0.12 or overlap >= 1
                    else:
                        ok = float(ev.score) >= 0.05 and overlap >= 1
                    if ok:
                        relevant.append(ev)

                if not relevant:
                    map_records.append(
                        {
                            "ticker": ticker,
                            "document_id": doc_id,
                            "found": False,
                            "citations": [],
                            "pages": [],
                            "excerpt": ALL_MISSING_LABEL,
                        }
                    )
                    continue

                citations: list[int] = []
                pages: list[int] = []
                excerpts: list[str] = []
                remaining = per_doc_chars
                for ev in relevant:
                    if remaining < 120 and excerpts:
                        break
                    focused = _focus_evidence_text(
                        search_query, ev.text, max_chars=min(remaining, per_doc_chars)
                    )
                    if not focused:
                        continue
                    cite_idx = len(all_evidence) + 1
                    all_evidence.append(ev)
                    citations.append(cite_idx)
                    pages.append(ev.page)
                    excerpts.append(focused)
                    remaining -= len(focused)

                if not excerpts:
                    map_records.append(
                        {
                            "ticker": ticker,
                            "document_id": doc_id,
                            "found": False,
                            "citations": [],
                            "pages": [],
                            "excerpt": ALL_MISSING_LABEL,
                        }
                    )
                    continue

                map_records.append(
                    {
                        "ticker": ticker,
                        "document_id": doc_id,
                        "found": True,
                        "citations": citations,
                        "pages": pages,
                        "excerpt": " / ".join(excerpts),
                    }
                )

        tickers_str = ", ".join(t["ticker"] for t in targets)
        found_count = sum(1 for rec in map_records if rec["found"])
        missing_count = len(map_records) - found_count
        missing_tickers = [rec["ticker"] for rec in map_records if not rec["found"]]

        logger.info(
            "ALL QA [ALL_MAP_REDUCE_QUALITATIVE] scanned=%d (%s) found=%d missing=%d",
            len(targets),
            tickers_str,
            found_count,
            missing_count,
        )

        # Build deterministic local Reduce table (also used as fallback if LLM Reduce fails).
        summary_line = (
            f"Đã quét {len(targets)} doanh nghiệp: {tickers_str} "
            f"(Tìm thấy: {found_count} | Không công bố / Chưa tìm thấy: {missing_count})."
        )
        local_lines: list[str] = [
            f"Tổng hợp đối chiếu qua {len(targets)} doanh nghiệp (Map-Reduce cục bộ):",
            summary_line,
            "",
            "| Mã CK | Thông tin trích xuất từ báo cáo | Nguồn |",
            "|---|---|---|",
        ]
        for rec in map_records:
            if rec["found"]:
                snippet = re.sub(r"\s+", " ", rec["excerpt"]).strip().replace("|", "\\|")
                if len(snippet) > 360:
                    snippet = _truncate_clean_boundary(snippet, 360) + "…"
                cite_tags = " ".join(f"[{c}]" for c in rec["citations"])
                page_tags = ", ".join(f"Tr.{p}" for p in dict.fromkeys(rec["pages"]))
                local_lines.append(f"| {rec['ticker']} | {snippet} | {cite_tags} {page_tags} |")
            else:
                local_lines.append(f"| {rec['ticker']} | {ALL_MISSING_LABEL} | - |")
        local_table = "\n".join(local_lines)

        if any(ev.extraction_method == "ocr" for ev in all_evidence):
            warnings.append("Đoạn trích lấy từ OCR; hãy đối chiếu chữ và số với trang PDF gốc.")

        base_steps = [
            f"Nhánh thực thi: ALL_MAP_REDUCE_QUALITATIVE (Map: top_k=2/báo cáo bằng TF-IDF + {lexical_label} + {graph_label}).",
            f"Đã quét {len(targets)} doanh nghiệp: {tickers_str} (tìm thấy: {found_count}, thiếu: {missing_count}).",
        ]

        if effective_use_llm and self.settings.colab_gpu_url and found_count > 0:
            ev_blocks: list[str] = []
            ticker_by_cite: dict[int, str] = {}
            for rec in map_records:
                for cite_idx in rec["citations"]:
                    ticker_by_cite[cite_idx] = rec["ticker"]
            for idx, ev in enumerate(all_evidence, 1):
                t_tag = ticker_by_cite.get(idx, "")
                focused = _focus_evidence_text(search_query, ev.text, max_chars=per_doc_chars)
                ev_blocks.append(
                    f"[{idx}] Mã CK: {t_tag} — Trang {ev.page}: [LOẠI: VĂN BẢN THUYẾT MINH]\n{focused}"
                )
            evidence_text = "\n\n".join(ev_blocks)
            if len(evidence_text) > 11500:
                evidence_text = _truncate_clean_boundary(evidence_text, 11500)

            missing_note = (
                f" Các doanh nghiệp không tìm thấy bằng chứng (BẮT BUỘC ghi '{ALL_MISSING_LABEL}'): "
                + ", ".join(missing_tickers)
                + "."
                if missing_tickers
                else ""
            )
            reduce_question = (
                f"{question}\n"
                f"(Yêu cầu Reduce đa doanh nghiệp: trình bày bảng hoặc danh sách ngắn gọn cho TẤT CẢ "
                f"{len(targets)} doanh nghiệp đã quét [{tickers_str}]. "
                "Sao chép NGUYÊN VĂN mọi con số từ Bằng chứng và gắn mã [1], [2]... ở cuối mỗi dòng có nguồn."
                f"{missing_note} Tuyệt đối không bịa số liệu hoặc suy diễn cho doanh nghiệp thiếu dữ liệu.)"
            )
            try:
                synth_answer, model_name, elapsed = colab_client.synthesize(
                    self.settings,
                    reduce_question,
                    evidence_text,
                    mode="multi_doc_reduce",
                    max_new_tokens=1024,
                )
                _ = colab_client.consume_last_synthesize_contract()
                _ = colab_client.consume_last_pot_result()
                validation_err = colab_client.validate_output(
                    synth_answer, all_evidence, question, allow_missing_rows=True
                )
                if (
                    validation_err
                    and synth_answer.strip()
                    and (
                        "thiếu trích dẫn hợp lệ" in validation_err
                        or "nêu số không đối chiếu được" in validation_err
                    )
                ):
                    repair_q = (
                        f"{reduce_question}\n"
                        "(Chỉ giữ thông tin có trong Bằng chứng, chép NGUYÊN VĂN số liệu và gắn [1], [2]... ở cuối mỗi dòng.)"
                    )
                    retry_answer, retry_model, retry_elapsed = colab_client.synthesize(
                        self.settings,
                        repair_q,
                        evidence_text,
                        mode="multi_doc_reduce",
                        max_new_tokens=1024,
                    )
                    _ = colab_client.consume_last_synthesize_contract()
                    _ = colab_client.consume_last_pot_result()
                    retry_err = colab_client.validate_output(
                        retry_answer, all_evidence, question, allow_missing_rows=True
                    )
                    if retry_err is None:
                        synth_answer = retry_answer
                        model_name = retry_model or model_name
                        elapsed = (elapsed or 0.0) + (retry_elapsed or 0.0)
                        validation_err = None
                    else:
                        validation_err = retry_err
                if validation_err is None:
                    final_answer = (
                        synth_answer
                        if summary_line in synth_answer
                        else f"{synth_answer.rstrip()}\n\n{summary_line}"
                    )
                    return AskResponse(
                        answer=final_answer,
                        evidence=all_evidence,
                        mode="llm",
                        warnings=warnings,
                        llm_model=model_name,
                        llm_elapsed_seconds=elapsed,
                        answer_status="answered",
                        reason_code="all_companies_map_reduce_llm",
                        steps=[
                            *base_steps,
                            "Reduce: 1 lần gọi Colab GPU LLM tổng hợp bảng đối chiếu và hậu kiểm validate_output.",
                        ],
                    )
                warnings.append(validation_err)
            except colab_client.ColabGPUError as exc:
                msg = str(exc)
                if "bằng chứng gốc" in msg.lower():
                    warnings.append(msg)
                else:
                    warnings.append(f"Colab GPU không khả dụng ({msg}); trả về bảng đối chiếu cục bộ.")
        elif explicit_use_llm and not self.settings.colab_gpu_url:
            warnings.append(
                "Đã bỏ qua use_llm: chưa cấu hình COLAB_GPU_URL, hệ thống trả bảng trích đoạn Map-Reduce cục bộ."
            )

        return AskResponse(
            answer=local_table,
            evidence=all_evidence,
            mode="evidence",
            warnings=warnings,
            answer_status="answered" if found_count > 0 else "insufficient_data",
            reason_code="all_companies_map_reduce_local",
            steps=[
                *base_steps,
                "Reduce cục bộ: lập bảng trích đoạn gốc theo từng mã CK kèm trang PDF (không gọi LLM rời từng công ty).",
            ],
        )

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        document_id: str | None = None,
        use_llm: bool | None = None,
        document_ids: list[str] | None = None,
    ) -> AskResponse:
        warnings: list[str] = []
        explicit_use_llm = use_llm is True
        effective_use_llm = (
            self.settings.llm_default_enabled if use_llm is None else bool(use_llm)
        )
        target_k = top_k or self.settings.retrieval_top_k
        backend_name = getattr(self.store, "backend_name", "sqlite_fts5")
        lexical_label = (
            "PostgreSQL FTS (unaccent)"
            if backend_name == "postgres_pgvector"
            else "SQLite FTS5 BM25"
        )
        graph_label = (
            "Neo4j"
            if getattr(self.graph, "backend_name", "networkx") == "neo4j"
            else "Knowledge Graph"
        )
        evidence: list[Evidence] = []
        needs_remote_dense = False
        active_rerank_backend = "none"
        rerank_used = False
        dense_used = False
        avail_summary = ""
        doc_scopes: set[str] = set()
        doc_years: set[int] = set()
        doc_period_labels: set[str] = set()
        all_qual_targets: list[dict[str, Any]] | None = None
        with self.lock:
            from .answers import (
                INTENTS,
                all_companies_quantitative_answer,
                answer_from_intent_payload,
                collect_all_company_targets,
                decimal_vi,
                detect_multi_document_targets,
                factual_answer,
                is_all_companies_query,
                matches_numeric_source,
                multi_document_answer,
                number,
                safe_quantize_str,
                structured_table_or_chart_answer,
            )
            from .financial_tables import fold
            from .metric_linking import (
                resolve_target_document,
                structured_metric_linking_answer,
            )
            from .reranker import (
                RerankError,
                effective_rerank_backend,
                effective_rerank_candidates,
                rerank_dispatch,
            )

            reports = {chunk.document_id for chunk in self.retriever.chunks}
            if document_ids:
                missing_ids = [did for did in document_ids if did not in reports]
                if missing_ids:
                    return AskResponse(
                        answer="Không có nội dung đã lập chỉ mục cho báo cáo được chọn.",
                        evidence=[],
                        mode="evidence",
                        answer_status="insufficient_evidence",
                        reason_code="document_not_indexed",
                        warnings=warnings,
                    )
                if len(document_ids) == 1 and not document_id:
                    document_id = document_ids[0]
            if not document_id and ((document_ids and len(document_ids) >= 2) or len(reports) > 1):
                explicit_multi = bool(document_ids and len(document_ids) >= 2)
                is_all_intent = is_all_companies_query(question)
                if explicit_multi or is_all_intent:
                    all_targets = collect_all_company_targets(
                        self, question, explicit_doc_ids=document_ids
                    )
                    if len(all_targets) >= 3 or (is_all_intent and len(all_targets) >= 2):
                        quant_res = all_companies_quantitative_answer(self, question, all_targets)
                        if quant_res is not None:
                            if explicit_use_llm:
                                quant_res.warnings.append(
                                    "Đã bỏ qua use_llm: câu hỏi xếp hạng/so sánh số liệu đa doanh nghiệp được giải bằng dữ kiện có cấu trúc và phép tính Decimal cục bộ."
                                )
                            return quant_res
                        all_qual_targets = all_targets
                if all_qual_targets is None:
                    multi_targets = detect_multi_document_targets(
                        self, question, explicit_doc_ids=document_ids
                    )
                    if multi_targets and len(multi_targets) >= 2:
                        multi_res = multi_document_answer(self, question, multi_targets)
                        if multi_res is not None:
                            if explicit_use_llm:
                                multi_res.warnings.append(
                                    "Đã bỏ qua use_llm: câu hỏi so sánh/chuỗi thời gian được giải bằng quy tắc và phép tính Decimal cục bộ."
                                )
                            return multi_res
                        named_targets = collect_all_company_targets(
                            self, question, explicit_doc_ids=multi_targets
                        )
                        if len(named_targets) >= 2:
                            all_qual_targets = named_targets
            if all_qual_targets is None:
                resolved_doc_id, parsed_query, doc_err = resolve_target_document(
                    self, question, document_id
                )
                if doc_err is not None:
                    self._classify_missing_data_response(doc_err, "")
                    doc_err.warnings = [*warnings, *doc_err.warnings]
                    return doc_err
                if not document_id and resolved_doc_id:
                    document_id = resolved_doc_id
                if not document_id and len(reports) == 1:
                    document_id = next(iter(reports))
                if not document_id and len(reports) > 1:
                    return AskResponse(
                        answer="Hãy chọn một báo cáo để tránh trộn dữ liệu từ nhiều tài liệu.",
                        evidence=[],
                        mode="evidence",
                        answer_status="needs_clarification",
                        reason_code="document_required",
                        warnings=warnings,
                    )
                if document_id and document_id not in reports:
                    return AskResponse(
                        answer="Không có nội dung đã lập chỉ mục cho báo cáo được chọn.",
                        evidence=[],
                        mode="evidence",
                        answer_status="insufficient_evidence",
                        reason_code="document_not_indexed",
                        warnings=warnings,
                    )
                avail_summary, doc_scopes, doc_years, doc_period_labels = (
                    self._summarize_document_availability(document_id)
                )
                exact = factual_answer(self, question, document_id)
                if exact and not (
                    effective_use_llm
                    and self.settings.colab_gpu_url
                    and exact.mode == "evidence"
                    and "Nền âm" in exact.answer
                ):
                    if explicit_use_llm:
                        exact.warnings.append(
                            "Đã bỏ qua use_llm: câu hỏi số liệu được giải bằng quy tắc, phép tính và trích dẫn cục bộ."
                        )
                    if exact.mode in {"structured", "calculation"}:
                        exact.answer_status = "answered"
                        exact.reason_code = (
                            "supported_calculation" if exact.mode == "calculation" else "supported_fact"
                        )
                    elif exact.answer_status == "evidence_only" and not self._classify_missing_data_response(
                        exact, avail_summary
                    ):
                        exact.answer_status = "insufficient_evidence"
                        exact.reason_code = exact.reason_code or "fact_validation_failed"
                    if not exact.steps:
                        exact.steps = [
                            "Giới hạn dữ kiện trong báo cáo: " + str(document_id),
                            "Nhận diện chỉ tiêu và yêu cầu bằng bộ luật trong answers.py.",
                            "Kiểm tra kỳ, phạm vi, đơn vị, dữ kiện trùng và chất lượng trích xuất.",
                            "Tính bằng calculator.py và điền mẫu có nguồn."
                            if exact.mode == "calculation"
                            else "Điền mẫu từ dữ kiện có nguồn."
                            if exact.mode == "structured"
                            else "Dừng trả lời vì chưa vượt qua điều kiện kiểm tra.",
                        ]
                    return exact
                linked_structured = structured_metric_linking_answer(
                    self,
                    question,
                    document_id,
                    parsed_query=parsed_query,
                )
                if linked_structured is not None:
                    if explicit_use_llm and linked_structured.mode == "structured":
                        linked_structured.warnings.append(
                            "Đã bỏ qua use_llm: câu hỏi số liệu được giải trực tiếp từ bảng fact có cấu trúc (Metric Linking)."
                        )
                    if linked_structured.mode == "structured":
                        linked_structured.answer_status = "answered"
                        linked_structured.reason_code = (
                            linked_structured.reason_code or "structured_metric_linked"
                        )
                    elif (
                        linked_structured.answer_status == "evidence_only"
                        and not self._classify_missing_data_response(linked_structured, avail_summary)
                    ):
                        linked_structured.answer_status = "insufficient_evidence"
                        linked_structured.reason_code = (
                            linked_structured.reason_code or "fact_validation_failed"
                        )
                    return linked_structured
                table_or_chart = structured_table_or_chart_answer(self, question, document_id)
                if table_or_chart:
                    return table_or_chart
                has_vector_store = hasattr(self.store, "search_embeddings")
                needs_remote_dense = bool(
                    self.settings.colab_embeddings_enabled
                    and self.settings.colab_gpu_url
                    and (self.retriever.embeddings or has_vector_store)
                )
                active_rerank_backend = effective_rerank_backend(self.settings)
                needs_unlocked_rerank = active_rerank_backend != "none"
                if not needs_remote_dense and not needs_unlocked_rerank:
                    evidence = self.retriever.search(question, target_k, document_id)

        if all_qual_targets is not None:
            return self._ask_all_companies_qualitative(
                question,
                all_qual_targets,
                effective_use_llm=effective_use_llm,
                explicit_use_llm=explicit_use_llm,
                warnings=warnings,
                lexical_label=lexical_label,
                graph_label=graph_label,
            )

        if needs_remote_dense or active_rerank_backend != "none":
            precomputed_vec: list[float] | None = None
            if needs_remote_dense:
                try:
                    from .colab_client import ColabGPUError, embed_texts

                    q_vecs = embed_texts(self.settings, [question])
                    if q_vecs:
                        precomputed_vec = q_vecs[0]
                        dense_used = True
                except ColabGPUError:
                    precomputed_vec = None
            cand_k = (
                effective_rerank_candidates(self.settings, target_k)
                if active_rerank_backend != "none"
                else target_k
            )
            with self.lock:
                evidence = self.retriever.search(
                    question,
                    cand_k,
                    document_id,
                    enable_dense=precomputed_vec is not None,
                    dense_query_vector=precomputed_vec,
                    enable_rerank=False,
                    enable_graph_expand=None if active_rerank_backend == "none" else False,
                )
            if active_rerank_backend != "none" and evidence:
                try:
                    ranked = rerank_dispatch(
                        self.settings,
                        question,
                        [item.text for item in evidence],
                        top_n=target_k,
                    )
                except RerankError as exc:
                    logger.warning("Reranker (%s) failed; falling back to local hybrid ranking: %s", active_rerank_backend, exc)
                    if active_rerank_backend == "colab_gpu":
                        warnings.append(
                            f"Reranker trên Colab tạm lỗi hoặc bận ({str(exc)[:140]}); đã dùng xếp hạng hybrid cục bộ."
                        )
                    else:
                        warnings.append(
                            f"Reranker cục bộ ({active_rerank_backend}) gặp lỗi ({exc}); đã dùng xếp hạng hybrid cục bộ."
                        )
                    ranked = []
                if ranked:
                    rerank_used = True
                    evidence = [
                        evidence[pos].model_copy(update={"score": float(rscore)})
                        for pos, rscore in ranked[:target_k]
                    ]
                else:
                    evidence = evidence[:target_k]
                if self.settings.graph_expand_context and evidence:
                    with self.lock:
                        evidence = self.retriever.expand_with_graph_context(
                            evidence, document_id=document_id, max_extra=2
                        )

        precheck_resp = self._precheck_document_sufficiency(
            document_id=document_id,
            question=question,
            parsed_query=parsed_query,
            evidence=evidence,
            avail_summary=avail_summary,
            scopes=doc_scopes,
            years=doc_years,
            period_labels=doc_period_labels,
            warnings=warnings,
            rerank_used=rerank_used,
            dense_used=dense_used,
            effective_use_llm=effective_use_llm,
        )
        if precheck_resp is not None:
            return precheck_resp

        if not evidence:
            if explicit_use_llm and not self.settings.colab_gpu_url:
                warnings.append(
                    "Đã bỏ qua use_llm: chưa cấu hình COLAB_GPU_URL, chỉ trả kết quả cục bộ."
                )
            if reports:
                return AskResponse(
                    answer=(
                        f"Không đủ dữ liệu trong báo cáo: không tìm thấy đoạn trích phù hợp "
                        f"cho câu hỏi. {avail_summary}"
                    ),
                    evidence=[],
                    mode="evidence",
                    answer_status="insufficient_data",
                    reason_code="no_matching_evidence",
                    warnings=warnings,
                )
            return AskResponse(
                answer="Chưa tìm thấy bằng chứng phù hợp trong chỉ mục. Hãy nạp báo cáo trước.",
                evidence=[],
                mode="evidence",
                answer_status="insufficient_evidence",
                reason_code="no_matching_evidence",
                warnings=warnings,
            )

        if effective_use_llm and self.settings.colab_gpu_url:
            from . import colab_client

            folded_q = fold(question)
            qualitative = any(term in folded_q for term in _QUALITATIVE_REASONING_TERMS)
            extra_planned_lines: list[str] = []
            precomputed_numbers: set[str] = set()

            if document_id:
                with self.lock:
                    all_doc_facts = self.graph.get_facts(document_id)

                if not qualitative and all_doc_facts:
                    try:
                        catalog = [
                            {"phrase": p, "statement": s, "metric_code": c} for p, s, c in INTENTS
                        ]
                        parsed_intent = colab_client.parse_intent(self.settings, question, catalog)
                        with self.lock:
                            resolved = answer_from_intent_payload(self, document_id, parsed_intent)
                        if resolved and resolved.mode in {"structured", "calculation"}:
                            resolved.answer_status = "answered"
                            resolved.reason_code = "colab_intent_deterministic_calc"
                            resolved.steps = [
                                "Phân tích ý định câu hỏi qua Colab GPU API (JSON có cấu trúc).",
                                "Đối chiếu dữ kiện gốc và tính toán tất định bằng Decimal cục bộ.",
                            ]
                            return resolved
                    except colab_client.ColabGPUError as exc:
                        warnings.append(f"Colab intent parser không khả dụng: {exc}")

                if all_doc_facts and _looks_like_calculation_question(folded_q, question):
                    selected_facts = self._select_planner_candidate_facts(
                        all_doc_facts, folded_q, parsed_query
                    )
                    var_to_fact_id: dict[str, str] = {}
                    facts_by_id: dict[str, FinancialFact] = {}
                    candidate_payload: list[dict[str, Any]] = []
                    for var_idx, fact in enumerate(selected_facts):
                        var_name = f"f{var_idx}"
                        var_to_fact_id[var_name] = fact.id
                        facts_by_id[fact.id] = fact
                        candidate_payload.append(
                            {
                                "var": var_name,
                                "fact_id": fact.id,
                                "metric": fact.metric,
                                "metric_code": fact.metric_code,
                                "statement": fact.statement,
                                "period_label": fact.period_label,
                                "unit": fact.unit,
                                "scope": fact.scope,
                                "quality": fact.quality,
                            }
                        )
                    if candidate_payload:
                        try:
                            plan = colab_client.plan_formula(
                                self.settings, question, candidate_payload
                            )
                            formula_expr = plan.get("formula") or plan.get("expression")
                            if plan.get("sufficient") and formula_expr:
                                with self.lock:
                                    calc_res = evaluate_formula(
                                        formula_expr,
                                        facts_by_id,
                                        result_unit=plan.get("result_unit"),
                                        var_to_fact_id=var_to_fact_id,
                                    )
                                    used_facts = [
                                        FinancialFact.model_validate(fd)
                                        for fd in calc_res["facts"]
                                    ]
                                    chunk_map = {c.id: c for c in self.retriever.chunks}
                                    calc_evidence: list[Evidence] = []
                                    provenance_ok = True
                                    for fact in used_facts:
                                        ch = chunk_map.get(fact.chunk_id)
                                        if (
                                            ch is None
                                            or ch.document_id != document_id
                                            or ch.page != fact.page
                                            or ch.source != fact.source
                                            or not matches_numeric_source(fact, ch)
                                        ):
                                            provenance_ok = False
                                            break
                                        calc_evidence.append(
                                            Evidence(
                                                chunk_id=ch.id,
                                                source=ch.source,
                                                page=ch.page,
                                                text=ch.text,
                                                score=1.0,
                                                graph_facts=[fact],
                                                document_id=document_id,
                                                source_url=f"/documents/{document_id}/file#page={ch.page}",
                                                bbox=fact.bbox or ch.bbox,
                                                extraction_method=fact.extraction_method,
                                            )
                                        )
                                if not provenance_ok:
                                    warnings.append(
                                        "Công thức được lập kế hoạch có dữ kiện chưa khớp bằng chứng nguồn; chuyển sang đối chiếu bằng chứng."
                                    )
                                elif not qualitative:
                                    dec_val = Decimal(calc_res["value"])
                                    label = (plan.get("label") or "Kết quả tính toán").strip()
                                    refs = " ".join(f"[{i}]" for i in range(1, len(used_facts) + 1))
                                    ans_text = (
                                        f"{label}: {decimal_vi(dec_val)} {calc_res['unit']} {refs}.\n"
                                        + "\n".join(
                                            f"[{i}] {f.metric} — {f.period_label or '-'}: {number(f.value)} {f.unit or ''} (trang PDF {f.page})."
                                            for i, f in enumerate(used_facts, 1)
                                        )
                                        + f"\nCông thức: {calc_res['formula']} = {safe_quantize_str(dec_val)} {calc_res['unit']}"
                                    )
                                    if any(
                                        f.quality != "verified" for f in used_facts
                                    ):
                                        warnings.append(
                                            "Công thức có sử dụng dữ kiện chưa đối chiếu hết chuẩn kế toán (unverified/ocr_unverified); cần đối chiếu PDF gốc."
                                        )
                                    return AskResponse(
                                        answer=ans_text,
                                        evidence=calc_evidence,
                                        mode="calculation",
                                        warnings=warnings,
                                        answer_status="answered",
                                        reason_code="colab_planned_decimal_formula",
                                        steps=[
                                            f"Lập kế hoạch công thức bằng Colab QA LLM: {formula_expr}.",
                                            f"Xác thực AST & tính toán bằng Decimal cục bộ: {calc_res['formula']}.",
                                            "Gắn trích dẫn [1]..[n] trực tiếp tới từng dữ kiện nguồn đã kiểm tra.",
                                        ],
                                    )
                                else:
                                    # Qualitative + calculation: inject Decimal formula result into Compute-then-Synthesize
                                    dec_val = Decimal(calc_res["value"])
                                    precomputed_numbers.add(str(dec_val))
                                    precomputed_numbers.add(safe_quantize_str(dec_val))
                                    sc = _unit_scale(calc_res["unit"])
                                    if sc is not None:
                                        precomputed_numbers.add(str(dec_val * sc))
                                        precomputed_numbers.add(safe_quantize_str(dec_val * sc))
                                    existing_cids = {ev.chunk_id for ev in evidence}
                                    for cev in calc_evidence:
                                        if cev.chunk_id not in existing_cids:
                                            evidence = [*evidence, cev]
                                            existing_cids.add(cev.chunk_id)
                                    cid_map = {ev.chunk_id: i for i, ev in enumerate(evidence, 1)}
                                    cites = " ".join(
                                        f"[{cid_map[f.chunk_id]}]"
                                        for f in used_facts
                                        if f.chunk_id in cid_map
                                    )
                                    label = (
                                        plan.get("label") or plan.get("explanation") or "Phép tính theo công thức"
                                    ).strip()
                                    extra_planned_lines.append(
                                        f"- {label}: {decimal_vi(dec_val)} {calc_res['unit']} "
                                        f"(Công thức: {calc_res['formula']}) {cites}".rstrip()
                                    )
                            elif not plan.get("sufficient"):
                                missing_list = list(plan.get("missing_info") or [])
                                expl = str(plan.get("explanation") or "").strip()
                                folded_expl = fold(expl)
                                if missing_list or any(
                                    kw in folded_expl
                                    for kw in (
                                        "thieu",
                                        "khong co",
                                        "chua co",
                                        "khong tim thay",
                                        "missing",
                                        "insufficient",
                                    )
                                ):
                                    if not missing_list and expl:
                                        missing_list = [expl]
                                    return AskResponse(
                                        answer=colab_client.format_insufficient_data_message(
                                            missing_list, available_summary=avail_summary
                                        ),
                                        evidence=evidence,
                                        mode="evidence",
                                        warnings=warnings,
                                        answer_status="insufficient_data",
                                        reason_code="missing_formula_components",
                                        steps=[
                                            "Gửi toàn bộ danh mục chỉ tiêu chính của báo cáo tới Colab Formula Planner.",
                                            "Phát hiện thiếu chỉ tiêu thành phần bắt buộc; dừng tính toán để không bịa số.",
                                        ],
                                    )
                                if plan.get("reason"):
                                    warnings.append(f"Colab formula planner: {plan['reason']}")
                        except (colab_client.ColabGPUError, ValueError) as exc:
                            warnings.append(
                                f"Không thực thi được công thức từ Colab ({exc}); chuyển sang bằng chứng gốc."
                            )

                if qualitative:
                    evidence, comp_lines, comp_nums = self._prepare_compute_then_synthesize(
                        document_id, question, parsed_query, evidence
                    )
                    extra_planned_lines.extend(comp_lines)
                    precomputed_numbers.update(comp_nums)

            with self.lock:
                chunk_has_rows = {
                    c.id: bool(c.financial_rows) for c in self.retriever.chunks
                }
            formatted_blocks: list[str] = []
            if extra_planned_lines:
                dedup_lines = list(dict.fromkeys(extra_planned_lines))
                formatted_blocks.append(
                    "[DỮ LIỆU & KẾT QUẢ TÍNH TOÁN DECIMAL ĐÃ XÁC MINH CỤC BỘ]\n"
                    + "\n".join(dedup_lines)
                )
            max_total_chars = 12000
            per_chunk_budget = max(
                450,
                (max_total_chars - 64 * len(evidence)) // max(len(evidence), 1),
            )
            for i, item in enumerate(evidence, 1):
                is_prose = (
                    not chunk_has_rows.get(item.chunk_id, False)
                    and colab_client.is_explanatory_prose_evidence(item)
                )
                kind_tag = "[LOẠI: VĂN BẢN THUYẾT MINH]" if is_prose else "[LOẠI: BẢNG SỐ LIỆU]"
                cap = min(
                    1100 if is_prose else 700,
                    per_chunk_budget if len(evidence) > 10 else (1100 if is_prose else 700),
                )
                focused = _focus_evidence_text(question, item.text, max_chars=cap)
                formatted_blocks.append(f"[{i}] Trang {item.page}: {kind_tag}\n{focused}")
            evidence_text = "\n\n".join(formatted_blocks)
            if len(evidence_text) > max_total_chars:
                evidence_text = _truncate_clean_boundary(evidence_text, max_total_chars)
            try:
                from pydantic import ValidationError

                from .pot import (
                    PotError,
                    execute_pot_program,
                    try_parse_pot_json,
                    verify_pot_facts_against_evidence,
                )

                synth_answer, model_name, elapsed = colab_client.synthesize(
                    self.settings, question, evidence_text
                )
                synth_contract = colab_client.consume_last_synthesize_contract()
                if synth_contract is None:
                    inline_contract = colab_client._try_extract_json_contract(synth_answer)
                    if inline_contract is not None:
                        is_suff = bool(inline_contract.get("sufficient", True))
                        m_info = [
                            str(m).strip()
                            for m in (inline_contract.get("missing_info") or [])
                            if m is not None and str(m).strip()
                        ]
                        c_ans = str(inline_contract.get("answer") or "").strip()
                        synth_contract = colab_client.SynthesizeContractResult(
                            sufficient=is_suff,
                            answer=c_ans
                            or (
                                colab_client.format_insufficient_data_message(
                                    m_info, available_summary=avail_summary
                                )
                                if not is_suff
                                else ""
                            ),
                            missing_info=m_info,
                            citations=[],
                            model=model_name,
                            elapsed_seconds=elapsed,
                        )
                        if synth_contract.answer:
                            synth_answer = synth_contract.answer

                if synth_contract is not None and not synth_contract.sufficient:
                    insuff_msg = colab_client.format_insufficient_data_message(
                        synth_contract.missing_info,
                        available_summary=avail_summary,
                    )
                    if (
                        synth_contract.answer
                        and "Không đủ dữ liệu trong báo cáo" not in synth_contract.answer
                    ):
                        insuff_msg = f"{synth_contract.answer.rstrip()}\n{insuff_msg}"
                    return AskResponse(
                        answer=insuff_msg,
                        evidence=evidence,
                        mode="evidence",
                        warnings=warnings,
                        llm_model=model_name,
                        llm_elapsed_seconds=elapsed,
                        answer_status="insufficient_data",
                        reason_code="colab_insufficient_data",
                        steps=[
                            f"Truy xuất bằng chứng bằng TF-IDF + {lexical_label} + {graph_label}.",
                            "Đối chiếu đủ dữ kiện qua Colab QA LLM (JSON contract): thiếu dữ kiện then chốt để kết luận.",
                        ],
                    )

                pot_res = colab_client.consume_last_pot_result()
                if pot_res is None:
                    # Support direct PoT JSON strings if colab_client.synthesize was monkeypatched.
                    try:
                        inline_prog = try_parse_pot_json(synth_answer)
                    except ValidationError as exc:
                        raise colab_client.ColabGPUError(
                            f"Phản hồi JSON Program-of-Thought sai cấu trúc ({exc}); đang trả bằng chứng gốc."
                        ) from exc
                    if inline_prog is not None:
                        try:
                            pot_res = execute_pot_program(
                                inline_prog,
                                evidence=evidence,
                                question=question,
                            )
                            synth_answer = pot_res.answer
                        except PotError as exc:
                            raise colab_client.ColabGPUError(
                                f"Phản hồi Program-of-Thought không vượt qua kiểm chứng/tính toán ({exc}); "
                                "đang trả bằng chứng gốc."
                            ) from exc
                else:
                    try:
                        if pot_res.program.extracted_facts:
                            verify_pot_facts_against_evidence(
                                pot_res.program.extracted_facts,
                                evidence,
                                question=question,
                            )
                    except PotError as exc:
                        raise colab_client.ColabGPUError(
                            f"Phản hồi Program-of-Thought nêu biến không khớp bằng chứng ({exc}); "
                            "đang trả bằng chứng gốc."
                        ) from exc

                merged_computed: set[str] = set(precomputed_numbers)
                if pot_res is not None and pot_res.computed_numbers:
                    merged_computed.update(pot_res.computed_numbers)
                computed_nums = merged_computed or None
                validation_err = colab_client.validate_output(
                    synth_answer,
                    evidence,
                    question,
                    computed_numbers=computed_nums,
                )
                if (
                    pot_res is None
                    and validation_err
                    and synth_answer.strip()
                    and (
                        "thiếu trích dẫn hợp lệ" in validation_err
                        or "nêu số không đối chiếu được" in validation_err
                    )
                ):
                    if "nêu số không đối chiếu được" in validation_err:
                        repair_question = (
                            f"{question}\n"
                            "(Yêu cầu bắt buộc: sao chép NGUYÊN VĂN mọi con số, dấu chấm/phẩy và ngày "
                            "từ đoạn Bằng chứng; KHÔNG làm tròn, KHÔNG quy đổi đơn vị, KHÔNG thêm số mới "
                            "và gắn đúng mã [1], [2]... vào cuối mỗi dòng.)"
                        )
                    else:
                        repair_question = (
                            f"{question}\n"
                            "(Yêu cầu bắt buộc: chỉ giữ các ý khớp bằng chứng và gắn mã [1], [2]... "
                            "vào cuối mỗi dòng.)"
                        )
                    retry_answer, retry_model, retry_elapsed = colab_client.synthesize(
                        self.settings, repair_question, evidence_text
                    )
                    _ = colab_client.consume_last_synthesize_contract()
                    retry_pot = colab_client.consume_last_pot_result()
                    retry_merged = set(precomputed_numbers)
                    if retry_pot is not None and retry_pot.computed_numbers:
                        retry_merged.update(retry_pot.computed_numbers)
                    retry_comp = retry_merged or None
                    retry_err = colab_client.validate_output(
                        retry_answer, evidence, question, computed_numbers=retry_comp
                    )
                    if retry_err is None:
                        synth_answer = retry_answer
                        model_name = retry_model or model_name
                        elapsed = (elapsed or 0.0) + (retry_elapsed or 0.0)
                        pot_res = retry_pot
                        validation_err = None
                    else:
                        validation_err = retry_err
                if validation_err is None:
                    if pot_res is not None and (
                        pot_res.program.intent == "calculation"
                        or pot_res.calculated_value is not None
                    ):
                        return AskResponse(
                            answer=synth_answer,
                            evidence=evidence,
                            mode="calculation",
                            warnings=warnings,
                            llm_model=model_name,
                            llm_elapsed_seconds=elapsed,
                            answer_status="answered",
                            reason_code="colab_pot_calculation",
                            steps=[
                                f"Truy xuất bằng chứng bằng TF-IDF + {lexical_label} + {graph_label}.",
                                "Trích xuất biến & biểu thức JSON Program-of-Thought từ LLM (không tự tính nhẩm).",
                                f"Xác thực AST & tính toán bằng Python Decimal: {pot_res.program.formula}.",
                                "Tổng hợp kết quả kèm mã trích dẫn nguồn [1]..[n] và hậu kiểm validate_output.",
                            ],
                        )
                    reason = (
                        f"colab_pot_{pot_res.program.intent}"
                        if pot_res is not None
                        else (
                            "colab_compute_then_synthesize"
                            if extra_planned_lines
                            else "colab_grounded_synthesis"
                        )
                    )
                    synth_steps = [
                        f"Truy xuất bằng chứng bằng TF-IDF + {lexical_label} + {graph_label}."
                    ]
                    if extra_planned_lines:
                        synth_steps.append(
                            "Tính trước các chỉ số tài chính bằng Decimal cục bộ và mở rộng 1-hop Thuyết minh (EXPLAINED_BY)."
                        )
                    synth_steps.extend(
                        [
                            "Tổng hợp trọng tâm qua Colab GPU API kèm trích dẫn [1]..[n].",
                            "Kiểm tra hậu kiểm số liệu và trích dẫn cục bộ (validate_output).",
                        ]
                    )
                    return AskResponse(
                        answer=synth_answer,
                        evidence=evidence,
                        mode="llm",
                        warnings=warnings,
                        llm_model=model_name,
                        llm_elapsed_seconds=elapsed,
                        answer_status="answered",
                        reason_code=reason,
                        steps=synth_steps,
                    )
                warnings.append(validation_err)
            except colab_client.ColabGPUError as exc:
                msg = str(exc)
                if "bằng chứng gốc" in msg.lower():
                    warnings.append(msg)
                else:
                    warnings.append(f"Colab GPU không khả dụng ({msg}); trả về bằng chứng gốc.")
        elif explicit_use_llm:
            warnings.append(
                "Đã bỏ qua use_llm: chưa cấu hình COLAB_GPU_URL, hệ thống chỉ dùng quy tắc và bằng chứng cục bộ."
            )

        answer = (
            "Chưa có quy tắc và dữ kiện đủ để trả lời chính xác toàn bộ câu hỏi này. "
            "Các đoạn trích dưới đây chỉ là kết quả tìm kiếm liên quan, "
            "không phải kết luận đã được xác minh:\n\n"
        ) + "\n\n".join(
            f"[{i}] Trang {item.page}: {item.text}" for i, item in enumerate(evidence, 1)
        )
        if any(item.extraction_method == "ocr" for item in evidence):
            warnings.append("Đoạn trích lấy từ OCR; hãy đối chiếu chữ và số với trang PDF gốc.")
        return AskResponse(
            answer=answer,
            evidence=evidence,
            mode="evidence",
            warnings=warnings,
            answer_status="evidence_only",
            reason_code="unsupported_question",
            steps=[
                "Chỉ tìm trong báo cáo: " + str(document_id),
                f"Xếp hạng bằng TF-IDF, {lexical_label} và quy tắc cộng điểm từ {graph_label}.",
                "Trích lại nội dung chunk; không tự suy luận hoặc sinh thêm câu trả lời.",
                "Điểm tìm kiếm không phải xác suất câu trả lời đúng.",
            ],
        )
