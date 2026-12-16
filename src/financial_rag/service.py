import json
import re
import shutil
from pathlib import Path
from threading import RLock

from .calculator import calculate
from .config import Settings
from .extraction import FinancialFactExtractor
from .graph import KnowledgeGraph
from .ingestion import Chunker, DocumentLoader, _sha256_file
from .models import AskResponse, FinancialFact
from .retrieval import HybridRetriever
from .sqlite_store import FinancialSQLiteStore
from .storage import atomic_json


def _focus_evidence_text(question: str, text: str, max_chars: int = 650) -> str:
    """Keep the most relevant lines of a long evidence chunk to sharpen LLM synthesis."""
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
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return cleaned[:max_chars]

    scored: list[tuple[int, int, str]] = []
    for idx, line in enumerate(lines):
        if is_noise_metric(line):
            continue
        folded_line = fold(line)
        line_tokens = set(re.findall(r"\w+", folded_line))
        overlap = len(query_tokens & line_tokens)
        has_num = 1 if re.search(r"\d", line) else 0
        is_header = 1 if idx == 0 or line.startswith("|") else 0
        scored.append((overlap * 4 + has_num + is_header, idx, line))

    if not scored:
        return cleaned[:max_chars]

    top = sorted(scored, key=lambda item: (-item[0], item[1]))
    chosen_indices: set[int] = set()
    budget = 0
    for _, idx, line in top:
        if budget + len(line) + 1 > max_chars and chosen_indices:
            continue
        chosen_indices.add(idx)
        budget += len(line) + 1
        if (
            idx > 0
            and idx - 1 not in chosen_indices
            and not is_noise_metric(lines[idx - 1])
            and budget + len(lines[idx - 1]) + 1 <= max_chars
        ):
            chosen_indices.add(idx - 1)
            budget += len(lines[idx - 1]) + 1
    return "\n".join(lines[i] for i in sorted(chosen_indices)) or cleaned[:max_chars]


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
            updated = self.store.update_fact(
                fact_id,
                value=value,
                raw_value=effective_raw,
                quality=quality,
                recognition_note=recognition_note,
                clear_suggestion=clear_suggestion,
            )
            graph_updated = self.graph.update_fact(
                fact_id,
                value=value,
                raw_value=effective_raw,
                quality=quality,
                recognition_note=recognition_note,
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
                checks = check_facts(
                    doc_facts, accounting_standard=doc_meta.get("accounting_standard")
                )
                quality_updates: dict[str, str] = {}
                for item in doc_facts:
                    if item.id in prior_verified and item.quality != "needs_review":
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
                # Cross-report comparison at the same period computes difference safely via ratio/diff.
                from decimal import Decimal

                a, b = Decimal(str(left.value)), Decimal(str(right.value))
                if not left.unit or left.unit != right.unit:
                    raise ValueError("Hai báo cáo khác đơn vị; cần đối chiếu đơn vị trước.")
                if "needs_review" in {left.quality, right.quality}:
                    raise ValueError("Có số liệu chưa khớp kiểm tra kế toán.")
                if operation == "difference":
                    return {
                        "operation": "difference",
                        "value": str(a - b),
                        "formula": f"{a} - {b}",
                        "unit": left.unit,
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

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        document_id: str | None = None,
        use_llm: bool = False,
    ) -> AskResponse:
        warnings: list[str] = []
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
        evidence = []
        needs_remote_dense = False
        with self.lock:
            from .answers import INTENTS, answer_from_intent_payload, factual_answer
            from .financial_tables import fold

            reports = {chunk.document_id for chunk in self.retriever.chunks}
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
            exact = factual_answer(self, question, document_id)
            if exact:
                if use_llm:
                    exact.warnings.append(
                        "Đã bỏ qua use_llm: câu hỏi số liệu được giải bằng quy tắc, phép tính và trích dẫn cục bộ."
                    )
                if exact.mode in {"structured", "calculation"}:
                    exact.answer_status = "answered"
                    exact.reason_code = (
                        "supported_calculation" if exact.mode == "calculation" else "supported_fact"
                    )
                elif exact.answer_status == "evidence_only":
                    exact.answer_status = "insufficient_evidence"
                    exact.reason_code = exact.reason_code or "fact_validation_failed"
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
            has_vector_store = hasattr(self.store, "search_embeddings")
            needs_remote_dense = bool(
                self.settings.colab_embeddings_enabled
                and self.settings.colab_gpu_url
                and (self.retriever.embeddings or has_vector_store)
            )
            if not needs_remote_dense:
                evidence = self.retriever.search(question, target_k, document_id)

        if needs_remote_dense:
            precomputed_vec: list[float] | None = None
            try:
                from .colab_client import ColabGPUError, embed_texts

                q_vecs = embed_texts(self.settings, [question])
                if q_vecs:
                    precomputed_vec = q_vecs[0]
            except ColabGPUError:
                precomputed_vec = None
            with self.lock:
                evidence = self.retriever.search(
                    question,
                    target_k,
                    document_id,
                    enable_dense=precomputed_vec is not None,
                    dense_query_vector=precomputed_vec,
                )

        if not evidence:
            if use_llm and not self.settings.colab_gpu_url:
                warnings.append(
                    "Đã bỏ qua use_llm: chưa cấu hình COLAB_GPU_URL, chỉ trả kết quả cục bộ."
                )
            return AskResponse(
                answer="Chưa tìm thấy bằng chứng phù hợp trong chỉ mục. Hãy nạp báo cáo trước.",
                evidence=[],
                mode="evidence",
                answer_status="insufficient_evidence",
                reason_code="no_matching_evidence",
                warnings=warnings,
            )

        if use_llm and self.settings.colab_gpu_url:
            from . import colab_client

            qualitative = any(
                term in fold(question)
                for term in [
                    "tai sao",
                    "vi sao",
                    "nguyen nhan",
                    "rui ro",
                    "trien vong",
                    "phan tich",
                    "chinh sach",
                    "ghi nhan",
                    "khi nao",
                    "dieu kien",
                    "tom tat",
                    "quy dinh",
                ]
            )
            if not qualitative and document_id:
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

            evidence_text = "\n\n".join(
                f"[{i}] Trang {item.page}: {_focus_evidence_text(question, item.text)}"
                for i, item in enumerate(evidence, 1)
            )
            try:
                synth_answer, model_name, elapsed = colab_client.synthesize(
                    self.settings, question, evidence_text
                )
                validation_err = colab_client.validate_output(synth_answer, evidence, question)
                if (
                    validation_err
                    and "thiếu trích dẫn hợp lệ" in validation_err
                    and synth_answer.strip()
                ):
                    repair_question = (
                        f"{question}\n"
                        "(Yêu cầu bắt buộc: chỉ giữ các ý khớp bằng chứng và gắn mã [1], [2]... "
                        "vào cuối mỗi dòng.)"
                    )
                    retry_answer, retry_model, retry_elapsed = colab_client.synthesize(
                        self.settings, repair_question, evidence_text
                    )
                    if colab_client.validate_output(retry_answer, evidence, question) is None:
                        synth_answer = retry_answer
                        model_name = retry_model or model_name
                        elapsed = (elapsed or 0.0) + (retry_elapsed or 0.0)
                        validation_err = None
                if validation_err is None:
                    return AskResponse(
                        answer=synth_answer,
                        evidence=evidence,
                        mode="llm",
                        warnings=warnings,
                        llm_model=model_name,
                        llm_elapsed_seconds=elapsed,
                        answer_status="answered",
                        reason_code="colab_grounded_synthesis",
                        steps=[
                            f"Truy xuất bằng chứng bằng TF-IDF + {lexical_label} + {graph_label}.",
                            "Tổng hợp giải thích qua Colab GPU API kèm trích dẫn [1]..[n].",
                            "Kiểm tra hậu kiểm số liệu và trích dẫn cục bộ (validate_output).",
                        ],
                    )
                warnings.append(validation_err)
            except colab_client.ColabGPUError as exc:
                msg = str(exc)
                if "bằng chứng gốc" in msg.lower():
                    warnings.append(msg)
                else:
                    warnings.append(f"Colab GPU không khả dụng ({msg}); trả về bằng chứng gốc.")
        elif use_llm:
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
