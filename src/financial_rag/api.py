import hmac
import json
import logging
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Annotated, Literal

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from .analytics import summarize
from .calculator import CalculationRequest, calculate
from .config import settings
from .ingestion import _sha256_file
from .jobs import JobStore
from .models import AskRequest, AskResponse, GraphExport
from .service import FinancialRAGService

app = FastAPI(title="Multimodal RAG Financial", version="0.1.0")
service = FinancialRAGService(settings)
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-ingest")
jobs = JobStore(settings.data_dir / "processed" / "jobs.json", store=service.store)

_AUTH_PUBLIC_PATHS = frozenset({"/", "/health", "/docs", "/openapi.json", "/redoc"})
_API_LOGGER = logging.getLogger("financial_rag.api")
_METRICS_LOCK = Lock()
_APP_STARTED_AT = time.monotonic()
_METRICS_ROUTES: dict[str, dict[str, object]] = {}


def _record_route_metric(route_key: str, elapsed_ms: float, status_code: int) -> None:
    with _METRICS_LOCK:
        entry = _METRICS_ROUTES.get(route_key)
        if entry is None:
            entry = {
                "count": 0,
                "errors": 0,
                "total_ms": 0.0,
                "max_ms": 0.0,
                "recent_ms": deque(maxlen=200),
            }
            _METRICS_ROUTES[route_key] = entry
        entry["count"] = int(entry["count"]) + 1
        if status_code >= 400:
            entry["errors"] = int(entry["errors"]) + 1
        entry["total_ms"] = float(entry["total_ms"]) + elapsed_ms
        entry["max_ms"] = max(float(entry["max_ms"]), elapsed_ms)
        entry["recent_ms"].append(elapsed_ms)


@app.middleware("http")
async def optional_bearer_auth_middleware(request: Request, call_next):
    token = (service.settings.api_auth_token or "").strip()
    path = request.url.path
    if token and path not in _AUTH_PUBLIC_PATHS and not path.startswith("/assets/"):
        auth_header = request.headers.get("authorization") or ""
        provided = auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""
        if not provided or not hmac.compare_digest(provided, token):
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing or invalid API_AUTH_TOKEN"},
            )
    return await call_next(request)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    route_obj = request.scope.get("route")
    route_path = getattr(route_obj, "path", request.url.path)
    route_key = f"{request.method} {route_path}"
    _record_route_metric(route_key, elapsed_ms, response.status_code)
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    _API_LOGGER.info("%s -> %s (%.2f ms)", route_key, response.status_code, elapsed_ms)
    return response


class FactUpdateRequest(BaseModel):
    value: float | None = None
    raw_value: str | None = None
    quality: Literal["consistent", "needs_review", "ocr_unverified", "unverified", "verified"] | None = None
    recognition_note: str | None = None
    clear_suggestion: bool = False


class CompareRequest(BaseModel):
    left_document_id: str
    right_document_id: str
    statement: str
    metric_code: str
    operation: Literal["growth", "difference", "ratio"] = "difference"
    period_label: str | None = None
    canonical_metric: str | None = None


def locked(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with service.lock:
            return function(*args, **kwargs)

    return wrapped


def run_ingestion(job_id, path, ticker, year, name, cleanup_source: bool = False):
    jobs.update(job_id, status="running", completed_pages=0, total_pages=None)

    def progress(done, total):
        jobs.update(job_id, status="running", completed_pages=done, total_pages=total)

    try:
        result = service.ingest(path, ticker=ticker, year=year, name=name, progress=progress)
        jobs.update(job_id, status="complete", result=result)
    except Exception as exc:
        logging.getLogger(__name__).exception("Document ingestion failed")
        jobs.update(job_id, status="failed", error=str(exc))
    finally:
        if cleanup_source:
            path.unlink(missing_ok=True)


@app.get("/health")
@locked
def health() -> dict:
    nodes, edges = service.graph.stats()
    return {
        "status": "ok",
        "answer_policy": "hybrid_colab_deterministic"
        if service.settings.colab_gpu_url
        else "deterministic",
        "llm_enabled": bool(service.settings.colab_gpu_url),
        "llm_default_enabled": bool(
            service.settings.colab_gpu_url and service.settings.colab_qa_llm_enabled
        ),
        "llm_provider": "colab_gpu" if service.settings.colab_gpu_url else None,
        "colab_configured": bool(service.settings.colab_gpu_url),
        "storage_backend": getattr(service.store, "backend_name", "sqlite_fts5"),
        "graph_backend": getattr(service.graph, "backend_name", "networkx"),
        "layout_backend": service.settings.layout_backend,
        "chunks": len(service.retriever.chunks),
        "nodes": nodes,
        "edges": edges,
    }


@app.get("/health/colab")
def colab_health():
    from .colab_client import probe

    return probe(service.settings)


@app.get("/metrics")
def metrics() -> dict:
    with _METRICS_LOCK:
        total_requests = sum(int(item["count"]) for item in _METRICS_ROUTES.values())
        total_errors = sum(int(item["errors"]) for item in _METRICS_ROUTES.values())
        routes_out: dict[str, dict[str, object]] = {}
        for key, item in sorted(_METRICS_ROUTES.items()):
            cnt = int(item["count"])
            samples = sorted(item["recent_ms"])
            p95_idx = min(len(samples) - 1, max(0, int(len(samples) * 0.95) - 1))
            routes_out[key] = {
                "count": cnt,
                "errors": int(item["errors"]),
                "avg_ms": round(float(item["total_ms"]) / cnt, 2) if cnt else 0.0,
                "p95_ms": round(float(samples[p95_idx]), 2) if samples else 0.0,
                "max_ms": round(float(item["max_ms"]), 2),
            }
    return {
        "uptime_seconds": round(time.monotonic() - _APP_STARTED_AT, 2),
        "total_requests": total_requests,
        "total_errors": total_errors,
        "routes": routes_out,
    }


@app.post("/ingest")
def ingest(
    file: Annotated[UploadFile, File()],
    ticker: Annotated[str | None, Form()] = None,
    year: Annotated[int | None, Form()] = None,
    background: Annotated[bool, Form()] = False,
) -> dict:
    suffix = Path(file.filename or "upload.txt").suffix
    if suffix.lower() not in {".pdf", ".txt", ".html", ".htm", ".md"}:
        raise HTTPException(400, "Chỉ hỗ trợ PDF, TXT, HTML, MD")
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as target:
            temp_path = Path(target.name)
            size = 0
            while block := file.file.read(1024 * 1024):
                size += len(block)
                if size > 50 * 1024 * 1024:
                    raise HTTPException(413, "Giới hạn tài liệu là 50 MB")
                target.write(block)
        if not size:
            raise HTTPException(400, "Tài liệu rỗng.")
        if background:
            digest = _sha256_file(temp_path)
            dest = service.settings.data_dir / "uploads" / f"{digest}{suffix.lower()}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(temp_path, dest)
            metadata = {
                "source_path": str(dest),
                "ticker": ticker,
                "year": year,
                "name": file.filename,
            }
            job_id = jobs.create(Path(file.filename or "upload").name, metadata=metadata)
            try:
                executor.submit(
                    run_ingestion, job_id, dest, ticker, year, file.filename, False
                )
            except RuntimeError:
                jobs.update(job_id, status="failed", error="Không khởi tạo được tác vụ.")
                raise
            return {"job_id": job_id}
        return service.ingest(temp_path, ticker=ticker, year=year, name=file.filename)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@app.get("/jobs/{job_id}")
def ingestion_job(job_id: str):
    result = jobs.get(job_id)
    if result is None:
        raise HTTPException(
            404, "Không tìm thấy tác vụ; nếu server vừa khởi động lại hãy nạp lại tài liệu."
        )
    return result


@app.get("/jobs")
def recent_jobs():
    return jobs.recent()


@app.post("/jobs/{job_id}/retry")
def retry_ingestion_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Không tìm thấy tác vụ.")
    if job.get("status") not in {"interrupted", "failed"}:
        raise HTTPException(400, "Chỉ hỗ trợ thử lại các tác vụ đang ở trạng thái interrupted hoặc failed.")
    meta = job.get("metadata") or {}
    raw_source = meta.get("source_path")
    source_path = Path(raw_source) if raw_source else None
    if source_path is None or not source_path.is_file():
        raise HTTPException(400, "Không tìm thấy file upload gốc để thử lại tác vụ.")
    new_job_id = jobs.create(job.get("name") or source_path.name, metadata=meta)
    try:
        executor.submit(
            run_ingestion,
            new_job_id,
            source_path,
            meta.get("ticker"),
            meta.get("year"),
            meta.get("name") or job.get("name"),
            False,
        )
    except RuntimeError:
        jobs.update(new_job_id, status="failed", error="Không khởi tạo được tác vụ.")
        raise
    return {"job_id": new_job_id, "retried_from": job_id}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if request.document_id and service.graph.get_report(request.document_id) is None:
        raise HTTPException(404, "Không tìm thấy báo cáo")
    if request.document_ids:
        for doc_id in request.document_ids:
            if service.graph.get_report(doc_id) is None:
                raise HTTPException(404, f"Không tìm thấy báo cáo {doc_id}")
    return service.ask(
        request.question,
        request.top_k,
        request.document_id,
        request.use_llm,
        document_ids=request.document_ids,
    )


@app.get("/timeseries")
def timeseries(
    ticker: str,
    statement: str,
    metric_code: str,
    canonical_metric: str | None = None,
    scope: str | None = None,
):
    try:
        return service.get_metric_timeseries(
            ticker,
            statement,
            metric_code,
            canonical_metric=canonical_metric,
            scope=scope,
        )
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
def home():
    base_dir = Path(__file__).parent
    html = (base_dir / "app.html").read_text(encoding="utf-8")
    js_ver = (base_dir / "dashboard.js").stat().st_mtime_ns
    css_ver = (base_dir / "styles.css").stat().st_mtime_ns
    html = html.replace("/assets/dashboard.js", f"/assets/dashboard.js?v={js_ver}")
    html = html.replace("/assets/styles.css", f"/assets/styles.css?v={css_ver}")
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/assets/dashboard.js")
def dashboard_asset():
    return FileResponse(
        Path(__file__).parent / "dashboard.js",
        media_type="text/javascript",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/assets/styles.css")
def styles_asset():
    return FileResponse(
        Path(__file__).parent / "styles.css",
        media_type="text/css",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/documents")
@locked
def documents():
    return service.graph.list_reports()


@app.delete("/documents/{document_id}")
def delete_document(document_id: str):
    if not service.delete_document(document_id):
        raise HTTPException(404, "Không tìm thấy báo cáo")
    return {"deleted": True, "document_id": document_id}


@app.get("/documents/{document_id}/analysis")
@locked
def report_analysis(document_id: str):
    if service.graph.get_report(document_id) is None:
        raise HTTPException(404, "Không tìm thấy báo cáo")
    path = service.settings.data_dir / "processed" / "reports" / f"{document_id}.json"
    metadata = json.loads(path.read_text(encoding="utf-8")) if path.exists() else (
        service.store.get_document_metadata(document_id) or {}
    )
    facts = service.graph.get_fact_dicts(document_id)
    return {
        "metadata": metadata,
        "facts": facts,
        "summary": summarize(
            facts,
            metadata.get("checks", []),
            accounting_standard=metadata.get("accounting_standard"),
        ),
    }


@app.get("/documents/{document_id}/tables")
@locked
def report_tables(document_id: str):
    if service.graph.get_report(document_id) is None and not service.store.get_document_metadata(
        document_id
    ):
        raise HTTPException(404, "Không tìm thấy báo cáo")
    tables_path = service.settings.data_dir / "processed" / "tables" / f"{document_id}.json"
    if not tables_path.exists():
        return {"document_id": document_id, "tables": []}
    return json.loads(tables_path.read_text(encoding="utf-8"))


@app.patch("/facts/{fact_id}")
def update_fact(fact_id: str, request: FactUpdateRequest):
    updated = service.verify_fact(
        fact_id,
        value=request.value,
        raw_value=request.raw_value,
        quality=request.quality,
        recognition_note=request.recognition_note,
        clear_suggestion=request.clear_suggestion,
    )
    if updated is None:
        raise HTTPException(404, "Không tìm thấy fact")
    return updated


@app.post("/documents/{document_id}/recover-vlm")
def recover_vlm(document_id: str):
    try:
        result = service.recover_failed_facts_with_vlm(document_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if result is None:
        raise HTTPException(404, "Không tìm thấy báo cáo")
    return result


@app.post("/compare")
def compare_documents(request: CompareRequest):
    try:
        return service.compare_documents(
            request.left_document_id,
            request.right_document_id,
            request.statement,
            request.metric_code,
            request.operation,
            request.period_label,
            canonical_metric=request.canonical_metric,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/documents/{document_id}/export")
def export_report(document_id: str):
    with service.lock:
        result = report_analysis(document_id)

    # Downloads contain provenance, not machine-specific absolute filesystem paths.
    def clean(value):
        if isinstance(value, dict):
            return {
                key: (Path(item).name if key == "source" and isinstance(item, str) else clean(item))
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    return Response(
        json.dumps(clean(result), ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="analysis-{document_id}.json"'},
    )


@app.get("/documents/{document_id}/graph")
def report_graph(document_id: str, limit: int = 250):
    with service.lock:
        result = service.graph.export_document(document_id, limit=limit)
        if result is None:
            raise HTTPException(404, "Không tìm thấy báo cáo")
        return result


@app.get("/documents/{document_id}/pages/{page_number}")
@locked
def source_page(
    document_id: str,
    page_number: int,
    chunk_id: str | None = None,
    fact_id: str | None = None,
):
    attrs = service.graph.get_report(document_id)
    if not attrs or Path(attrs["source"]).suffix.lower() != ".pdf":
        raise HTTPException(404, "Không có trang PDF")
    with pymupdf.open(attrs["source"]) as pdf:
        if not 1 <= page_number <= len(pdf):
            raise HTTPException(404, "Số trang không hợp lệ")
        page = pdf[page_number - 1]
        highlight_box: list[float] | None = None
        if fact_id:
            fact = service.graph.get_fact(fact_id)
            if fact is not None:
                if fact.document_id != document_id or fact.page != page_number:
                    raise HTTPException(400, "Bằng chứng không thuộc trang này")
                if fact.bbox and len(fact.bbox) == 4:
                    highlight_box = fact.bbox
        if highlight_box is None and chunk_id:
            chunk = service.graph.get_chunk(chunk_id) or {}
            if chunk.get("document_id") != document_id or chunk.get("page") != page_number:
                raise HTTPException(400, "Bằng chứng không thuộc trang này")
            if chunk.get("bbox") and len(chunk["bbox"]) == 4:
                highlight_box = chunk["bbox"]
        if highlight_box:
            page.draw_rect(pymupdf.Rect(highlight_box), color=(1, 0.45, 0), width=1.8)
        return Response(
            page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).tobytes("png"), media_type="image/png"
        )


@app.get("/documents/{document_id}/file")
@locked
def document_file(document_id: str):
    attrs = service.graph.get_report(document_id)
    if not attrs or not Path(attrs["source"]).is_file():
        raise HTTPException(404, "Không tìm thấy tài liệu")
    return FileResponse(
        attrs["source"],
        media_type="application/pdf" if Path(attrs["source"]).suffix.lower() == ".pdf" else "text/plain",
    )


@app.post("/calculate")
@locked
def calculation(request: CalculationRequest):
    try:
        facts = []
        for key in (request.left_fact_id, request.right_fact_id):
            fact = service.graph.get_fact(key)
            if fact is None:
                raise ValueError("Fact không tồn tại")
            facts.append(fact)
        return calculate(request.operation, *facts)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/graph", response_model=GraphExport)
@locked
def graph(limit: int = 500) -> GraphExport:
    return service.graph.export(min(max(limit, 1), 5000))
