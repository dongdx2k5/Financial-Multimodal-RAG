"""Remote Google Colab GPU inference client.

Local host keeps Web UI, uploads, SQLite/FTS5 store, Knowledge Graph, and Decimal
arithmetic. Only heavy GPU tasks (VLM chart parsing, dense embeddings, remote OCR,
intent parsing, and grounded qualitative synthesis) are dispatched to Colab T4+.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from threading import Lock
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


class ColabGPUError(RuntimeError):
    """Raised when the remote Colab GPU worker is unconfigured, unreachable, or unsafe."""


_generation_lock = Lock()


def remote_base(settings) -> str:
    raw = (getattr(settings, "colab_gpu_url", None) or "").strip().rstrip("/")
    if not raw:
        raise ColabGPUError("Chưa cấu hình COLAB_GPU_URL để gọi GPU API trên Google Colab.")
    parsed = urlparse(raw)
    is_local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    allowed_schemes = {"https"} | (
        {"http"} if (is_local and getattr(settings, "colab_allow_http_local", True)) else set()
    )
    if (
        parsed.scheme not in allowed_schemes
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ColabGPUError(
            "COLAB_GPU_URL phải dùng HTTPS hợp lệ (hoặc http://127.0.0.1 khi test cục bộ)."
        )
    return raw


def _headers(settings) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    token = (getattr(settings, "colab_api_token", None) or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _post_json(settings, path: str, payload: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
    base = remote_base(settings)
    req = Request(
        base + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers(settings),
        method="POST",
    )
    try:
        with urlopen(req, timeout=timeout or getattr(settings, "colab_timeout", 120.0)) as resp:
            data = json.load(resp)
        if not isinstance(data, dict):
            raise ColabGPUError("Phản hồi Colab GPU API không phải JSON object hợp lệ.")
        return data
    except HTTPError as exc:
        if exc.code in {401, 403}:
            raise ColabGPUError("Colab GPU API từ chối xác thực; kiểm tra COLAB_API_TOKEN.") from exc
        if exc.code == 404:
            raise ColabGPUError(f"Endpoint Colab không tồn tại ({path}).") from exc
        detail = ""
        try:
            raw_body = exc.read(512).decode("utf-8", errors="replace").strip()
            if raw_body:
                try:
                    parsed_body = json.loads(raw_body)
                    if isinstance(parsed_body, dict) and parsed_body.get("detail"):
                        detail = str(parsed_body["detail"]).strip()[:240]
                    else:
                        detail = raw_body[:240]
                except ValueError:
                    detail = raw_body[:240]
        except (OSError, ValueError, UnicodeDecodeError):
            detail = ""
        suffix = f": {detail}" if detail else "."
        raise ColabGPUError(f"Colab GPU API trả lỗi HTTP {exc.code}{suffix}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ColabGPUError(
            "Không kết nối được Google Colab GPU API hoặc đã hết thời gian chờ."
        ) from exc
    except (ValueError, TypeError) as exc:
        raise ColabGPUError("Phản hồi JSON từ Colab GPU API không hợp lệ.") from exc


def probe(settings) -> dict[str, Any]:
    raw_url = (getattr(settings, "colab_gpu_url", None) or "").strip()
    result: dict[str, Any] = {
        "provider": "colab_gpu",
        "configured": bool(raw_url),
        "url": raw_url or None,
        "ready": False,
        "busy": _generation_lock.locked(),
        "gpu": None,
        "models": {},
    }
    if not raw_url:
        return {
            **result,
            "message": "Chưa cấu hình COLAB_GPU_URL; hệ thống đang chạy chế độ tất định cục bộ.",
        }
    try:
        base = remote_base(settings)
        req = Request(base + "/health", headers=_headers(settings), method="GET")
        with urlopen(req, timeout=5) as response:
            payload = json.load(response)
        if not isinstance(payload, dict):
            raise TypeError("Invalid health payload")
        return {
            **result,
            "ready": payload.get("status") == "ok",
            "gpu": payload.get("gpu"),
            "models": payload.get("models", {}),
            "message": payload.get("message") or "Colab GPU API sẵn sàng.",
        }
    except (ColabGPUError, URLError, OSError, ValueError, TypeError) as exc:
        return {**result, "message": f"Không kết nối được Colab GPU API: {exc}"}


def _extract_citations(text: str) -> list[int]:
    citations: list[int] = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        citations.extend(int(part.strip()) for part in group.split(","))
    return citations


_TRAILING_MULTI_NUM_RE = re.compile(
    r"\s+(?:\(?-?\d[\d.,]*\)?|[-–—])\s+(?:\(?-?\d[\d.,]*\)?|[-–—])\s*$"
)
_TRAILING_STMT_VALUE_RE = re.compile(
    r"[:\s]\(?-?\d{1,3}(?:[.,]\d{3})+\)?(?:\s*(?:VND|đồng|USD))?\s*$",
    re.IGNORECASE,
)


def is_explanatory_prose_evidence(ev) -> bool:
    """Return True when Evidence looks like explanatory narrative text rather than numeric tables."""
    if getattr(ev, "extraction_method", "text") != "text":
        return False
    if getattr(ev, "financial_rows", None):
        return False
    text = (getattr(ev, "text", "") or "").strip()
    if not text:
        return False
    has_stmt_fact = any(
        getattr(fact, "statement", None) in {"balance", "income", "cashflow"}
        for fact in (getattr(ev, "graph_facts", None) or [])
    )
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("|", "=====")):
            continue
        if _TRAILING_MULTI_NUM_RE.search(line):
            continue
        if not line.endswith(".") and _TRAILING_STMT_VALUE_RE.search(line):
            continue
        cleaned = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", line)
        cleaned = re.sub(r"(?<!\w)\(?-?\d+(?:[.,]\d+)*%?\)?(?!\w)", " ", cleaned)
        alpha_words = re.findall(r"[A-Za-zÀ-ỹĐđ]{2,}", cleaned)
        prose_text = " ".join(alpha_words)
        if line.isupper() and len(alpha_words) < 12:
            continue
        if has_stmt_fact and len(alpha_words) < 10:
            continue
        if len(alpha_words) >= 7 and len(prose_text) >= 35:
            return True
    return False


def _expand_computed_number_variants(computed_numbers: set[str] | None) -> set[str]:
    allowed: set[str] = set()
    if not computed_numbers:
        return allowed
    for raw in computed_numbers:
        for tok in re.findall(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)", str(raw)):
            allowed.add(tok)
            if "," in tok and "." in tok:
                allowed.add(tok.translate(str.maketrans({",": ".", ".": ","})))
            elif tok.count(",") == 1:
                allowed.add(tok.replace(",", "."))
            elif tok.count(".") == 1:
                allowed.add(tok.replace(".", ","))
    return allowed


_THOUSANDS_DOT_RE = re.compile(r"^\d{1,3}(?:\.\d{3}){2,}$")
_THOUSANDS_COMMA_RE = re.compile(r"^\d{1,3}(?:,\d{3}){2,}$")


def _expand_source_number_variants(source: str) -> set[str]:
    """Extract numeric tokens from source plus unambiguous date and multi-group thousand variants."""
    allowed = set(re.findall(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)", source))
    # ISO dates (YYYY-MM-DD) -> allow DD.MM.YYYY, D.M.YYYY, and unpadded D / M parts.
    for match in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", source):
        yyyy, mm, dd = match.group(1), match.group(2), match.group(3)
        d_int, m_int = int(dd), int(mm)
        if 1 <= m_int <= 12 and 1 <= d_int <= 31:
            allowed.update(
                {
                    f"{dd}.{mm}.{yyyy}",
                    f"{d_int}.{m_int}.{yyyy}",
                    str(d_int),
                    str(m_int),
                }
            )
    # Reverse: DD/MM/YYYY or DD.MM.YYYY -> allow DD.MM.YYYY, D.M.YYYY, and unpadded D / M parts.
    for match in re.finditer(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b", source):
        dd, mm, yyyy = match.group(1), match.group(2), match.group(3)
        d_int, m_int = int(dd), int(mm)
        if 1 <= m_int <= 12 and 1 <= d_int <= 31:
            allowed.update(
                {
                    f"{d_int:02d}.{m_int:02d}.{yyyy}",
                    f"{d_int}.{m_int}.{yyyy}",
                    str(d_int),
                    str(m_int),
                }
            )
    # Strict multi-group thousand-grouped integers (>= 1,000,000): allow dot <-> comma swap only.
    for tok in list(allowed):
        if _THOUSANDS_DOT_RE.fullmatch(tok):
            allowed.add(tok.replace(".", ","))
        elif _THOUSANDS_COMMA_RE.fullmatch(tok):
            allowed.add(tok.replace(",", "."))
    return allowed


def validate_output(
    output: str,
    evidence: list,
    question: str = "",
    *,
    computed_numbers: set[str] | None = None,
) -> str | None:
    """Conservative guard verifying citations, numbers (including Decimal results), and causal prose."""
    citations = _extract_citations(output)
    if not output.strip() or not citations or any(n < 1 or n > len(evidence) for n in citations):
        return "Phản hồi Colab thiếu trích dẫn hợp lệ; đang trả bằng chứng gốc."
    from .financial_tables import fold

    if any(term in fold(question) for term in ["tai sao", "nguyen nhan", "vi sao"]):
        abstentions = [
            "chua du bang chung",
            "khong du bang chung",
            "khong giai thich",
            "khong cung cap",
            "khong neu",
            "khong the xac dinh",
        ]
        for line in output.splitlines():
            if not line.strip():
                continue
            if any(term in fold(line) for term in abstentions):
                continue
            line_refs = _extract_citations(line)
            if not line_refs:
                return (
                    "Chưa xác minh được lập luận nguyên nhân; chỉ hiển thị bằng chứng gốc, "
                    "không suy biến động số liệu thành nguyên nhân."
                )
            if not any(is_explanatory_prose_evidence(evidence[n - 1]) for n in line_refs):
                return (
                    "Chưa xác minh được lập luận nguyên nhân; chỉ hiển thị bằng chứng gốc, "
                    "không suy biến động số liệu thành nguyên nhân."
                )
    computed_allowed = _expand_computed_number_variants(computed_numbers)
    for paragraph in output.splitlines():
        if not paragraph.strip():
            continue
        refs = _extract_citations(paragraph) or citations
        prose = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", paragraph)
        prose = re.sub(r"^\s*\d+[.)]\s+", "", prose)
        values = re.findall(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)", prose)
        if values:
            source = " ".join(evidence[n - 1].text for n in refs)
            allowed = _expand_source_number_variants(source) | computed_allowed
            mismatched = [value for value in values if value not in allowed]
            if mismatched:
                logger.warning(
                    "Colab output rejected due to mismatched numeric tokens %s against refs %s",
                    mismatched,
                    refs,
                )
                return "Phản hồi Colab nêu số không đối chiếu được với nguồn được dẫn; đang trả bằng chứng gốc."
    return None


def synthesize(settings, question: str, evidence_text: str) -> tuple[str, str | None, float | None]:
    remote_base(settings)
    if len(evidence_text) > 12000:
        raise ColabGPUError("Bằng chứng quá dài; giảm top_k hoặc hỏi cụ thể hơn.")
    lock_timeout = max(0.0, float(getattr(settings, "colab_lock_timeout", 3.0)))
    if not _generation_lock.acquire(timeout=lock_timeout):
        raise ColabGPUError("Colab GPU đang xử lý yêu cầu khác; đang trả bằng chứng gốc.")
    try:
        payload = _post_json(
            settings,
            "/v1/qa/synthesize",
            {"question": question, "evidence": evidence_text},
        )
        answer = payload.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ColabGPUError("Colab GPU trả câu trả lời rỗng hoặc sai định dạng.")
        return (
            answer.strip(),
            payload.get("model"),
            float(payload["elapsed_seconds"]) if payload.get("elapsed_seconds") is not None else None,
        )
    finally:
        _generation_lock.release()


def parse_intent(settings, question: str, metrics: list[dict[str, str]]) -> dict[str, Any]:
    remote_base(settings)
    lock_timeout = max(0.0, float(getattr(settings, "colab_lock_timeout", 3.0)))
    if not _generation_lock.acquire(timeout=lock_timeout):
        raise ColabGPUError("Colab GPU đang bận.")
    try:
        return _post_json(
            settings,
            "/v1/qa/parse_intent",
            {"question": question, "metrics": metrics},
        )
    finally:
        _generation_lock.release()


def plan_formula(
    settings, question: str, fact_candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    remote_base(settings)
    if not fact_candidates:
        return {
            "supported": False,
            "expression": None,
            "used_vars": [],
            "result_unit": "%",
            "label": "",
            "reason": "Không có dữ kiện tài chính ứng viên.",
        }
    lock_timeout = max(0.0, float(getattr(settings, "colab_lock_timeout", 3.0)))
    if not _generation_lock.acquire(timeout=lock_timeout):
        raise ColabGPUError("Colab GPU đang bận.")
    try:
        payload = _post_json(
            settings,
            "/v1/qa/plan_formula",
            {"question": question, "facts": fact_candidates},
        )
        if not isinstance(payload, dict):
            raise ColabGPUError("Colab GPU trả kế hoạch công thức không hợp lệ.")
        return {
            "supported": bool(payload.get("supported", False)),
            "expression": (
                payload.get("expression")
                if isinstance(payload.get("expression"), str)
                else None
            ),
            "used_vars": [
                str(v) for v in (payload.get("used_vars") or []) if isinstance(v, str)
            ],
            "result_unit": str(payload.get("result_unit") or "%"),
            "label": str(payload.get("label") or ""),
            "reason": (
                payload.get("reason") if isinstance(payload.get("reason"), str) else None
            ),
        }
    finally:
        _generation_lock.release()


def ocr_page_remote(settings, png_bytes: bytes, *, dpi: int = 200) -> dict[str, Any]:
    return _post_json(
        settings,
        "/v1/ocr",
        {"image_base64": base64.b64encode(png_bytes).decode("ascii"), "dpi": dpi},
    )


def parse_page_remote(settings, png_bytes: bytes, *, dpi: int = 200) -> dict[str, Any]:
    return _post_json(
        settings,
        "/v1/page/parse",
        {"image_base64": base64.b64encode(png_bytes).decode("ascii"), "dpi": dpi},
    )


def parse_chart_remote(settings, png_bytes: bytes, *, title: str = "") -> dict[str, Any]:
    return _post_json(
        settings,
        "/v1/chart/parse",
        {"image_base64": base64.b64encode(png_bytes).decode("ascii"), "title": title},
    )


def verify_table_rows_remote(
    settings,
    img_bytes: bytes,
    *,
    rows: list[dict[str, Any]],
    statement: str | None = None,
) -> dict[str, Any]:
    return _post_json(
        settings,
        "/v1/table/verify_rows",
        {
            "image_base64": base64.b64encode(img_bytes).decode("ascii"),
            "rows": rows,
            "statement": statement,
        },
    )


def embed_texts(settings, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    payload = _post_json(settings, "/v1/embed", {"texts": texts})
    vectors = payload.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise ColabGPUError("Colab GPU trả số lượng vector embedding không khớp.")
    return vectors


def rerank_passages(
    settings,
    query: str,
    passages: list[str],
    top_n: int | None = None,
) -> list[tuple[int, float]]:
    if not passages or not query.strip():
        return []
    body: dict[str, Any] = {"query": query, "passages": passages}
    if top_n is not None:
        body["top_n"] = int(top_n)
    payload = _post_json(settings, "/v1/rerank", body)
    scores = payload.get("scores")
    ranked = payload.get("ranked_indices")
    if not isinstance(scores, list) or len(scores) != len(passages) or not isinstance(ranked, list):
        raise ColabGPUError("Colab GPU trả kết quả rerank không hợp lệ.")
    pairs: list[tuple[int, float]] = []
    seen: set[int] = set()
    for raw_idx in ranked:
        if not isinstance(raw_idx, int) or isinstance(raw_idx, bool):
            raise ColabGPUError("Colab GPU trả chỉ số rerank không hợp lệ.")
        if 0 <= raw_idx < len(passages) and raw_idx not in seen:
            seen.add(raw_idx)
            pairs.append((raw_idx, float(scores[raw_idx])))
    if top_n is not None and top_n >= 0:
        return pairs[:top_n]
    return pairs
