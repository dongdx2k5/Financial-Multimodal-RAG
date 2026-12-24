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
import time
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from threading import Lock, local
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .text_utils import fold, parse_localized_decimal

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_CODES = frozenset({408, 425, 429, 502, 503, 504})

class ColabGPUError(RuntimeError):
    """Raised when the remote Colab GPU worker is unconfigured, unreachable, or unsafe."""


_generation_lock = Lock()


@contextmanager
def _acquire_colab_slot(
    settings,
    *,
    busy_message: str = "Colab GPU đang xử lý yêu cầu khác; đang trả bằng chứng gốc.",
):
    lock_timeout = max(0.0, float(getattr(settings, "colab_lock_timeout", 45.0)))
    if not _generation_lock.acquire(timeout=lock_timeout):
        raise ColabGPUError(busy_message)
    try:
        yield
    finally:
        _generation_lock.release()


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


def _extract_http_error_detail(exc: HTTPError) -> str:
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
    return detail


def _retry_delay_seconds(attempt: int, base_backoff: float, retry_after_header: str | None = None) -> float:
    if retry_after_header:
        try:
            parsed_ra = float(retry_after_header.strip())
            if parsed_ra >= 0:
                return min(parsed_ra, 5.0)
        except ValueError:
            pass
    return min(max(0.0, base_backoff) * (2**attempt), 5.0)


def _post_json(
    settings,
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float | None = None,
    max_retries: int | None = None,
) -> dict[str, Any]:
    base = remote_base(settings)
    encoded_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = _headers(settings)
    req_timeout = timeout or float(getattr(settings, "colab_timeout", 120.0))
    retries = (
        max(0, int(max_retries))
        if max_retries is not None
        else max(0, int(getattr(settings, "colab_max_retries", 2)))
    )
    base_backoff = max(0.0, float(getattr(settings, "colab_retry_backoff", 0.4)))

    for attempt in range(retries + 1):
        req = Request(
            base + path,
            data=encoded_body,
            headers=req_headers,
            method="POST",
        )
        try:
            with urlopen(req, timeout=req_timeout) as resp:
                data = json.load(resp)
            if not isinstance(data, dict):
                raise ColabGPUError("Phản hồi Colab GPU API không phải JSON object hợp lệ.")
            return data
        except HTTPError as exc:
            if exc.code in {401, 403}:
                raise ColabGPUError(
                    "Colab GPU API từ chối xác thực; kiểm tra COLAB_API_TOKEN."
                ) from exc
            if exc.code == 404:
                raise ColabGPUError(f"Endpoint Colab không tồn tại ({path}).") from exc
            detail = _extract_http_error_detail(exc)
            if exc.code in _TRANSIENT_HTTP_CODES and attempt < retries:
                hdrs = getattr(exc, "headers", None)
                ra = hdrs.get("Retry-After") if hasattr(hdrs, "get") else None
                delay = _retry_delay_seconds(attempt, base_backoff, ra)
                logger.warning(
                    "Colab HTTP %s on %s (attempt %d/%d, detail=%r); retrying in %.2fs",
                    exc.code,
                    path,
                    attempt + 1,
                    retries + 1,
                    detail,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
                continue
            suffix = f": {detail}" if detail else "."
            raise ColabGPUError(f"Colab GPU API trả lỗi HTTP {exc.code}{suffix}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            if attempt < retries:
                delay = _retry_delay_seconds(attempt, base_backoff)
                logger.warning(
                    "Colab network/timeout error on %s (%s, attempt %d/%d); retrying in %.2fs",
                    path,
                    exc,
                    attempt + 1,
                    retries + 1,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
                continue
            raise ColabGPUError(
                "Không kết nối được Google Colab GPU API hoặc đã hết thời gian chờ."
            ) from exc
        except (ValueError, TypeError) as exc:
            raise ColabGPUError("Phản hồi JSON từ Colab GPU API không hợp lệ.") from exc
    raise ColabGPUError("Không kết nối được Google Colab GPU API hoặc đã hết thời gian chờ.")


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


_GROUNDING_REL_TOL = Decimal("0.01")

_VERIFIER_UNIT_SCALES: dict[str, Decimal] = {
    "vnd": Decimal(1),
    "dong": Decimal(1),
    "nghin": Decimal(1_000),
    "ngan": Decimal(1_000),
    "nghin dong": Decimal(1_000),
    "ngan dong": Decimal(1_000),
    "nghin vnd": Decimal(1_000),
    "ngan vnd": Decimal(1_000),
    "thousand": Decimal(1_000),
    "trieu": Decimal(1_000_000),
    "trieu dong": Decimal(1_000_000),
    "trieu vnd": Decimal(1_000_000),
    "million": Decimal(1_000_000),
    "ty": Decimal(1_000_000_000),
    "ty dong": Decimal(1_000_000_000),
    "ty vnd": Decimal(1_000_000_000),
    "billion": Decimal(1_000_000_000),
    "nghin ty": Decimal(1_000_000_000_000),
    "ngan ty": Decimal(1_000_000_000_000),
    "nghin ty dong": Decimal(1_000_000_000_000),
    "ngan ty dong": Decimal(1_000_000_000_000),
    "nghin ty vnd": Decimal(1_000_000_000_000),
    "ngan ty vnd": Decimal(1_000_000_000_000),
}

_UNIT_LOOKAHEAD = (
    r"(?:nghìn|ngàn|nghin|ngan|triệu|trieu|tỷ|ty|vnd|đồng|dong|usd"
    r"|billion|million|thousand|phần\s+trăm|phan\s+tram|lần|lan|%)"
)
_OFFICIAL_METRIC_CODE_PAT = (
    r"(?:0[12]|1[01]|2[0-6]|3[0-2]|40|5[0-2]|6[01]|70"
    r"|1[0-6]0|2[0-8]0|3[013]0|4[04]0)"
)

_NON_FINANCIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 1. Citation brackets [1], [1, 2]
    re.compile(r"\[\d+(?:\s*,\s*\d+)*\]"),
    # 2. Leading list bullets: "1. ", "2) ", "(1) "
    re.compile(r"(?m)^\s*(?:\(\d{1,2}\)|\d{1,2}[.)])\s+"),
    # 3. Circular / legal decree IDs & accounting form codes (TT200/2014/TT-BTC, B01-DN)
    re.compile(
        r"(?i)\b(?:thông\s+tư|thong\s+tu|nghị\s+định|nghi\s+dinh|quyết\s+định|quyet\s+dinh"
        r"|circular|decree)(?:\s+(?:số|so|no\.?))?\s*\d+(?:\s*/\s*\d{4})?(?:\s*/\s*[A-Za-z0-9\-]+)?"
    ),
    re.compile(r"\b[Bb]0[1-9][a-zA-Z]?\s*-\s*[Dd][Nn]\b"),
    # 4. Full calendar dates (DD/MM/YYYY, DD.MM.YYYY, DD-MM-YYYY, YYYY-MM-DD, YYYY/MM/DD, "ngày 30 tháng 06 năm 2026")
    re.compile(r"\b(?:0?[1-9]|[12]\d|3[01])[./-](?:0?[1-9]|1[0-2])[./-](?:19|20)\d{2}\b"),
    re.compile(r"\b(?:19|20)\d{2}[/-]\d{1,2}[/-]\d{1,2}\b"),
    re.compile(
        r"(?i)\b(?:ngày|ngay)\s+\d{1,2}\s+(?:tháng|thang)\s+\d{1,2}"
        r"(?:\s+(?:năm|nam)\s+(?:19|20)\d{2})?\b"
    ),
    re.compile(
        r"(?i)\b(?:tháng|thang)\s+\d{1,2}(?:\s*[/-]\s*|\s+(?:năm|nam)\s+)(?:19|20)\d{2}\b"
    ),
    # 5. Quarters, half-years, 9-month periods, MM/YYYY, and contextual years
    re.compile(
        r"(?i)\b(?:quý|quy|q)\s*(?:iv|iii|ii|i|[1-4])"
        r"(?:\s*[/-]\s*(?:19|20)\d{2}|\s+(?:năm|nam)\s+(?:19|20)\d{2}|\s+(?:19|20)\d{2})?\b"
    ),
    re.compile(r"\b(?:19|20)\d{2}\s*[-–]\s*(?:[Qq][1-4]|[Hh][12]|9[Mm])\b"),
    re.compile(
        r"(?i)\b(?:0?[369]|12)\s*(?:tháng|thang)"
        r"(?:\s+(?:đầu|cuối|dau|cuoi)\s+(?:năm|nam))?"
        r"(?:\s+(?:(?:năm|nam)\s+)?(?:19|20)\d{2})?\b"
    ),
    re.compile(r"(?i)\b(?:6t|9t|h[12])\s*[/-]?\s*(?:19|20)\d{2}\b"),
    re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:19|20)\d{2}\b"),
    re.compile(
        rf"(?i)\b(?:năm(?:\s+tài\s+chính)?|nam(?:\s+tai\s+chinh)?|niên\s+độ|nien\s+do"
        rf"|kỳ|ky|giai\s+đoạn|giai\s+doan|cuối\s+năm|đầu\s+năm|cuoi\s+nam|dau\s+nam"
        rf"|trong|so\s+với|so\s+voi|của|cua|tại|tai|đến|den|từ|tu"
        rf"|fiscal\s+year|year(?:\s+ended)?)\s+(?:19|20)\d{{2}}"
        rf"(?:\s*[-–/]\s*(?:19|20)\d{{2}})?\b(?!\s*{_UNIT_LOOKAHEAD})"
    ),
    # 6. Page numbers ("Trang 8", "trang PDF 12", "tr. 8", "Page 8/55")
    re.compile(r"(?i)\b(?:trang(?:\s+pdf)?|page|tr\.)\s*#?\d+(?:\s*(?:/|trên|của|of)\s*\d+)?\b"),
    # 7. Note references ("Thuyết minh 14", "Thuyết minh số V.14", "TM 14", "VI.1", "Note 14")
    re.compile(
        r"(?i)\b(?:thuyết\s+minh(?:\s+số)?|thuyet\s+minh(?:\s+so)?|tm|notes?|mục|muc)"
        r"\s*:?\s*(?:[IVXLCDM]{1,5}\.)?\d+(?:\.\d+)*[a-z]?\b"
    ),
    re.compile(r"\b[IVX]{1,4}\.\d+(?:\.\d+)*[a-z]?\b"),
    # 8. Metric codes ("mã 260", "mã 260, 200, 210", "chỉ tiêu 210", "(260) đạt...", and table code column)
    re.compile(
        rf"(?i)\b(?:các\s+|cac\s+)?(?:mã(?:\s+số|\s+chỉ\s+tiêu|\s+dòng)?"
        rf"|ma(?:\s+so|\s+chi\s+tieu|\s+dong)?|chỉ\s+tiêu(?:\s+mã|\s+số)?|codes?)"
        rf"\s*:?\s*\(?\d{{2,3}}[a-z]?\)?(?![.,]\d)(?!\s*{_UNIT_LOOKAHEAD})"
        rf"(?:\s*(?:,|;|và|va|hoặc|hoac|/|&)\s*\(?\d{{2,3}}[a-z]?\)?(?![.,]\d)(?!\s*{_UNIT_LOOKAHEAD}))*"
    ),
    re.compile(
        rf"(?<=[A-Za-zÀ-ỹĐđ])\s*\(\s*{_OFFICIAL_METRIC_CODE_PAT}\s*\)"
        r"(?=\s*(?:là|la|đạt|dat|gồm|gom|:|,|\s+và\b|\s+va\b))"
    ),
    re.compile(
        rf"(?:(?<=[A-Za-zÀ-ỹĐđ])|(?<=\|))\s+{_OFFICIAL_METRIC_CODE_PAT}"
        r"(?=(?:\s*\|\s*|\s{2,}|\s+)(?:[IVX]{1,4}\.\d+[a-z]?(?:\s*\|\s*|\s+))?"
        r"\(?-?(?:\d{1,3}(?:[.,]\d{3})+|\d{4,})\b)"
    ),
)

_FINANCIAL_NUM_RE = re.compile(
    r"(?:"
    r"\(\s*(?P<paren>\d+(?:[.,]\d+)*)\s*\)"
    r"|(?<![\w.,])-(?P<neg>\d+(?:[.,]\d+)*)(?!\w)"
    r"|(?<![\w.,])\+?(?P<pos>\d+(?:[.,]\d+)*)(?!\w)"
    r")"
    r"(?:\s*(?P<unit>"
    r"(?:nghìn|ngàn|nghin|ngan)\s+(?:tỷ|ty)(?:\s+(?:đồng|dong|vnd))?\b"
    r"|(?:tỷ|ty)(?:\s+(?:đồng|dong|vnd))?\b"
    r"|(?:triệu|trieu)(?:\s+(?:đồng|dong|vnd))?\b"
    r"|(?:nghìn|ngàn|nghin|ngan)(?:\s+(?:đồng|dong|vnd))?\b"
    r"|(?:vnd|đồng|dong|billion|million|thousand)\b"
    r"|%"
    r"|(?:phần\s+trăm|phan\s+tram)\b"
    r"|(?:lần|lan)\b"
    r"))?",
    re.IGNORECASE,
)

_HEADER_UNIT_RE = re.compile(
    r"(?:đơn\s+vị(?:\s+tính)?|don\s+vi(?:\s+tinh)?|đvt|dvt|unit)\s*[:\-]?\s*"
    r"((?:nghìn|ngàn|nghin|ngan)\s+(?:tỷ|ty)(?:\s+(?:đồng|dong|vnd))?"
    r"|(?:tỷ|ty)(?:\s+(?:đồng|dong|vnd))?"
    r"|(?:triệu|trieu)(?:\s+(?:đồng|dong|vnd))?"
    r"|(?:nghìn|ngàn|nghin|ngan)(?:\s+(?:đồng|dong|vnd))?"
    r"|vnd|đồng|dong)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedNumber:
    raw: str
    value: Decimal
    kind: Literal["currency", "percent", "ratio", "unscaled", "invalid"]
    scale: Decimal | None = None

    @property
    def scaled_value(self) -> Decimal:
        return self.value * self.scale if self.scale is not None else self.value


def _classify_unit(raw_unit: str | None) -> tuple[Literal["currency", "percent", "ratio", "unscaled"], Decimal | None]:
    if not raw_unit:
        return "unscaled", None
    cleaned = " ".join(fold(raw_unit).split())
    if cleaned == "%" or cleaned == "phan tram":
        return "percent", None
    if cleaned == "lan":
        return "ratio", None
    scale = _VERIFIER_UNIT_SCALES.get(cleaned)
    if scale is not None:
        return "currency", scale
    return "unscaled", None


def _mask_non_financial_spans(text: str) -> str:
    masked = text
    for pattern in _NON_FINANCIAL_PATTERNS:
        masked = pattern.sub(" ", masked)
    return masked


def extract_financial_numbers(text: str) -> list[ExtractedNumber]:
    """Extract normalized financial numbers (with unit scale & sign) while ignoring dates/codes/pages."""
    masked = _mask_non_financial_spans(text)
    results: list[ExtractedNumber] = []
    for match in _FINANCIAL_NUM_RE.finditer(masked):
        raw_full = " ".join(match.group(0).strip().split())
        if match.group("paren") is not None:
            num_literal = f"({match.group('paren')})"
        elif match.group("neg") is not None:
            num_literal = f"-{match.group('neg')}"
        else:
            num_literal = match.group("pos") or ""
        kind, scale = _classify_unit(match.group("unit"))
        try:
            dec_val = parse_localized_decimal(num_literal)
        except ValueError:
            results.append(ExtractedNumber(raw=raw_full, value=Decimal(0), kind="invalid"))
            continue
        results.append(ExtractedNumber(raw=raw_full, value=dec_val, kind=kind, scale=scale))
    return results


def _detect_evidence_header_scale(ev) -> Decimal | None:
    text = getattr(ev, "text", "") or ""
    if m := _HEADER_UNIT_RE.search(text[:600]):
        _, scale = _classify_unit(m.group(1))
        if scale is not None:
            return scale
    graph_facts = getattr(ev, "graph_facts", None) or []
    scales = {
        scale
        for fact in graph_facts
        if (scale := _classify_unit(getattr(fact, "unit", None))[1]) is not None
    }
    return next(iter(scales)) if len(scales) == 1 else None


def _approx_equal(
    actual: Decimal, expected: Decimal, rel_tol: Decimal = _GROUNDING_REL_TOL
) -> bool:
    if actual == expected:
        return True
    if actual == 0 or expected == 0:
        return False
    if (actual < 0) != (expected < 0):
        return False
    return abs(actual - expected) <= abs(expected) * rel_tol


def _parse_computed_decimals(
    computed_numbers: set[str] | None, *, allow_verbal_decline_neg: bool = False
) -> list[Decimal]:
    allowed: list[Decimal] = []
    if not computed_numbers:
        return allowed
    for raw in computed_numbers:
        raw_str = str(raw).strip()
        if not raw_str:
            continue
        explicit_neg = raw_str.startswith("-") or (
            raw_str.startswith("(") and raw_str.endswith(")")
        )
        try:
            dec = parse_localized_decimal(raw_str)
        except ValueError:
            try:
                dec = Decimal(raw_str)
            except InvalidOperation:
                continue
        if not dec.is_finite():
            continue
        allowed.append(dec)
        if allow_verbal_decline_neg and not explicit_neg and dec > 0:
            allowed.append(-dec)
    return allowed


@dataclass
class _EvidenceNumericPool:
    direct_currency_vnd: list[Decimal]
    direct_raw: list[Decimal]
    direct_percent: list[Decimal]
    vnd_series: list[Decimal]
    raw_series: list[Decimal]
    percent_series: list[Decimal]
    context_years: set[int]


def _build_evidence_pool(
    cited_evidence: list, question: str = ""
) -> _EvidenceNumericPool:
    direct_currency_vnd: list[Decimal] = []
    direct_raw: list[Decimal] = []
    direct_percent: list[Decimal] = []
    vnd_series: list[Decimal] = []
    raw_series: list[Decimal] = []
    percent_series: list[Decimal] = []
    context_years: set[int] = {
        int(y) for y in re.findall(r"\b((?:199|20[0-4])\d)\b", question or "")
    }

    for ev in cited_evidence:
        ev_text = getattr(ev, "text", "") or ""
        context_years.update(int(y) for y in re.findall(r"\b((?:199|20[0-4])\d)\b", ev_text))
        header_scale = _detect_evidence_header_scale(ev)

        for item in extract_financial_numbers(ev_text):
            if item.kind == "invalid":
                continue
            if item.kind == "percent":
                direct_percent.append(item.value)
                direct_raw.append(item.value)
                percent_series.append(item.value)
            elif item.kind == "currency":
                vnd_val = item.scaled_value
                direct_currency_vnd.append(vnd_val)
                direct_raw.append(item.value)
                vnd_series.append(vnd_val)
                raw_series.append(item.value)
            elif item.kind == "ratio":
                direct_raw.append(item.value)
                raw_series.append(item.value)
            else:
                direct_raw.append(item.value)
                raw_series.append(item.value)
                direct_currency_vnd.append(item.value)
                if header_scale is not None and header_scale != Decimal(1):
                    scaled_h = item.value * header_scale
                    direct_currency_vnd.append(scaled_h)
                    vnd_series.append(scaled_h)
                else:
                    vnd_series.append(item.value)

        for fact in getattr(ev, "graph_facts", None) or []:
            try:
                f_val = Decimal(str(fact.value))
            except InvalidOperation:
                continue
            if not f_val.is_finite():
                continue
            f_kind, f_scale = _classify_unit(getattr(fact, "unit", None))
            direct_raw.append(f_val)
            if f_kind == "currency" and f_scale is not None:
                direct_currency_vnd.append(f_val * f_scale)
                vnd_series.append(f_val * f_scale)
            elif f_kind == "percent":
                direct_percent.append(f_val)
                percent_series.append(f_val)

    return _EvidenceNumericPool(
        direct_currency_vnd=direct_currency_vnd,
        direct_raw=direct_raw,
        direct_percent=direct_percent,
        vnd_series=vnd_series[:80],
        raw_series=raw_series[:80],
        percent_series=percent_series[:40],
        context_years=context_years,
    )


def _comparable_pair(a: Decimal, b: Decimal) -> bool:
    """Prevent pairing tiny leftover index/count tokens against multi-million/billion amounts."""
    if a == 0 or b == 0:
        return True
    lo, hi = (abs(a), abs(b)) if abs(a) <= abs(b) else (abs(b), abs(a))
    return lo * Decimal(10_000) >= hi


def _matches_derived_pair(claim: ExtractedNumber, pool: _EvidenceNumericPool) -> bool:
    """Check A - B, (A - B) / |B| * 100%, and A / B across pairs in cited evidence (<= 1% error)."""
    if claim.kind in {"currency", "unscaled"}:
        target = claim.scaled_value if claim.kind == "currency" else claim.value
        candidate_series = (
            (pool.vnd_series,)
            if claim.kind == "currency"
            else (pool.vnd_series, pool.raw_series)
        )
        for series in candidate_series:
            n = len(series)
            for i in range(n):
                a = series[i]
                for j in range(n):
                    if i == j or not _comparable_pair(a, series[j]):
                        continue
                    if _approx_equal(target, a - series[j]):
                        return True

    if claim.kind in {"percent", "unscaled"}:
        target = claim.value
        for series in (pool.vnd_series, pool.raw_series, pool.percent_series):
            n = len(series)
            for i in range(n):
                a = series[i]
                for j in range(n):
                    if i == j:
                        continue
                    b = series[j]
                    if not _comparable_pair(a, b):
                        continue
                    if claim.kind == "unscaled" and _approx_equal(target, a - b):
                        return True
                    if b == 0:
                        continue
                    diff = a - b
                    abs_b = abs(b)
                    # Signed growth %, magnitude growth % ("giảm 12%"), and percentage share A / B * 100%
                    if _approx_equal(target, (diff / abs_b) * Decimal(100)):
                        return True
                    if _approx_equal(target, (abs(diff) / abs_b) * Decimal(100)):
                        return True
                    if _approx_equal(target, (a / b) * Decimal(100)):
                        return True
                    if claim.kind == "unscaled" and (
                        _approx_equal(target, a / b) or _approx_equal(target, diff / abs_b)
                    ):
                        return True

    if claim.kind == "ratio":
        target = claim.value
        for series in (pool.vnd_series, pool.raw_series):
            n = len(series)
            for i in range(n):
                a = series[i]
                for j in range(n):
                    if i == j or series[j] == 0 or not _comparable_pair(a, series[j]):
                        continue
                    if _approx_equal(target, a / series[j]):
                        return True

    return False


def _is_claim_grounded(
    claim: ExtractedNumber,
    pool: _EvidenceNumericPool,
    computed_decimals: list[Decimal],
) -> bool:
    if claim.kind == "invalid":
        return False

    if any(_approx_equal(claim.value, c) for c in computed_decimals):
        return True
    if claim.kind == "currency" and any(
        _approx_equal(claim.scaled_value, c) for c in computed_decimals
    ):
        return True

    if claim.kind == "currency":
        if any(_approx_equal(claim.scaled_value, v) for v in pool.direct_currency_vnd):
            return True
    elif claim.kind == "percent":
        if any(_approx_equal(claim.value, p) for p in pool.direct_percent):
            return True
        # Also match raw decimal fraction in evidence (e.g., 0.125 -> 12.5%)
        if any(_approx_equal(claim.value, r * Decimal(100)) for r in pool.direct_raw):
            return True
    elif claim.kind == "ratio":
        if any(_approx_equal(claim.value, r) for r in pool.direct_raw):
            return True
    else:
        # Unscaled literal in prose
        if (
            claim.value == claim.value.to_integral_value()
            and 1990 <= int(claim.value) <= 2099
            and int(claim.value) in pool.context_years
        ):
            return True
        if any(_approx_equal(claim.value, r) for r in pool.direct_raw):
            return True
        if any(_approx_equal(claim.value, v) for v in pool.direct_currency_vnd):
            return True

    return _matches_derived_pair(claim, pool)


def validate_output(
    output: str,
    evidence: list,
    question: str = "",
    *,
    computed_numbers: set[str] | None = None,
    allow_missing_rows: bool = False,
) -> str | None:
    """Verify citations, numeric grounding (unit conversion, <=1% rounding, derived math), and causal prose."""
    citations = _extract_citations(output)
    if not output.strip() or not citations or any(n < 1 or n > len(evidence) for n in citations):
        return "Phản hồi Colab thiếu trích dẫn hợp lệ; đang trả bằng chứng gốc."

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

    for paragraph in output.splitlines():
        stripped = paragraph.strip()
        if not stripped:
            continue
        refs = _extract_citations(stripped)
        claims = extract_financial_numbers(stripped)
        if not refs:
            if not claims and stripped.endswith(":"):
                continue
            if allow_missing_rows and not claims:
                f_para = fold(stripped)
                if (
                    re.fullmatch(r"\|?[\s:\-|]+\|?", stripped)
                    or (stripped.startswith("|") and stripped.endswith("|") and any(h in f_para for h in ("ma ck", "doanh nghiep", "nguon", "thong tin")))
                    or any(
                        m in f_para
                        for m in ("khong cong bo", "chua tim thay", "khong co trong bao cao", "khong du du lieu")
                    )
                ):
                    continue
            return "Phản hồi Colab thiếu trích dẫn hợp lệ; đang trả bằng chứng gốc."
        if claims:
            folded_para = fold(stripped)
            has_decline_word = any(
                w in folded_para for w in ("giam ", "sut giam", "lo ", "am ")
            )
            computed_decimals = _parse_computed_decimals(
                computed_numbers, allow_verbal_decline_neg=has_decline_word
            )
            cited_ev = [evidence[n - 1] for n in refs]
            pool = _build_evidence_pool(cited_ev, question=question)
            unverified = [
                c for c in claims if not _is_claim_grounded(c, pool, computed_decimals)
            ]
            if unverified:
                unverified_labels = [c.raw for c in unverified]
                logger.warning(
                    "Grounding check failed: unverified numbers %s in paragraph %r "
                    "(cited_refs=%s, evidence_vnd=%s, evidence_raw=%s)",
                    unverified_labels,
                    stripped,
                    refs,
                    [str(v) for v in pool.direct_currency_vnd[:20]],
                    [str(v) for v in pool.direct_raw[:20]],
                )
                return (
                    "Phản hồi Colab nêu số không đối chiếu được với nguồn được dẫn "
                    f"({', '.join(unverified_labels)}); đang trả bằng chứng gốc."
                )
    return None


@dataclass(frozen=True)
class SynthesizeContractResult:
    sufficient: bool
    answer: str
    missing_info: list[str]
    citations: list[int]
    model: str | None = None
    elapsed_seconds: float | None = None


_pot_tls = local()


def consume_last_pot_result():
    """Pop the Program-of-Thought execution metadata from the most recent `synthesize` call on this thread."""
    res = getattr(_pot_tls, "last_result", None)
    _pot_tls.last_result = None
    return res


def consume_last_synthesize_contract() -> SynthesizeContractResult | None:
    """Pop the structured sufficiency contract metadata from the most recent `synthesize` call."""
    res = getattr(_pot_tls, "last_contract", None)
    _pot_tls.last_contract = None
    return res


def format_insufficient_data_message(
    missing_info: list[str] | None = None,
    *,
    available_summary: str = "",
) -> str:
    clean_missing = [str(m).strip() for m in (missing_info or []) if str(m).strip()]
    base = "Không đủ dữ liệu trong báo cáo để trả lời chính xác câu hỏi này."
    if available_summary:
        base += f" {available_summary.strip()}"
    if clean_missing:
        base += " Dữ kiện còn thiếu: " + "; ".join(clean_missing) + "."
    return base


def _try_extract_json_contract(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text or "{" not in text or '"sufficient"' not in text:
        return None
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            idx = pos + 1
            continue
        if isinstance(obj, dict) and "sufficient" in obj:
            return obj
        idx = max(pos + 1, end)
    return None


def synthesize(
    settings,
    question: str,
    evidence_text: str,
    *,
    mode: str = "single",
    max_new_tokens: int | None = None,
) -> tuple[str, str | None, float | None]:
    _pot_tls.last_result = None
    _pot_tls.last_contract = None
    remote_base(settings)
    if len(evidence_text) > 12000:
        raise ColabGPUError("Bằng chứng quá dài; giảm top_k hoặc hỏi cụ thể hơn.")
    body: dict[str, Any] = {"question": question, "evidence": evidence_text}
    if mode != "single":
        body["mode"] = mode
    if max_new_tokens is not None:
        body["max_new_tokens"] = int(max_new_tokens)
    with _acquire_colab_slot(
        settings,
        busy_message="Colab GPU đang xử lý yêu cầu khác; đang trả bằng chứng gốc.",
    ):
        payload = _post_json(
            settings,
            "/v1/qa/synthesize",
            body,
        )
    model_name = payload.get("model")
    elapsed = (
        float(payload["elapsed_seconds"])
        if payload.get("elapsed_seconds") is not None
        else None
    )

    # 1. Handle structured sufficiency contract {"sufficient", "answer", "missing_info", "citations"}
    contract_dict: dict[str, Any] | None = None
    if "sufficient" in payload:
        contract_dict = payload
    elif isinstance(payload.get("answer"), str):
        contract_dict = _try_extract_json_contract(payload["answer"])

    from pydantic import ValidationError

    from .pot import PotError, execute_pot_program, try_parse_pot_json

    raw_pot = payload.get("pot")
    answer = payload.get("answer")
    pot_program = None
    try:
        if isinstance(raw_pot, dict):
            pot_program = try_parse_pot_json(raw_pot)
        elif isinstance(answer, str) and (
            contract_dict is None or "extracted_facts" in answer
        ):
            pot_program = try_parse_pot_json(answer)
    except ValidationError as exc:
        raise ColabGPUError(
            f"Phản hồi JSON Program-of-Thought từ Colab sai cấu trúc ({exc}); đang trả bằng chứng gốc."
        ) from exc

    if pot_program is not None:
        try:
            pot_result = execute_pot_program(
                pot_program,
                evidence_text=evidence_text,
                question=question,
            )
        except PotError as exc:
            raise ColabGPUError(
                f"Phản hồi Program-of-Thought từ Colab không vượt qua kiểm chứng/tính toán ({exc}); "
                "đang trả bằng chứng gốc."
            ) from exc
        _pot_tls.last_result = pot_result
        _pot_tls.last_contract = SynthesizeContractResult(
            sufficient=True,
            answer=pot_result.answer,
            missing_info=[],
            citations=pot_result.cited_source_ids,
            model=model_name,
            elapsed_seconds=elapsed,
        )
        return pot_result.answer, model_name, elapsed

    if contract_dict is not None:
        sufficient = bool(contract_dict.get("sufficient", True))
        missing_info = [
            str(item).strip()
            for item in (contract_dict.get("missing_info") or [])
            if item is not None and str(item).strip()
        ]
        raw_cites = contract_dict.get("citations") or []
        citations = [
            int(c)
            for c in raw_cites
            if (isinstance(c, int) and not isinstance(c, bool))
            or (isinstance(c, str) and c.strip().isdigit())
        ]
        ans_text = str(contract_dict.get("answer") or "").strip()
        if not sufficient:
            msg = ans_text or format_insufficient_data_message(missing_info)
            _pot_tls.last_contract = SynthesizeContractResult(
                sufficient=False,
                answer=msg,
                missing_info=missing_info,
                citations=citations,
                model=model_name,
                elapsed_seconds=elapsed,
            )
            return msg, model_name, elapsed
        if not ans_text:
            raise ColabGPUError("Colab GPU trả câu trả lời rỗng hoặc sai định dạng.")
        _pot_tls.last_contract = SynthesizeContractResult(
            sufficient=True,
            answer=ans_text,
            missing_info=[],
            citations=citations or _extract_citations(ans_text),
            model=model_name,
            elapsed_seconds=elapsed,
        )
        return ans_text, model_name, elapsed

    if not isinstance(answer, str) or not answer.strip():
        raise ColabGPUError("Colab GPU trả câu trả lời rỗng hoặc sai định dạng.")
    clean_ans = answer.strip()
    _pot_tls.last_contract = SynthesizeContractResult(
        sufficient=True,
        answer=clean_ans,
        missing_info=[],
        citations=_extract_citations(clean_ans),
        model=model_name,
        elapsed_seconds=elapsed,
    )
    return clean_ans, model_name, elapsed


def parse_intent(settings, question: str, metrics: list[dict[str, str]]) -> dict[str, Any]:
    remote_base(settings)
    with _acquire_colab_slot(settings, busy_message="Colab GPU đang bận."):
        return _post_json(
            settings,
            "/v1/qa/parse_intent",
            {"question": question, "metrics": metrics},
        )


def plan_formula(
    settings, question: str, fact_candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    remote_base(settings)
    if not fact_candidates:
        return {
            "sufficient": False,
            "supported": False,
            "formula": None,
            "expression": None,
            "used_fact_ids": [],
            "used_vars": [],
            "missing_info": ["Không có dữ kiện tài chính ứng viên trong báo cáo."],
            "result_unit": "%",
            "explanation": "Không có dữ kiện tài chính ứng viên.",
            "label": "",
            "reason": "Không có dữ kiện tài chính ứng viên.",
        }
    with _acquire_colab_slot(settings, busy_message="Colab GPU đang bận."):
        payload = _post_json(
            settings,
            "/v1/qa/plan_formula",
            {"question": question, "facts": fact_candidates},
        )
    if not isinstance(payload, dict):
        raise ColabGPUError("Colab GPU trả kế hoạch công thức không hợp lệ.")
    sufficient = bool(
        payload["sufficient"] if "sufficient" in payload else payload.get("supported", False)
    )
    raw_formula = payload.get("formula") if "formula" in payload else payload.get("expression")
    formula_str = (
        raw_formula.strip() if isinstance(raw_formula, str) and raw_formula.strip() else None
    )
    raw_used = (
        payload.get("used_fact_ids")
        if "used_fact_ids" in payload
        else payload.get("used_vars")
    )
    used_list = [str(v) for v in (raw_used or []) if isinstance(v, str) and v.strip()]
    missing_list = [
        str(m).strip()
        for m in (payload.get("missing_info") or [])
        if m is not None and str(m).strip()
    ]
    raw_unit = payload.get("result_unit")
    norm_unit = (
        raw_unit.strip()
        if isinstance(raw_unit, str) and raw_unit.strip()
        else None
    )
    explanation = str(
        payload.get("explanation") or payload.get("label") or payload.get("reason") or ""
    ).strip()
    label = str(payload.get("label") or (explanation if sufficient else "")).strip()
    reason = (
        payload.get("reason")
        if isinstance(payload.get("reason"), str)
        else ("; ".join(missing_list) if missing_list else (explanation if not sufficient else None))
    )
    return {
        "sufficient": sufficient,
        "supported": sufficient,
        "formula": formula_str,
        "expression": formula_str,
        "used_fact_ids": used_list,
        "used_vars": used_list,
        "missing_info": missing_list,
        "result_unit": norm_unit,
        "explanation": explanation,
        "label": label,
        "reason": reason,
    }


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
    remote_base(settings)
    body: dict[str, Any] = {"query": query, "passages": passages}
    if top_n is not None:
        body["top_n"] = int(top_n)
    rerank_timeout = float(
        getattr(settings, "colab_rerank_timeout", None)
        or getattr(settings, "colab_timeout", 120.0)
    )
    with _acquire_colab_slot(
        settings,
        busy_message="Colab GPU đang xử lý yêu cầu khác nên chưa thể rerank.",
    ):
        try:
            payload = _post_json(settings, "/v1/rerank", body, timeout=rerank_timeout)
        except TypeError:
            # Backward compatibility when unit tests monkeypatch _post_json(_s, path, _body) without kwargs.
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
