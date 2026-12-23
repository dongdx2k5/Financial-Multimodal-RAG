"""Structured Query Parser, Metric Linker, and Structured-First Retrieval Pipeline.

Upgrades structured financial QA so natural Vietnamese queries (accented, unaccented,
abbreviated, or company/period-qualified such as:
- "đầu tư tài chính dài hạn của DGW là bao nhiêu"
- "dau tu tai chinh dai han DGW"
- "tong tai san DGW 6T2026"
- "LNST cua DGW"
) resolve directly against structured facts in PostgreSQL/SQLite and Neo4j/NetworkX
with high-precision Metric Linking (Exact/Fuzzy + Semantic Embedding Similarity >= 0.75).
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any, Literal

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .calculator import _unit_scale
from .financial_tables import (
    METRICS_TT99,
    METRICS_TT200,
    infer_standard_from_facts,
    metrics_for_standard,
    resolve_code_for_standard,
)
from .models import AskResponse, Evidence, FinancialFact
from .text_utils import fold

logger = logging.getLogger(__name__)

DEFAULT_METRIC_LINK_THRESHOLD = 0.75

# Built-in Vietnamese listed enterprise aliases -> canonical stock ticker.
KNOWN_COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "DGW": (
        "dgw",
        "the gioi so",
        "ctcp the gioi so",
        "cong ty co phan the gioi so",
        "digiworld",
    ),
    "TNT": (
        "tnt",
        "tai nguyen",
        "tap doan tai nguyen",
        "ctcp tap doan tai nguyen",
    ),
    "NHH": (
        "nhh",
        "nhua ha noi",
        "ctcp nhua ha noi",
    ),
    "VNM": (
        "vnm",
        "vinamilk",
        "sua viet nam",
        "ctcp sua viet nam",
    ),
    "FPT": ("fpt", "ctcp fpt", "tap doan fpt"),
    "HPG": ("hpg", "hoa phat", "tap doan hoa phat"),
    "MWG": ("mwg", "the gioi di dong", "dau tu the gioi di dong"),
    "VIC": ("vic", "vingroup", "tap doan vingroup"),
    "VHM": ("vhm", "vinhomes", "ctcp vinhomes"),
    "MSN": ("msn", "masan", "tap doan masan"),
    "VCB": ("vcb", "vietcombank", "ngoai thuong viet nam"),
    "CTG": ("ctg", "vietinbank", "cong thuong viet nam"),
    "BID": ("bid", "bidv", "dau tu va phat trien viet nam"),
    "TCB": ("tcb", "techcombank", "ky thuong viet nam"),
    "MBB": ("mbb", "mbbank", "quan doi"),
    "SSI": ("ssi", "chung khoan ssi"),
    "PNJ": ("pnj", "vang bac da quy phu nhuan"),
    "GAS": ("gas", "pv gas", "khi viet nam"),
    "SAB": ("sab", "sabeco", "bia ruou nuoc giai khat sai gon"),
}

_NON_TICKER_UPPER_TOKENS = frozenset(
    {
        "VND",
        "USD",
        "EUR",
        "JPY",
        "ROA",
        "ROE",
        "ROS",
        "ROI",
        "EPS",
        "NAV",
        "PDF",
        "OCR",
        "LLM",
        "VLM",
        "API",
        "SQL",
        "VAT",
        "BCT",
        "BCTC",
        "VCSH",
        "LNST",
        "LNTT",
        "LNG",
        "DTT",
        "TTS",
        "TNV",
        "HTK",
        "NPT",
        "TSCD",
        "TSNH",
        "TSDH",
        "CPBH",
        "TNDN",
        "GTGT",
        "HDKD",
        "SXKD",
        "QLDN",
    }
)

# Financial abbreviations & bilingual synonyms normalized prior to fuzzy & semantic matching.
METRIC_ABBREVIATIONS: tuple[tuple[str, str], ...] = (
    ("von csh", "von chu so huu"),
    ("vcsh", "von chu so huu"),
    ("lnst tndn", "loi nhuan sau thue"),
    ("lnst", "loi nhuan sau thue"),
    ("lai rong", "loi nhuan sau thue"),
    ("loi nhuan rong", "loi nhuan sau thue"),
    ("lntt", "loi nhuan truoc thue"),
    ("ln gop", "loi nhuan gop"),
    ("lng", "loi nhuan gop"),
    ("dtt", "doanh thu thuan"),
    ("dt thuan", "doanh thu thuan"),
    ("dt ban hang", "doanh thu ban hang"),
    ("dt hdtc", "doanh thu hoat dong tai chinh"),
    ("dttc", "doanh thu hoat dong tai chinh"),
    ("dt", "doanh thu"),
    ("gvhb", "gia von hang ban"),
    ("gia von", "gia von hang ban"),
    ("tts", "tong tai san"),
    ("tong cong tai san", "tong tai san"),
    ("tnv", "tong nguon von"),
    ("tong cong nguon von", "tong nguon von"),
    ("tsnh khac", "tai san ngan han khac"),
    ("tsnh", "tai san ngan han"),
    ("tsdh khac", "tai san dai han khac"),
    ("tsdh", "tai san dai han"),
    ("tscd", "tai san co dinh"),
    ("bdsdt", "bat dong san dau tu"),
    ("bds dau tu", "bat dong san dau tu"),
    ("htk", "hang ton kho"),
    ("ton kho", "hang ton kho"),
    ("npt", "no phai tra"),
    ("tong no phai tra", "no phai tra"),
    ("nnh", "no ngan han"),
    ("ndh", "no dai han"),
    ("dttcdh", "dau tu tai chinh dai han"),
    ("dau tu tc dai han", "dau tu tai chinh dai han"),
    ("dttcnh", "dau tu tai chinh ngan han"),
    ("dau tu tc ngan han", "dau tu tai chinh ngan han"),
    ("ptnh", "phai thu ngan han"),
    ("cac khoan phai thu ngan han", "phai thu ngan han"),
    ("ptdh", "phai thu dai han"),
    ("cac khoan phai thu dai han", "phai thu dai han"),
    ("tien va tuong duong tien", "tien va cac khoan tuong duong tien"),
    ("cpbh", "chi phi ban hang"),
    ("cpqldn", "chi phi quan ly doanh nghiep"),
    ("chi phi qldn", "chi phi quan ly doanh nghiep"),
    ("cptc", "chi phi tai chinh"),
    ("cplv", "chi phi lai vay"),
    ("ln hdkd", "loi nhuan thuan tu hoat dong kinh doanh"),
    ("loi nhuan hdkd", "loi nhuan thuan tu hoat dong kinh doanh"),
    ("dong tien kinh doanh", "luu chuyen tien thuan tu hoat dong kinh doanh"),
    ("dong tien hdkd", "luu chuyen tien thuan tu hoat dong kinh doanh"),
    ("lcttkd", "luu chuyen tien thuan tu hoat dong kinh doanh"),
    ("dong tien dau tu", "luu chuyen tien thuan tu hoat dong dau tu"),
    ("dong tien hddt", "luu chuyen tien thuan tu hoat dong dau tu"),
    ("dong tien tai chinh", "luu chuyen tien thuan tu hoat dong tai chinh"),
    ("dong tien hdtc", "luu chuyen tien thuan tu hoat dong tai chinh"),
    # Bilingual English -> canonical folded Vietnamese
    ("long term financial investments", "dau tu tai chinh dai han"),
    ("short term financial investments", "dau tu tai chinh ngan han"),
    ("total assets", "tong tai san"),
    ("total resources", "tong nguon von"),
    ("total equity and liabilities", "tong nguon von"),
    ("current assets", "tai san ngan han"),
    ("non current assets", "tai san dai han"),
    ("long term assets", "tai san dai han"),
    ("cash and cash equivalents", "tien va cac khoan tuong duong tien"),
    ("short term receivables", "phai thu ngan han"),
    ("long term receivables", "phai thu dai han"),
    ("fixed assets", "tai san co dinh"),
    ("investment properties", "bat dong san dau tu"),
    ("long term work in progress", "tai san do dang dai han"),
    ("inventories", "hang ton kho"),
    ("total liabilities", "no phai tra"),
    ("liabilities", "no phai tra"),
    ("current liabilities", "no ngan han"),
    ("short term liabilities", "no ngan han"),
    ("non current liabilities", "no dai han"),
    ("long term liabilities", "no dai han"),
    ("owners equity", "von chu so huu"),
    ("shareholders equity", "von chu so huu"),
    ("net revenue", "doanh thu thuan"),
    ("net sales", "doanh thu thuan"),
    ("cost of goods sold", "gia von hang ban"),
    ("gross profit", "loi nhuan gop"),
    ("financial income", "doanh thu hoat dong tai chinh"),
    ("financial expenses", "chi phi tai chinh"),
    ("interest expenses", "chi phi lai vay"),
    ("selling expenses", "chi phi ban hang"),
    ("general and administrative expenses", "chi phi quan ly doanh nghiep"),
    ("operating profit", "loi nhuan thuan tu hoat dong kinh doanh"),
    ("profit before tax", "loi nhuan truoc thue"),
    ("profit after tax", "loi nhuan sau thue"),
    ("net profit", "loi nhuan sau thue"),
)

# Optional BCTC formal suffixes that carry no extra restrictive meaning when present in DB labels.
_BENIGN_DB_LABEL_SUFFIXES: tuple[str, ...] = (
    "thu nhap doanh nghiep",
    "ve ban hang va cung cap dich vu",
    "cua cong ty me",
    "va cac khoan tuong duong",
)

_DEEP_ANALYSIS_TERMS: tuple[str, ...] = (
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
    "giai trinh",
    "dien giai",
    "danh gia",
    "nhan xet",
    "an toan khong",
    "co an toan",
    "co tot khong",
    "co on khong",
    "suc khoe tai chinh",
    "xu huong",
)

_CALCULATION_OR_MULTI_PERIOD_TERMS: tuple[str, ...] = (
    "tang truong",
    "tang bao nhieu",
    "giam bao nhieu",
    "tang giam",
    "so voi",
    "so sanh",
    "chenh lech",
    "bien loi nhuan",
    "bien lai",
    "he so",
    "ty suat",
    "ty trong",
    "ty le",
    "roa",
    "roe",
    "ros",
    "vong quay",
    "binh quan",
    "trung binh",
    "vuot ke hoach",
)

_QUARTER_END_MMDD = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}


@dataclass(frozen=True)
class ParsedPeriodSpec:
    raw_text: str
    kind: Literal["half_year", "nine_months", "quarter", "date", "year"]
    year: int
    quarter: int | None = None
    iso_date: str | None = None
    flow_labels: tuple[str, ...] = ()
    instant_end_labels: tuple[str, ...] = ()
    instant_start_labels: tuple[str, ...] = ()
    explicit_full_year: bool = False


@dataclass(frozen=True)
class ParsedStructuredQuery:
    raw_question: str
    folded_question: str
    ticker: str | None
    company_mention: str | None
    period: ParsedPeriodSpec | None
    scope: Literal["consolidated", "separate"]
    explicit_scope: bool
    ambiguous_scope: bool
    opening_requested: bool
    metric_query: str
    normalized_metric_query: str
    requires_deep_analysis: bool
    is_calculation_intent: bool


@dataclass(frozen=True)
class MetricCandidate:
    statement: str
    metric_code: str | None
    metric_name: str
    normalized_name: str
    accounting_standard: str = "unknown"
    in_db: bool = True


@dataclass(frozen=True)
class LinkedMetricMatch:
    candidate: MetricCandidate
    score: float
    fuzzy_score: float
    semantic_score: float


def normalize_metric_phrase(text: str) -> str:
    """Fold Vietnamese accents, expand abbreviations, and canonicalize spacing."""
    folded = re.sub(r"[^a-z0-9\s/]", " ", fold(text or ""))
    folded = re.sub(r"\s+", " ", folded).strip()
    if not folded:
        return ""
    for abbr, full in METRIC_ABBREVIATIONS:
        folded = re.sub(r"\b" + re.escape(abbr) + r"\b", full, folded)
    # Collapse accidental duplicated words after expansion (e.g. "doanh thu thuan" from "dt thuan")
    folded = re.sub(r"\bdoanh thu thuan ve ban hang va cung cap dich vu\b", "doanh thu thuan", folded)
    folded = re.sub(r"\bloi nhuan sau thue thu nhap doanh nghiep\b", "loi nhuan sau thue", folded)
    folded = re.sub(r"\bcac khoan dau tu tai chinh dai han\b", "dau tu tai chinh dai han", folded)
    folded = re.sub(r"\bcac khoan dau tu tai chinh ngan han\b", "dau tu tai chinh ngan han", folded)
    folded = re.sub(r"\s+", " ", folded).strip()
    return folded


def _infer_ticker_from_text_or_name(text: str) -> str | None:
    folded = re.sub(r"\s+", " ", fold(text or "")).strip()
    if not folded:
        return None
    for ticker, aliases in KNOWN_COMPANY_ALIASES.items():
        for alias in sorted(aliases, key=len, reverse=True):
            if re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", folded):
                return ticker
    # Filename patterns such as "BCTC_DGW_Q2_2026.pdf" or "DGW-6T2026.pdf"
    for m in re.finditer(r"(?:^|[_\-\s/\\])([A-Z]{3})(?:[_\-\s.]|$)", text or ""):
        cand = m.group(1).upper()
        if cand not in _NON_TICKER_UPPER_TOKENS and cand not in {"BCT", "QII", "QIV", "NAM", "QUY"}:
            return cand
    return None


def _collect_indexed_documents(service: Any) -> list[dict[str, Any]]:
    docs_by_id: dict[str, dict[str, Any]] = {}
    store = getattr(service, "store", None)
    if store is not None and hasattr(store, "list_documents"):
        try:
            for row in store.list_documents():
                did = str(row["id"])
                docs_by_id[did] = dict(row)
        except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            logger.debug("store.list_documents fallback: %s", exc)

    graph = getattr(service, "graph", None)
    if graph is not None and hasattr(graph, "list_reports"):
        try:
            for rep in graph.list_reports():
                did = str(rep["id"])
                merged = {**rep, **docs_by_id.get(did, {})}
                if not merged.get("ticker") and rep.get("ticker"):
                    merged["ticker"] = rep["ticker"]
                if merged.get("scope") in (None, "unknown") and rep.get("scope") not in (None, "unknown"):
                    merged["scope"] = rep["scope"]
                if merged.get("accounting_standard") in (None, "unknown") and rep.get(
                    "accounting_standard"
                ) not in (None, "unknown"):
                    merged["accounting_standard"] = rep["accounting_standard"]
                docs_by_id[did] = merged
        except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            logger.debug("graph.list_reports fallback: %s", exc)

    chunks = getattr(getattr(service, "retriever", None), "chunks", None) or []
    first_page_text: dict[str, str] = {}
    for ch in chunks:
        did = ch.document_id
        if did not in docs_by_id:
            docs_by_id[did] = {
                "id": did,
                "source": ch.source,
                "name": ch.source,
                "ticker": ch.ticker,
                "year": ch.year,
                "scope": ch.scope,
                "accounting_standard": ch.accounting_standard,
            }
        else:
            if not docs_by_id[did].get("ticker") and ch.ticker:
                docs_by_id[did]["ticker"] = ch.ticker
            if docs_by_id[did].get("scope") in (None, "unknown") and ch.scope not in (None, "unknown"):
                docs_by_id[did]["scope"] = ch.scope
        if ch.page <= 2 and len(first_page_text.get(did, "")) < 800:
            first_page_text[did] = (first_page_text.get(did, "") + "\n" + (ch.text or "")).strip()

    for did, meta in docs_by_id.items():
        if meta.get("ticker"):
            meta["ticker"] = str(meta["ticker"]).strip().upper()
            continue
        inferred = (
            _infer_ticker_from_text_or_name(str(meta.get("name") or ""))
            or _infer_ticker_from_text_or_name(str(meta.get("source") or ""))
            or _infer_ticker_from_text_or_name(first_page_text.get(did, ""))
        )
        if not inferred and graph is not None and hasattr(graph, "get_facts"):
            for f in graph.get_facts(did)[:10]:
                if f.ticker:
                    inferred = f.ticker.strip().upper()
                    break
        if inferred:
            meta["ticker"] = inferred
    return list(docs_by_id.values())


def _build_dynamic_company_map(docs: list[dict[str, Any]], service: Any) -> dict[str, set[str]]:
    """Build ticker -> set(folded aliases) combining built-in aliases and DB documents."""
    alias_map: dict[str, set[str]] = {
        ticker: set(aliases) for ticker, aliases in KNOWN_COMPANY_ALIASES.items()
    }
    chunks = getattr(getattr(service, "retriever", None), "chunks", None) or []
    cover_by_doc: dict[str, str] = {}
    for ch in chunks:
        if ch.page == 1 and ch.document_id not in cover_by_doc:
            cover_by_doc[ch.document_id] = ch.text or ""

    for doc in docs:
        ticker = (doc.get("ticker") or "").strip().upper()
        if not ticker:
            continue
        bucket = alias_map.setdefault(ticker, set())
        bucket.add(ticker.lower())
        cover = cover_by_doc.get(str(doc["id"]), "")
        if cover:
            for m in re.finditer(
                r"(?i)công\s+ty\s+(?:cổ\s+phần|cp|tnhh)\s+([A-ZÀ-ỸĐ][A-Za-zÀ-ỹĐđ\s]{2,45})",
                cover,
            ):
                comp_name = re.sub(r"\s+", " ", fold(m.group(1))).strip()
                # Trim trailing address/report noise words
                comp_name = re.split(
                    r"\b(?:bao cao|dia chi|ma so|thong tu|hop nhat|rieng)\b", comp_name
                )[0].strip()
                if 3 <= len(comp_name) <= 45:
                    bucket.add(comp_name)
                    bucket.add(f"cong ty co phan {comp_name}")
                    bucket.add(f"ctcp {comp_name}")
    return alias_map


def _parse_period_from_question(raw_q: str, folded_q: str) -> tuple[ParsedPeriodSpec | None, list[tuple[int, int]]]:
    """Extract period specification and character spans (in folded_q) to strip cleanly."""
    spans: list[tuple[int, int]] = []

    # 1. Exact calendar dates: DD/MM/YYYY, DD-MM-YYYY, or YYYY-MM-DD
    iso_matches = list(re.finditer(r"\b((?:19|20)\d{2})[/-](\d{1,2})[/-](\d{1,2})\b", folded_q))
    dmy_matches = list(re.finditer(r"\b(\d{1,2})[/-](\d{1,2})[/-]((?:19|20)\d{2})\b", folded_q))
    if len(iso_matches) + len(dmy_matches) > 1:
        # Multiple dates (e.g. comparison) — defer to multi-period comparison handler
        return None, []
    if iso_matches:
        m = iso_matches[0]
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        iso = f"{y:04d}-{mo:02d}-{d:02d}"
        spans.append(m.span())
        return (
            ParsedPeriodSpec(
                raw_text=m.group(0),
                kind="date",
                year=y,
                iso_date=iso,
                instant_end_labels=(iso,),
                instant_start_labels=(f"{y:04d}-01-01", f"{y - 1:04d}-12-31"),
            ),
            spans,
        )
    if dmy_matches:
        m = dmy_matches[0]
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        iso = f"{y:04d}-{mo:02d}-{d:02d}"
        spans.append(m.span())
        return (
            ParsedPeriodSpec(
                raw_text=m.group(0),
                kind="date",
                year=y,
                iso_date=iso,
                instant_end_labels=(iso,),
                instant_start_labels=(f"{y:04d}-01-01", f"{y - 1:04d}-12-31"),
            ),
            spans,
        )

    # 2. Semi-annual / 6-month: 6T2026, 6T/2026, H1/2026, 2026-H1, bán niên 2026, 6 tháng đầu năm 2026
    m_hy = re.search(
        r"\b(?:"
        r"(?:6t|h1)\s*[./\-]?\s*((?:19|20)\d{2})"
        r"|((?:19|20)\d{2})\s*[-/]\s*(?:6t|h1)"
        r"|(?:ban\s+nien|giua\s+nien\s+do|6\s*thang(?:\s+dau\s+nam)?)\s*(?:nam\s+)?((?:19|20)\d{2})"
        r")\b",
        folded_q,
    )
    if m_hy:
        y = int(m_hy.group(1) or m_hy.group(2) or m_hy.group(3))
        spans.append(m_hy.span())
        return (
            ParsedPeriodSpec(
                raw_text=m_hy.group(0),
                kind="half_year",
                year=y,
                flow_labels=(f"{y}-H1", f"{y}-Q2"),
                instant_end_labels=(f"{y}-06-30",),
                instant_start_labels=(f"{y}-01-01", f"{y - 1}-12-31"),
            ),
            spans,
        )

    # 3. 9-month: 9T2026, 9T/2026, 9M/2026, 2026-9M, 9 tháng đầu năm 2026
    m_9m = re.search(
        r"\b(?:"
        r"(?:9t|9m)\s*[./\-]?\s*((?:19|20)\d{2})"
        r"|((?:19|20)\d{2})\s*[-/]\s*(?:9t|9m)"
        r"|9\s*thang(?:\s+dau\s+nam)?\s*(?:nam\s+)?((?:19|20)\d{2})"
        r")\b",
        folded_q,
    )
    if m_9m:
        y = int(m_9m.group(1) or m_9m.group(2) or m_9m.group(3))
        spans.append(m_9m.span())
        return (
            ParsedPeriodSpec(
                raw_text=m_9m.group(0),
                kind="nine_months",
                year=y,
                flow_labels=(f"{y}-9M", f"{y}-Q3"),
                instant_end_labels=(f"{y}-09-30",),
                instant_start_labels=(f"{y}-01-01", f"{y - 1}-12-31"),
            ),
            spans,
        )

    # 4. Quarter: Q1..Q4/2026, Quý 1..IV năm 2026, 2026-Q2
    q_matches = list(
        re.finditer(
            r"\b(?:"
            r"(?:quy|q)\s*(iv|iii|ii|i|[1-4])(?:\s*[./\-]\s*|\s+nam\s+|\s+)((?:19|20)\d{2})"
            r"|((?:19|20)\d{2})\s*[-/]\s*q([1-4])"
            r")\b",
            folded_q,
        )
    )
    if len(q_matches) > 1:
        return None, []
    if q_matches:
        m = q_matches[0]
        if m.group(1):
            q_raw = m.group(1)
            q_num = int({"i": "1", "ii": "2", "iii": "3", "iv": "4"}.get(q_raw, q_raw))
            y = int(m.group(2))
        else:
            y = int(m.group(3))
            q_num = int(m.group(4))
        mm_dd = _QUARTER_END_MMDD[q_num]
        spans.append(m.span())
        return (
            ParsedPeriodSpec(
                raw_text=m.group(0),
                kind="quarter",
                year=y,
                quarter=q_num,
                flow_labels=(f"{y}-Q{q_num}",),
                instant_end_labels=(f"{y}-{mm_dd}",),
                instant_start_labels=(f"{y}-01-01", f"{y - 1}-12-31"),
            ),
            spans,
        )

    # 5. Full year / standalone year: "năm 2025", "cả năm 2025", "12T2025", or "2025"
    yr_matches = list(
        re.finditer(
            r"\b(?:(?:ca\s+nam|toan\s+nam|nam|12t)\s*[./\-]?\s*)?((?:19|20)\d{2})\b",
            folded_q,
        )
    )
    distinct_years = {int(m.group(1)) for m in yr_matches}
    if len(distinct_years) > 1:
        return None, []
    if yr_matches:
        m = yr_matches[0]
        y = int(m.group(1))
        prefix = folded_q[m.start() : m.start(1)].strip()
        explicit_fy = bool(prefix) or ("ca nam" in folded_q or "toan nam" in folded_q)
        for ym in yr_matches:
            spans.append(ym.span())
        return (
            ParsedPeriodSpec(
                raw_text=m.group(0),
                kind="year",
                year=y,
                flow_labels=(str(y),),
                instant_end_labels=(f"{y}-12-31",),
                instant_start_labels=(f"{y}-01-01", f"{y - 1}-12-31"),
                explicit_full_year=explicit_fy,
            ),
            spans,
        )

    return None, []


_STRUCTURAL_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bbao\s+cao\s+tai\s+chinh(?:\s+hop\s+nhat|\s+rieng)?\b"),
    re.compile(r"\bbctc(?:\s+hop\s+nhat|\s+rieng)?\b"),
    re.compile(r"\bbao\s+cao(?:\s+hop\s+nhat|\s+rieng)\b"),
    re.compile(r"\bhop\s+nhat\b"),
    re.compile(r"\bcong\s+ty\s+me\b"),
    re.compile(r"\brieng\b"),
    re.compile(r"\bcho\s+(?:toi\s+|minh\s+)?(?:hoi|biet)\b"),
    re.compile(r"\bhay\s+(?:cho\s+biet|neu|tra\s+cuu)\b"),
    re.compile(r"\bla\s+bao\s+nhieu\b"),
    re.compile(r"\bbao\s+nhieu\b"),
    re.compile(r"\bdat\s+muc\b"),
    re.compile(r"\bco\s+gia\s+tri\b"),
    re.compile(r"\bgia\s+tri\b"),
    re.compile(r"\bso\s+lieu\b"),
    re.compile(r"\bchi\s+tieu\b"),
    re.compile(r"\bkhoan\s+muc\b"),
    re.compile(r"\bma\s+co\s+phieu\b"),
    re.compile(r"\bco\s+phieu\b"),
    re.compile(r"\bcong\s+ty\s+co\s+phan\b"),
    re.compile(r"\bcong\s+ty\b"),
    re.compile(r"\bctcp\b"),
    re.compile(r"\btai\s+thoi\s+diem\b"),
    re.compile(r"\bthoi\s+diem\b"),
    re.compile(r"\btai\s+ngay\b"),
    re.compile(r"\bvao\s+ngay\b"),
    re.compile(r"\bcuoi\s+ky\b"),
    re.compile(r"\bdau\s+ky\b"),
    re.compile(r"\bdau\s+nam\b"),
    re.compile(r"\bcuoi\s+nam\b"),
    re.compile(r"\bhien\s+tai\b"),
    re.compile(r"\bhien\s+nay\b"),
    re.compile(r"\btrong\s+ky\b"),
    re.compile(r"\bcua\b"),
    re.compile(r"\bvao\b"),
    re.compile(r"\bnam\b"),
    re.compile(r"\bky\b"),
    re.compile(r"\bla\b"),
)


def parse_structured_query(question: str, service: Any = None) -> ParsedStructuredQuery:
    """Parse ticker/company, reporting period, scope, and clean financial metric phrase."""
    raw_q = (question or "").strip()
    folded_q = re.sub(r"\s+", " ", fold(raw_q)).strip()

    docs = _collect_indexed_documents(service) if service is not None else []
    company_map = _build_dynamic_company_map(docs, service)
    indexed_tickers = {
        str(d.get("ticker")).strip().upper()
        for d in docs
        if d.get("ticker")
    }

    matched_ticker: str | None = None
    matched_company_span: tuple[int, int] | None = None
    matched_company_text: str | None = None

    # 1. Match multi-word company aliases or known tickers (longest alias first)
    candidate_aliases: list[tuple[int, str, str]] = []
    for ticker, aliases in company_map.items():
        # Prioritize tickers present in DB when aliases tie
        db_priority = 1 if ticker in indexed_tickers else 0
        for alias in aliases:
            candidate_aliases.append((len(alias) * 2 + db_priority, ticker, alias))
    candidate_aliases.sort(key=lambda item: -item[0])

    for _, ticker, alias in candidate_aliases:
        m = re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", folded_q)
        if m:
            matched_ticker = ticker
            matched_company_span = m.span()
            matched_company_text = m.group(0)
            break

    # 2. Fallback: explicit uppercase 3-letter Vietnamese stock code in raw_q (e.g. "của ABC", "mã VPB")
    if matched_ticker is None:
        for m_up in re.finditer(r"\b([A-Z]{3})\b", raw_q):
            cand = m_up.group(1)
            if cand in _NON_TICKER_UPPER_TOKENS:
                continue
            m_fold = re.search(r"\b" + re.escape(cand.lower()) + r"\b", folded_q)
            matched_ticker = cand
            if m_fold:
                matched_company_span = m_fold.span()
                matched_company_text = m_fold.group(0)
            break

    # 3. Extract reporting period
    period_spec, period_spans = _parse_period_from_question(raw_q, folded_q)

    # 4. Extract report scope (default = consolidated)
    has_cons = bool(re.search(r"\b(?:hop\s+nhat|consolidated)\b", folded_q))
    has_sep = bool(re.search(r"\b(?:rieng|cong\s+ty\s+me|separate)\b", folded_q))
    ambiguous_scope = has_cons and has_sep
    if has_sep and not has_cons:
        scope: Literal["consolidated", "separate"] = "separate"
        explicit_scope = True
    elif has_cons and not has_sep:
        scope = "consolidated"
        explicit_scope = True
    else:
        scope = "consolidated"
        explicit_scope = False

    opening_requested = bool(re.search(r"\b(?:dau\s+ky|dau\s+nam)\b", folded_q))
    requires_deep_analysis = any(
        re.search(r"\b" + re.escape(term) + r"\b", folded_q) for term in _DEEP_ANALYSIS_TERMS
    )
    is_calc = any(
        re.search(r"\b" + re.escape(term) + r"\b", folded_q)
        for term in _CALCULATION_OR_MULTI_PERIOD_TERMS
    ) or ("%" in raw_q)

    # 5. Strip matched company/ticker & period spans, then remove framing words to isolate metric_query
    chars = list(folded_q)
    all_spans = list(period_spans)
    if matched_company_span is not None:
        all_spans.append(matched_company_span)
    for s, e in all_spans:
        for i in range(max(0, s), min(len(chars), e)):
            chars[i] = " "
    working = "".join(chars)
    # Also remove any second occurrence of the matched ticker token if repeated
    if matched_ticker:
        working = re.sub(r"\b" + re.escape(matched_ticker.lower()) + r"\b", " ", working)
    for pat in _STRUCTURAL_NOISE_PATTERNS:
        working = pat.sub(" ", working)
    metric_query = re.sub(r"[^a-z0-9\s/]", " ", working)
    metric_query = re.sub(r"\s+", " ", metric_query).strip()
    normalized_metric_query = normalize_metric_phrase(metric_query)

    return ParsedStructuredQuery(
        raw_question=raw_q,
        folded_question=folded_q,
        ticker=matched_ticker,
        company_mention=matched_company_text,
        period=period_spec,
        scope=scope,
        explicit_scope=explicit_scope,
        ambiguous_scope=ambiguous_scope,
        opening_requested=opening_requested,
        metric_query=metric_query,
        normalized_metric_query=normalized_metric_query,
        requires_deep_analysis=requires_deep_analysis,
        is_calculation_intent=is_calc,
    )


def resolve_target_document(
    service: Any,
    question: str,
    document_id: str | None = None,
) -> tuple[str | None, ParsedStructuredQuery, AskResponse | None]:
    """Auto-resolve target document_id from ticker/period/scope when document_id is omitted."""
    parsed = parse_structured_query(question, service)
    docs = _collect_indexed_documents(service)
    doc_ids = {str(d["id"]) for d in docs}

    if document_id:
        return document_id, parsed, None

    if not docs:
        return None, parsed, None

    if parsed.ticker:
        matching_docs = [
            d for d in docs if str(d.get("ticker") or "").upper() == parsed.ticker.upper()
        ]
        if not matching_docs:
            # If only 1 document exists in total and its ticker is completely unset (None),
            # only reject if it already belongs to a DIFFERENT explicit ticker!
            known_other_tickers = {
                str(d.get("ticker")).upper() for d in docs if d.get("ticker")
            }
            if known_other_tickers:
                return (
                    None,
                    parsed,
                    AskResponse(
                        answer=(
                            f"Không tìm thấy báo cáo tài chính của mã {parsed.ticker} trong cơ sở dữ liệu "
                            f"(hiện có: {', '.join(sorted(known_other_tickers))})."
                        ),
                        evidence=[],
                        mode="evidence",
                        answer_status="insufficient_evidence",
                        reason_code="company_not_found",
                    ),
                )
            if len(docs) == 1:
                return str(docs[0]["id"]), parsed, None
            return None, parsed, None

        # Filter by scope: explicit scope must match; default prefers 'consolidated' if available
        if parsed.explicit_scope:
            scoped = [d for d in matching_docs if d.get("scope") == parsed.scope]
            if scoped:
                matching_docs = scoped
        else:
            cons = [d for d in matching_docs if d.get("scope") == "consolidated"]
            if cons:
                matching_docs = cons

        # Filter/rank by requested period if present, else pick latest report of this ticker
        def _doc_sort_key(d: dict[str, Any]) -> tuple[int, str, str]:
            yr = int(d["year"]) if d.get("year") is not None else 0
            rp = str(d.get("reporting_period") or "")
            # Prefer exact period match when parsed.period is specified
            bonus = 0
            if parsed.period is not None:
                if yr == parsed.period.year:
                    bonus += 10
                folded_meta = fold(rp + " " + str(d.get("name") or ""))
                if (
                    parsed.period.kind == "half_year"
                    and any(tag in folded_meta for tag in ("6t", "h1", "ban nien", "q2", "06-30"))
                ) or (
                    parsed.period.kind == "quarter"
                    and f"q{parsed.period.quarter}" in folded_meta
                ):
                    bonus += 5
            return (bonus, f"{yr:04d}-{rp}", str(d["id"]))

        matching_docs.sort(key=_doc_sort_key, reverse=True)
        return str(matching_docs[0]["id"]), parsed, None

    if len(doc_ids) == 1:
        return next(iter(doc_ids)), parsed, None

    return None, parsed, None


_METRIC_EMBED_CACHE: dict[str, np.ndarray] = {}


def _strip_benign_suffixes(norm_text: str) -> str:
    out = norm_text
    for sfx in _BENIGN_DB_LABEL_SUFFIXES:
        out = re.sub(r"\s+" + re.escape(sfx) + r"$", "", out)
    return out.strip()


def _compute_fuzzy_metric_score(norm_query: str, norm_cand: str) -> float:
    if not norm_query or not norm_cand:
        return 0.0
    q_core = _strip_benign_suffixes(norm_query)
    c_core = _strip_benign_suffixes(norm_cand)
    if norm_query == norm_cand or q_core == c_core:
        return 1.0

    q_tokens = [t for t in q_core.split() if len(t) >= 2]
    c_tokens = [t for t in c_core.split() if len(t) >= 2]
    if not q_tokens or not c_tokens:
        return 0.0

    q_set = set(q_tokens)
    c_set = set(c_tokens)
    common = q_set & c_set
    if not common:
        return 0.0

    # Query precision: penalize extra unmatched qualifier words in user's query (e.g. "xuat khau")
    query_precision = len(common) / len(q_set)
    cand_recall = len(common) / len(c_set)
    token_f1 = (2.0 * query_precision * cand_recall) / (query_precision + cand_recall)
    char_ratio = SequenceMatcher(None, q_core, c_core).ratio()

    raw = 0.65 * token_f1 + 0.35 * char_ratio
    # Guard against partial qualifier matching ("doanh thu thuan xuat khau" != "doanh thu thuan")
    if query_precision < 1.0:
        unmatched_q = q_set - c_set
        # Allow minor non-restrictive filler words like "tong", "cong", "cac", "khoan", "thuan"
        strict_unmatched = unmatched_q - {"tong", "cong", "cac", "khoan"}
        if strict_unmatched:
            raw *= query_precision * 0.82
    return round(min(1.0, raw), 4)


def _compute_local_semantic_scores(norm_query: str, norm_candidates: list[str]) -> list[float]:
    """Compute L2-normalized word + character-subword cosine similarity across metric catalog."""
    if not norm_query or not norm_candidates:
        return [0.0 for _ in norm_candidates]
    q_core = _strip_benign_suffixes(norm_query)
    c_cores = [_strip_benign_suffixes(c) for c in norm_candidates]
    corpus = [q_core, *c_cores]

    word_vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    try:
        w_mat = word_vec.fit_transform(corpus)
        w_sims = (w_mat[1:] @ w_mat[0].T).toarray().ravel()
    except ValueError:
        w_sims = np.zeros(len(norm_candidates), dtype=np.float64)
    try:
        c_mat = char_vec.fit_transform(corpus)
        c_sims = (c_mat[1:] @ c_mat[0].T).toarray().ravel()
    except ValueError:
        c_sims = np.zeros(len(norm_candidates), dtype=np.float64)

    blended = 0.65 * w_sims + 0.35 * c_sims
    return [float(max(0.0, min(1.0, s))) for s in blended.tolist()]


def _compute_dense_semantic_scores(
    query_text: str,
    candidate_texts: list[str],
    embed_fn: Callable[[list[str]], list[list[float]]],
) -> list[float] | None:
    """Compute cosine similarity using dense embedding vectors when an embedding provider is active."""
    missing = [t for t in [query_text, *candidate_texts] if t not in _METRIC_EMBED_CACHE]
    if missing:
        unique_missing = list(dict.fromkeys(missing))
        try:
            vecs = embed_fn(unique_missing)
            if len(vecs) != len(unique_missing):
                return None
            for txt, vec in zip(unique_missing, vecs, strict=True):
                arr = np.asarray(vec, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    _METRIC_EMBED_CACHE[txt] = arr / norm
        except (RuntimeError, ValueError, TypeError, OSError) as exc:
            logger.debug("Dense metric embedding unavailable, using local semantic space: %s", exc)
            return None

    q_vec = _METRIC_EMBED_CACHE.get(query_text)
    if q_vec is None:
        return None
    scores: list[float] = []
    for cand in candidate_texts:
        c_vec = _METRIC_EMBED_CACHE.get(cand)
        if c_vec is None or c_vec.shape != q_vec.shape:
            return None
        scores.append(float(max(0.0, min(1.0, float(np.dot(q_vec, c_vec))))))
    return scores


def build_metric_catalog(
    service: Any,
    document_id: str | None = None,
    *,
    ticker: str | None = None,
) -> tuple[list[MetricCandidate], str]:
    """Assemble candidate BCTC metrics from PostgreSQL/Neo4j facts + TT200/TT99 standard catalogs."""
    db_rows: list[dict[str, Any]] = []
    store = getattr(service, "store", None)
    if store is not None and hasattr(store, "list_distinct_metrics"):
        try:
            db_rows.extend(store.list_distinct_metrics(document_id, ticker=ticker))
        except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            logger.debug("store.list_distinct_metrics fallback: %s", exc)

    graph = getattr(service, "graph", None)
    if not db_rows and graph is not None:
        if hasattr(graph, "list_distinct_metrics"):
            try:
                db_rows.extend(graph.list_distinct_metrics(document_id, ticker=ticker))
            except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
                logger.debug("graph.list_distinct_metrics fallback: %s", exc)
        elif document_id and hasattr(graph, "get_facts"):
            for f in graph.get_facts(document_id):
                db_rows.append(
                    {
                        "statement": f.statement,
                        "metric_code": f.metric_code,
                        "metric": f.metric,
                        "accounting_standard": f.accounting_standard,
                        "scope": f.scope,
                    }
                )

    doc_std = "unknown"
    if document_id and graph is not None and hasattr(graph, "get_report"):
        rep = graph.get_report(document_id) or {}
        doc_std = rep.get("accounting_standard") or "unknown"
    if doc_std not in {"tt99", "tt200"}:
        stds = {r.get("accounting_standard") for r in db_rows if r.get("accounting_standard") in {"tt99", "tt200"}}
        if len(stds) == 1:
            doc_std = next(iter(stds))
        elif document_id and graph is not None and hasattr(graph, "get_facts"):
            doc_std = infer_standard_from_facts(graph.get_facts(document_id)) or "tt99"
        else:
            doc_std = "tt99"

    candidates: list[MetricCandidate] = []
    seen_keys: set[tuple[str, str | None, str]] = set()
    db_coded_pairs: set[tuple[str, str]] = set()

    for row in db_rows:
        stmt = str(row.get("statement") or "")
        if stmt not in {"balance", "income", "cashflow"}:
            continue
        code = str(row["metric_code"]) if row.get("metric_code") is not None else None
        name = str(row.get("metric") or "").strip()
        if not name:
            continue
        norm = normalize_metric_phrase(name)
        if not norm:
            continue
        key = (stmt, code, norm)
        if key not in seen_keys:
            seen_keys.add(key)
            if code is not None:
                db_coded_pairs.add((stmt, code))
            candidates.append(
                MetricCandidate(
                    statement=stmt,
                    metric_code=code,
                    metric_name=name,
                    normalized_name=norm,
                    accounting_standard=str(row.get("accounting_standard") or doc_std),
                    in_db=True,
                )
            )

    # Add official TT99 / TT200 canonical labels mapped to doc_std so standard aliases always link
    std_dict = metrics_for_standard(doc_std)
    for stmt, code_map in std_dict.items():
        for code, official_name in code_map.items():
            norm = normalize_metric_phrase(official_name)
            key = (stmt, str(code), norm)
            if key not in seen_keys:
                seen_keys.add(key)
                candidates.append(
                    MetricCandidate(
                        statement=stmt,
                        metric_code=str(code),
                        metric_name=official_name,
                        normalized_name=norm,
                        accounting_standard=doc_std,
                        in_db=(stmt, str(code)) in db_coded_pairs,
                    )
                )
    # Ensure both TT99 & TT200 display phrasings map cleanly to the active document's code
    other_std = "tt200" if doc_std == "tt99" else "tt99"
    other_dict = METRICS_TT200 if other_std == "tt200" else METRICS_TT99
    for stmt, code_map in other_dict.items():
        for other_code, official_name in code_map.items():
            mapped = resolve_code_for_standard(
                stmt, str(other_code), doc_std, source_standard=other_std
            )
            if not mapped:
                continue
            tgt_stmt, tgt_code = mapped
            norm = normalize_metric_phrase(official_name)
            key = (tgt_stmt, str(tgt_code), norm)
            if key not in seen_keys:
                seen_keys.add(key)
                candidates.append(
                    MetricCandidate(
                        statement=tgt_stmt,
                        metric_code=str(tgt_code),
                        metric_name=official_name,
                        normalized_name=norm,
                        accounting_standard=doc_std,
                        in_db=(tgt_stmt, str(tgt_code)) in db_coded_pairs,
                    )
                )

    return candidates, doc_std


def link_metric(
    metric_query: str,
    candidates: list[MetricCandidate],
    *,
    threshold: float = DEFAULT_METRIC_LINK_THRESHOLD,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[LinkedMetricMatch]:
    """Link a user metric phrase to BCTC metric codes using Exact/Fuzzy + Semantic Similarity."""
    norm_q = normalize_metric_phrase(metric_query)
    if not norm_q or not candidates:
        return []
    # Reject multi-metric conjunctions like "doanh thu thuan va co tuc" or "tong tai san va no phai tra"
    # when "va" is not part of a single known metric name like "tien va cac khoan tuong duong tien".
    q_core = _strip_benign_suffixes(norm_q)
    q_tokens = set(q_core.split())

    norm_cands = [c.normalized_name for c in candidates]
    local_sem = _compute_local_semantic_scores(norm_q, norm_cands)
    dense_sem = (
        _compute_dense_semantic_scores(norm_q, norm_cands, embed_fn)
        if embed_fn is not None
        else None
    )

    matches: list[LinkedMetricMatch] = []
    for idx, cand in enumerate(candidates):
        f_score = _compute_fuzzy_metric_score(norm_q, cand.normalized_name)
        local_s = local_sem[idx]

        # Apply query-qualifier coverage guard to lexical TF-IDF similarity so extra unknown
        # modifiers ("doanh thu thuan xuat khau", "doanh thu thuan va co tuc") cannot exceed threshold.
        c_core = _strip_benign_suffixes(cand.normalized_name)
        c_tokens = set(c_core.split())
        unmatched = (q_tokens - c_tokens) - {"tong", "cong", "cac", "khoan"}
        if unmatched and f_score < 1.0:
            coverage = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            local_s *= coverage * 0.80

        dense_s = dense_sem[idx] if dense_sem is not None else 0.0
        # Guard dense embedding against strict superstring qualifier narrowing (e.g. query adds "xuat khau" on top of exact metric)
        if dense_s > 0.0 and c_tokens and c_tokens < q_tokens and unmatched:
            dense_s *= (len(c_tokens) / len(q_tokens)) * 0.85

        sem_score = max(local_s, dense_s)
        combined = max(f_score, dense_s, 0.45 * f_score + 0.55 * sem_score)
        if f_score >= 0.99:
            combined = 1.0
        elif cand.in_db and combined >= threshold:
            # Slight tie-breaker preference (+0.01) for metrics physically present in this report's DB
            combined = min(1.0, combined + 0.01)

        if combined >= threshold:
            matches.append(
                LinkedMetricMatch(
                    candidate=cand,
                    score=round(combined, 4),
                    fuzzy_score=round(f_score, 4),
                    semantic_score=round(sem_score, 4),
                )
            )

    # Deduplicate by (statement, metric_code or normalized_name) keeping highest score
    best_by_code: dict[tuple[str, str], LinkedMetricMatch] = {}
    for m in matches:
        code_key = (m.candidate.statement, m.candidate.metric_code or m.candidate.normalized_name)
        prev = best_by_code.get(code_key)
        if prev is None or (m.score, m.candidate.in_db) > (prev.score, prev.candidate.in_db):
            best_by_code[code_key] = m

    ranked = sorted(
        best_by_code.values(),
        key=lambda item: (item.score, item.candidate.in_db, len(item.candidate.normalized_name)),
        reverse=True,
    )
    return ranked


def _fetch_facts_for_candidate(
    service: Any,
    document_id: str,
    cand: MetricCandidate,
    *,
    doc_std: str,
) -> list[FinancialFact]:
    """Query PostgreSQL/SQLite first, then Neo4j/NetworkX for the linked metric."""
    facts_by_id: dict[str, FinancialFact] = {}
    store = getattr(service, "store", None)
    graph = getattr(service, "graph", None)

    def _collect_code(stmt: str, code: str | None) -> None:
        if code is not None and store is not None and hasattr(store, "query_structured_facts"):
            try:
                for f in store.query_structured_facts(
                    document_id, statement=stmt, metric_code=code
                ):
                    facts_by_id[f.id] = f
            except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
                logger.debug("store.query_structured_facts fallback: %s", exc)
        if not facts_by_id and graph is not None:
            if code is not None and hasattr(graph, "query_structured_facts"):
                try:
                    for f in graph.query_structured_facts(
                        document_id, statement=stmt, metric_code=code
                    ):
                        facts_by_id[f.id] = f
                except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
                    logger.debug("graph.query_structured_facts fallback: %s", exc)
            elif hasattr(graph, "get_facts"):
                for f in graph.get_facts(document_id):
                    if f.statement == stmt and (code is None or str(f.metric_code) == str(code)):
                        facts_by_id[f.id] = f

    _collect_code(cand.statement, cand.metric_code)

    # Total assets fallback across TT99 (280) / TT200 (270) / Total Resources (440)
    if not facts_by_id and cand.statement == "balance" and cand.metric_code in {"280", "270"}:
        alt_code = "270" if cand.metric_code == "280" else "280"
        _collect_code("balance", alt_code)
        # Guard: in TT99, 270 is "Tài sản dài hạn khác", so only accept 270 if its name says "tổng"
        if alt_code == "270" and doc_std == "tt99":
            facts_by_id = {
                fid: f
                for fid, f in facts_by_id.items()
                if any(tok in fold(f.metric) for tok in ("tong", "total"))
            }

    # Uncoded structured table/chart fact fallback by normalized metric name
    if not facts_by_id and cand.metric_code is None and graph is not None and hasattr(graph, "get_facts"):
        for f in graph.get_facts(document_id):
            if normalize_metric_phrase(f.metric) == cand.normalized_name:
                facts_by_id[f.id] = f

    return list(facts_by_id.values())


def _select_primary_and_comparative_fact(
    facts: list[FinancialFact],
    parsed: ParsedStructuredQuery,
) -> tuple[FinancialFact | None, FinancialFact | None, AskResponse | None]:
    """Select the target (closing/requested) fact and its opening/prior comparative fact."""
    from .answers import clarification

    if not facts:
        return None, None, None

    # 1. Scope filtering (default = consolidated if present, else single available scope)
    available_scopes = {f.scope for f in facts if f.scope in {"consolidated", "separate"}}
    if parsed.explicit_scope:
        scoped = [f for f in facts if f.scope == parsed.scope]
        if not scoped:
            actual_scope = next(iter(available_scopes), facts[0].scope)
            return (
                None,
                None,
                AskResponse(
                    answer=f"Phạm vi câu hỏi không khớp báo cáo đã chọn. Đây là báo cáo {actual_scope}.",
                    evidence=[],
                    mode="evidence",
                ),
            )
        pool = scoped
    elif "consolidated" in available_scopes:
        pool = [f for f in facts if f.scope == "consolidated"]
    else:
        pool = list(facts)

    if any(not f.period_label or f.period is None for f in pool):
        return (
            None,
            None,
            AskResponse(
                answer="Dữ kiện chỉ tiêu thiếu kỳ; chưa thể chọn kỳ mới nhất hoặc kỳ được hỏi.",
                evidence=[],
                mode="evidence",
                reason_code="incomplete_metadata",
            ),
        )

    # Sort descending by period_label so index 0 is newest closing period
    pool_sorted = sorted(pool, key=lambda f: f.period_label or "", reverse=True)
    is_instant = all(f.period_kind == "instant" for f in pool_sorted)

    # 2. Period matching
    matched: list[FinancialFact] = []
    if parsed.period is None:
        if parsed.opening_requested:
            if not is_instant:
                return (
                    None,
                    None,
                    AskResponse(
                        answer="Chỉ tiêu này là số phát sinh trong kỳ, không phải số dư đầu kỳ.",
                        evidence=[],
                        mode="evidence",
                    ),
                )
            matched = [pool_sorted[-1]]
        else:
            matched = [pool_sorted[0]]
    else:
        p = parsed.period
        if p.kind == "date":
            if not is_instant:
                return (
                    None,
                    None,
                    clarification(
                        "Chỉ tiêu phát sinh cần kỳ báo cáo, không phải một ngày. Hãy ghi rõ quý hoặc kỳ.",
                        "period_not_date",
                    ),
                )
            matched = [f for f in pool_sorted if f.period_label in p.instant_end_labels]
        elif p.kind in {"half_year", "nine_months", "quarter"}:
            if is_instant:
                target_dates = p.instant_start_labels if parsed.opening_requested else p.instant_end_labels
                matched = [f for f in pool_sorted if f.period_label in target_dates]
                if not matched and not parsed.opening_requested:
                    # Fallback if instant balance sheet was tagged with same year and non-Jan-01 date
                    yr_facts = [
                        f
                        for f in pool_sorted
                        if f.period == p.year and not (f.period_label or "").endswith("-01-01")
                    ]
                    if len(yr_facts) == 1:
                        matched = yr_facts
            else:
                matched = [f for f in pool_sorted if f.period_label in p.flow_labels]
        elif p.kind == "year":
            if not is_instant and any(f.period_kind == "quarter" for f in pool_sorted) and not any(
                f.period_kind == "year" for f in pool_sorted
            ):
                return (
                    None,
                    None,
                    clarification(
                        "Báo cáo chỉ có số phát sinh theo quý, không phải cả năm. "
                        "Hãy ghi rõ quý cần hỏi; không dùng số một quý thay cho số cả năm.",
                        "quarter_required",
                    ),
                )
            if parsed.opening_requested and is_instant:
                matched = [f for f in pool_sorted if f.period_label in p.instant_start_labels]
            elif is_instant:
                matched = [
                    f
                    for f in pool_sorted
                    if f.period == p.year and not (f.period_label or "").endswith("-01-01")
                ]
            else:
                matched = [
                    f
                    for f in pool_sorted
                    if f.period == p.year
                    and (not p.explicit_full_year or f.period_kind == "year")
                ]

    if not matched:
        return (
            None,
            None,
            AskResponse(
                answer="Không tìm thấy chỉ tiêu đúng kỳ được yêu cầu trong báo cáo này.",
                evidence=[],
                mode="evidence",
            ),
        )

    # Check duplicate conflict on the target period_label
    target_lbl = matched[0].period_label
    same_lbl = [f for f in matched if f.period_label == target_lbl]
    if len(same_lbl) > 1:
        distinct_vals = {round(float(f.value), 4) for f in same_lbl}
        if len(distinct_vals) > 1:
            return (
                None,
                None,
                AskResponse(
                    answer="Có nhiều số liệu cùng chỉ tiêu và kỳ; cần đối chiếu trước khi trả lời.",
                    evidence=[],
                    mode="evidence",
                ),
            )
    primary = same_lbl[0]

    # 3. Find opening / prior comparative fact in the same report for quick comparison
    comparative: FinancialFact | None = None
    older_candidates = [
        f
        for f in pool_sorted
        if f.id != primary.id
        and (f.period_label or "") < (primary.period_label or "")
        and f.quality != "needs_review"
        and f.unit
        and primary.unit
        and (f.unit == primary.unit or (_unit_scale(f.unit) is not None and _unit_scale(primary.unit) is not None))
    ]
    if older_candidates:
        if is_instant:
            # Prefer opening of same fiscal year (YYYY-01-01 or (YYYY-1)-12-31), else nearest older date
            py = primary.period or 0
            preferred = [
                f
                for f in older_candidates
                if f.period_label in {f"{py:04d}-01-01", f"{py - 1:04d}-12-31"}
            ]
            comparative = preferred[0] if preferred else older_candidates[0]
        else:
            same_kind = [f for f in older_candidates if f.period_kind == primary.period_kind]
            comparative = same_kind[0] if same_kind else None

    return primary, comparative, None


def _format_quick_comparison(
    primary: FinancialFact,
    comparative: FinancialFact,
    citation_tag: str,
) -> str | None:
    """Render concise closing-vs-opening / current-vs-prior comparison line using Decimal."""
    from .answers import decimal_vi, number

    try:
        raw_curr = Decimal(str(primary.value))
        raw_prev = Decimal(str(comparative.value))
        if not raw_curr.is_finite() or not raw_prev.is_finite():
            return None
    except (ArithmeticError, ValueError, TypeError):
        return None

    s_curr = _unit_scale(primary.unit) or Decimal(1)
    s_prev = _unit_scale(comparative.unit) or Decimal(1)
    if primary.unit == comparative.unit:
        delta_in_primary = raw_curr - raw_prev
    elif _unit_scale(primary.unit) is not None and _unit_scale(comparative.unit) is not None:
        delta_in_primary = (raw_curr * s_curr - raw_prev * s_prev) / s_curr
    else:
        return None

    comp_role = "đầu kỳ" if primary.period_kind == "instant" else "kỳ so sánh"
    sign_prefix = "+" if delta_in_primary > 0 else ""
    trend_word = "tăng" if delta_in_primary > 0 else ("giảm" if delta_in_primary < 0 else "không đổi")
    delta_str = f"{sign_prefix}{number(delta_in_primary)} {primary.unit}"

    pct_part = ""
    base_scaled = raw_prev * s_prev
    curr_scaled = raw_curr * s_curr
    if base_scaled > 0:
        pct = ((curr_scaled - base_scaled) / base_scaled) * Decimal(100)
        pct_sign = "+" if pct > 0 else ""
        pct_part = f", {pct_sign}{decimal_vi(pct)}%"
    elif base_scaled < 0 and curr_scaled != base_scaled:
        pct_abs = ((curr_scaled - base_scaled) / abs(base_scaled)) * Decimal(100)
        pct_sign = "+" if pct_abs > 0 else ""
        pct_part = f", {pct_sign}{decimal_vi(pct_abs)}% theo |nền âm|"

    if delta_in_primary == 0:
        change_clause = "không thay đổi"
    else:
        change_clause = f"{trend_word} {delta_str}{pct_part}"

    return (
        f"So sánh nhanh với {comp_role} ({comparative.period_label}): "
        f"{number(comparative.value)} {comparative.unit} -> {change_clause} {citation_tag}."
    )


def structured_metric_linking_answer(
    service: Any,
    question: str,
    document_id: str | None,
    *,
    parsed_query: ParsedStructuredQuery | None = None,
    threshold: float = DEFAULT_METRIC_LINK_THRESHOLD,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> AskResponse | None:
    """Structured-First Pipeline: link query metric -> query Postgres/Neo4j facts -> return immediate answer."""
    from .answers import clarification, decimal_vi, matches_numeric_source, number

    if not document_id:
        return None
    parsed = parsed_query or parse_structured_query(question, service)
    if parsed.requires_deep_analysis or parsed.is_calculation_intent:
        return None
    if parsed.ambiguous_scope:
        return clarification(
            "Hãy chọn một phạm vi: báo cáo riêng hoặc hợp nhất.",
            "multiple_scopes",
        )
    if not parsed.normalized_metric_query:
        return None
    # Multi-metric queries ("tổng tài sản và nợ phải trả") stay with multi-factual or PoT
    if re.search(r"\bva\b", parsed.normalized_metric_query) and (
        "tien va cac khoan tuong duong tien" not in parsed.normalized_metric_query
        and "ban hang va cung cap dich vu" not in parsed.normalized_metric_query
    ):
        return None

    # Optional dense embedding callback when Colab embeddings are already cached/enabled
    active_embed_fn = embed_fn
    settings = getattr(service, "settings", None)
    if (
        active_embed_fn is None
        and settings is not None
        and getattr(settings, "colab_embeddings_enabled", False)
        and getattr(settings, "colab_gpu_url", None)
    ):
        from .colab_client import embed_texts

        def _remote_embed(texts: list[str]) -> list[list[float]]:
            return embed_texts(settings, texts)

        active_embed_fn = _remote_embed

    candidates, doc_std = build_metric_catalog(service, document_id, ticker=parsed.ticker)
    linked = link_metric(
        parsed.metric_query,
        candidates,
        threshold=threshold,
        embed_fn=active_embed_fn,
    )
    if not linked:
        return None

    top_match = linked[0]
    # Check ambiguity between two distinct high-confidence DB metrics with nearly identical scores
    if len(linked) > 1:
        second = linked[1]
        if (
            second.candidate.in_db
            and top_match.candidate.in_db
            and (second.candidate.statement, second.candidate.metric_code)
            != (top_match.candidate.statement, top_match.candidate.metric_code)
            and top_match.score < 0.98
            and (top_match.score - second.score) < 0.04
        ):
            return clarification(
                f"Câu hỏi có thể khớp nhiều chỉ tiêu ('{top_match.candidate.metric_name}' hoặc "
                f"'{second.candidate.metric_name}'); hãy nêu rõ tên hoặc mã chỉ tiêu.",
                "ambiguous_metric_link",
            )

    facts = _fetch_facts_for_candidate(service, document_id, top_match.candidate, doc_std=doc_std)
    if not facts:
        return None

    primary, comparative, early_resp = _select_primary_and_comparative_fact(facts, parsed)
    if early_resp is not None:
        return early_resp
    if primary is None:
        return None

    chunks = getattr(getattr(service, "retriever", None), "chunks", None) or []
    chunk_map = {c.id: c for c in chunks}
    primary_chunk = chunk_map.get(primary.chunk_id)
    if (
        primary_chunk is None
        or primary_chunk.document_id != document_id
        or primary_chunk.page != primary.page
        or primary_chunk.source != primary.source
    ):
        return AskResponse(
            answer="Không đối chiếu được dữ kiện với chunk nguồn. Cần nạp lại báo cáo.",
            evidence=[],
            mode="evidence",
            answer_status="insufficient_evidence",
            reason_code="invalid_provenance",
        )

    primary_ev = Evidence(
        chunk_id=primary_chunk.id,
        source=primary_chunk.source,
        page=primary_chunk.page,
        text=primary_chunk.text,
        score=1.0,
        graph_facts=[primary],
        document_id=document_id,
        source_url=f"/documents/{document_id}/file#page={primary_chunk.page}",
        bbox=primary.bbox or primary_chunk.bbox,
        extraction_method=primary.extraction_method or primary_chunk.extraction_method,
    )
    if not matches_numeric_source(primary, primary_chunk):
        return AskResponse(
            answer=(
                "Giá trị không khớp chuỗi số trong bằng chứng đã lưu. "
                "Cần đối chiếu và nạp lại tài liệu trước khi trả lời."
            ),
            evidence=[primary_ev],
            mode="evidence",
            answer_status="insufficient_evidence",
            reason_code="source_value_mismatch",
        )

    warnings = ["Kiểm tra khớp công thức không thay thế xác minh trang gốc."]
    if primary_ev.extraction_method == "ocr":
        warnings.append("Số liệu được nhận dạng bằng OCR, có thể đọc sai chữ hoặc số.")
    if parsed.period is None and not parsed.opening_requested:
        warnings.append("Chưa chỉ định kỳ cụ thể: dùng kỳ mới nhất phù hợp trong báo cáo.")

    if (
        not primary.unit
        or primary.scope not in {"separate", "consolidated"}
        or not primary.period_label
        or primary.period is None
        or primary.period_kind not in {"instant", "quarter", "half_year", "nine_months", "year"}
        or not math.isfinite(primary.value)
        or not Decimal(str(primary.value)).is_finite()
    ):
        return AskResponse(
            answer="Dữ kiện thiếu đơn vị, kỳ hoặc phạm vi đã xác định; chưa đủ điều kiện trả số.",
            evidence=[primary_ev],
            mode="evidence",
            answer_status="insufficient_evidence",
            reason_code="incomplete_metadata",
            warnings=warnings,
        )
    if primary.quality == "needs_review":
        return AskResponse(
            answer="Số liệu không khớp kiểm tra kế toán. Cần đối chiếu nguồn trước khi kết luận.",
            evidence=[primary_ev],
            mode="evidence",
            answer_status="insufficient_evidence",
            reason_code="fact_validation_failed",
            warnings=warnings,
        )

    evidence_list: list[Evidence] = [primary_ev]
    comp_line: str | None = None
    if comparative is not None:
        comp_chunk = chunk_map.get(comparative.chunk_id)
        if (
            comp_chunk is not None
            and comp_chunk.document_id == document_id
            and comp_chunk.page == comparative.page
            and comp_chunk.source == comparative.source
            and matches_numeric_source(comparative, comp_chunk)
        ):
            if comp_chunk.id == primary_chunk.id:
                primary_ev.graph_facts.append(comparative)
                comp_line = _format_quick_comparison(primary, comparative, "[1]")
            else:
                evidence_list.append(
                    Evidence(
                        chunk_id=comp_chunk.id,
                        source=comp_chunk.source,
                        page=comp_chunk.page,
                        text=comp_chunk.text,
                        score=0.95,
                        graph_facts=[comparative],
                        document_id=document_id,
                        source_url=f"/documents/{document_id}/file#page={comp_chunk.page}",
                        bbox=comparative.bbox or comp_chunk.bbox,
                        extraction_method=comparative.extraction_method or comp_chunk.extraction_method,
                    )
                )
                comp_line = _format_quick_comparison(primary, comparative, "[1] [2]")

    scope_vi = "riêng" if primary.scope == "separate" else "hợp nhất"
    ticker_label = primary.ticker or parsed.ticker
    company_part = f" của {ticker_label}" if ticker_label else ""
    code_part = f" (mã {primary.metric_code})" if primary.metric_code else ""
    converted = (
        f" (≈ {decimal_vi(Decimal(str(primary.value)) / Decimal(10**9), 3)} tỷ đồng)"
        if primary.unit in {"VND", "đồng"} and abs(Decimal(str(primary.value))) >= Decimal(10**6)
        else ""
    )

    lines = [
        (
            f"{primary.metric}{code_part}{company_part} — kỳ {primary.period_label} "
            f"(báo cáo {scope_vi}): {number(primary.value)} {primary.unit}{converted} [1]. "
            f"Trang PDF {primary.page}."
        )
    ]
    if comp_line:
        lines.append(comp_line)

    return AskResponse(
        answer="\n".join(lines),
        evidence=evidence_list,
        mode="structured",
        warnings=warnings,
        answer_status="answered",
        reason_code="structured_metric_linked",
        steps=[
            f"Phân tích truy vấn có cấu trúc: ticker={ticker_label or '-'}, kỳ={primary.period_label}, phạm vi={primary.scope}.",
            (
                f"Metric Linking khớp '{primary.metric}' ({primary.statement}"
                + (f", mã {primary.metric_code}" if primary.metric_code else "")
                + f", confidence={top_match.score:.2f})."
            ),
            "Truy vấn trực tiếp bảng dữ kiện có cấu trúc kèm số đối chiếu đầu kỳ/cuối kỳ và tọa độ bbox.",
        ],
    )
