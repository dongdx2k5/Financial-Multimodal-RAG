"""Conservative spatial extraction of Vietnamese coded financial statements.

No issuer-specific values. Every accepted value retains its row and PDF coordinates.
"""

import re
from calendar import monthrange
from collections.abc import Sequence
from datetime import date
from typing import Any, Literal

from .ingestion import _stable_id
from .models import Chunk, Document, PageContent
from .text_utils import fold, parse_localized_number

METRICS_TT99 = {
    "income": {
        "01": "Doanh thu bán hàng và cung cấp dịch vụ",
        "02": "Các khoản giảm trừ doanh thu",
        "10": "Doanh thu thuần",
        "11": "Giá vốn hàng bán",
        "20": "Lợi nhuận gộp",
        "21": "Lãi/lỗ của hoạt động bán, thanh lý bất động sản đầu tư",
        "22": "Doanh thu hoạt động tài chính",
        "23": "Chi phí tài chính",
        "24": "Chi phí lãi vay",
        "25": "Chi phí bán hàng",
        "26": "Chi phí quản lý doanh nghiệp",
        "27": "Phần lãi hoặc lỗ trong công ty liên doanh, liên kết",
        "30": "Lợi nhuận thuần từ hoạt động kinh doanh",
        "31": "Thu nhập khác",
        "32": "Chi phí khác",
        "40": "Lợi nhuận khác",
        "50": "Lợi nhuận trước thuế",
        "51": "Thuế TNDN hiện hành",
        "52": "Thuế TNDN hoãn lại",
        "60": "Lợi nhuận sau thuế",
    },
    "balance": {
        "100": "Tài sản ngắn hạn",
        "110": "Tiền và các khoản tương đương tiền",
        "120": "Đầu tư tài chính ngắn hạn",
        "130": "Phải thu ngắn hạn",
        "140": "Hàng tồn kho",
        "160": "Tài sản ngắn hạn khác",
        "200": "Tài sản dài hạn",
        "210": "Phải thu dài hạn",
        "220": "Tài sản cố định",
        "240": "Bất động sản đầu tư",
        "250": "Tài sản dở dang dài hạn",
        "260": "Đầu tư tài chính dài hạn",
        "270": "Tài sản dài hạn khác",
        "280": "Tổng tài sản",
        "300": "Nợ phải trả",
        "310": "Nợ ngắn hạn",
        "330": "Nợ dài hạn",
        "400": "Vốn chủ sở hữu",
        "440": "Tổng nguồn vốn",
    },
    "cashflow": {
        "20": "Lưu chuyển tiền thuần từ hoạt động kinh doanh",
        "30": "Lưu chuyển tiền thuần từ hoạt động đầu tư",
        "40": "Lưu chuyển tiền thuần từ hoạt động tài chính",
        "50": "Lưu chuyển tiền thuần trong kỳ",
        "60": "Tiền đầu kỳ",
        "61": "Ảnh hưởng thay đổi tỷ giá đối với tiền",
        "70": "Tiền cuối kỳ",
    },
}

METRICS_TT200 = {
    "income": {
        "01": "Doanh thu bán hàng và cung cấp dịch vụ",
        "02": "Các khoản giảm trừ doanh thu",
        "10": "Doanh thu thuần",
        "11": "Giá vốn hàng bán",
        "20": "Lợi nhuận gộp",
        "21": "Doanh thu hoạt động tài chính",
        "22": "Chi phí tài chính",
        "23": "Chi phí lãi vay",
        "24": "Phần lãi hoặc lỗ trong công ty liên doanh, liên kết",
        "25": "Chi phí bán hàng",
        "26": "Chi phí quản lý doanh nghiệp",
        "30": "Lợi nhuận thuần từ hoạt động kinh doanh",
        "31": "Thu nhập khác",
        "32": "Chi phí khác",
        "40": "Lợi nhuận khác",
        "50": "Lợi nhuận trước thuế",
        "51": "Thuế TNDN hiện hành",
        "52": "Thuế TNDN hoãn lại",
        "60": "Lợi nhuận sau thuế",
    },
    "balance": {
        "100": "Tài sản ngắn hạn",
        "110": "Tiền và các khoản tương đương tiền",
        "120": "Đầu tư tài chính ngắn hạn",
        "130": "Phải thu ngắn hạn",
        "140": "Hàng tồn kho",
        "150": "Tài sản ngắn hạn khác",
        "200": "Tài sản dài hạn",
        "210": "Phải thu dài hạn",
        "220": "Tài sản cố định",
        "230": "Bất động sản đầu tư",
        "240": "Tài sản dở dang dài hạn",
        "250": "Đầu tư tài chính dài hạn",
        "260": "Tài sản dài hạn khác",
        "270": "Tổng tài sản",
        "300": "Nợ phải trả",
        "310": "Nợ ngắn hạn",
        "330": "Nợ dài hạn",
        "400": "Vốn chủ sở hữu",
        "440": "Tổng nguồn vốn",
    },
    "cashflow": dict(METRICS_TT99["cashflow"]),
}

METRICS = METRICS_TT99

CANONICAL_CODES: dict[str, dict[str, tuple[str, str]]] = {
    "total_assets": {"tt99": ("balance", "280"), "tt200": ("balance", "270")},
    "other_current_assets": {"tt99": ("balance", "160"), "tt200": ("balance", "150")},
    "investment_properties": {"tt99": ("balance", "240"), "tt200": ("balance", "230")},
    "long_term_wip": {"tt99": ("balance", "250"), "tt200": ("balance", "240")},
    "long_term_financial_investments": {"tt99": ("balance", "260"), "tt200": ("balance", "250")},
    "other_non_current_assets": {"tt99": ("balance", "270"), "tt200": ("balance", "260")},
    "investment_property_disposal": {"tt99": ("income", "21")},
    "financial_income": {"tt99": ("income", "22"), "tt200": ("income", "21")},
    "financial_expenses": {"tt99": ("income", "23"), "tt200": ("income", "22")},
    "interest_expenses": {"tt99": ("income", "24"), "tt200": ("income", "23")},
    "jv_associate_profit": {"tt99": ("income", "27"), "tt200": ("income", "24")},
}

_CANONICAL_BY_STD_CODE: dict[str, dict[tuple[str, str], str]] = {
    std: {pair: key for key, std_map in CANONICAL_CODES.items() if (pair := std_map.get(std))}
    for std in ("tt99", "tt200")
}

_CANONICAL_METRIC_NAME_ALIASES: dict[str, str] = {
    "tong tai san": "total_assets",
    "tong cong tai san": "total_assets",
    "total assets": "total_assets",
    "total resources": "total_assets",
    "tai san ngan han khac": "other_current_assets",
    "bat dong san dau tu": "investment_properties",
    "tai san do dang dai han": "long_term_wip",
    "dau tu tai chinh dai han": "long_term_financial_investments",
    "tai san dai han khac": "other_non_current_assets",
    "doanh thu hoat dong tai chinh": "financial_income",
    "doanh thu tai chinh": "financial_income",
    "financial income": "financial_income",
    "chi phi tai chinh": "financial_expenses",
    "financial expenses": "financial_expenses",
    "chi phi lai vay": "interest_expenses",
    "interest expenses": "interest_expenses",
    "phan lai hoac lo trong cong ty lien doanh lien ket": "jv_associate_profit",
    "phan lai lo trong cong ty lien doanh lien ket": "jv_associate_profit",
    "cong ty lien doanh lien ket": "jv_associate_profit",
    "share of profit or loss of associates": "jv_associate_profit",
}


def metrics_for_standard(standard: str | None) -> dict[str, dict[str, str]]:
    """Return coded financial statement dictionary for TT200 or TT99 (default TT99)."""
    return METRICS_TT200 if standard == "tt200" else METRICS_TT99


def canonical_metric_key(
    statement: str | None,
    metric_code: str | None,
    accounting_standard: str | None = None,
    metric_name: str | None = None,
) -> str | None:
    """Resolve a (statement, metric_code, standard) or metric name to a canonical key."""
    if statement and metric_code:
        if accounting_standard in {"tt99", "tt200"}:
            key = _CANONICAL_BY_STD_CODE[accounting_standard].get((statement, str(metric_code)))
            if key:
                return key
        elif metric_name:
            folded_name = re.sub(r"\s+", " ", fold(metric_name)).strip()
            for alias, key in _CANONICAL_METRIC_NAME_ALIASES.items():
                if alias in folded_name:
                    return key
        # Common codes shared identically between TT99 and TT200
        if (statement, str(metric_code)) not in {
            ("balance", "150"),
            ("balance", "160"),
            ("balance", "230"),
            ("balance", "240"),
            ("balance", "250"),
            ("balance", "260"),
            ("balance", "270"),
            ("balance", "280"),
            ("income", "21"),
            ("income", "22"),
            ("income", "23"),
            ("income", "24"),
            ("income", "27"),
        }:
            return f"{statement}:{metric_code}"
        if (statement, str(metric_code)) == ("balance", "280"):
            return "total_assets"
        if (statement, str(metric_code)) == ("income", "24"):
            return "interest_expenses"
        if (statement, str(metric_code)) == ("income", "27"):
            return "jv_associate_profit"
    if metric_name:
        folded_name = re.sub(r"\s+", " ", fold(metric_name)).strip()
        for alias, key in _CANONICAL_METRIC_NAME_ALIASES.items():
            if alias in folded_name:
                return key
    return None


def resolve_code_for_standard(
    statement: str,
    metric_code: str,
    target_standard: str | None,
    *,
    source_standard: str | None = None,
    canonical_metric: str | None = None,
) -> tuple[str, str] | None:
    """Translate a canonical/source (statement, code) into the target accounting standard."""
    tgt = target_standard if target_standard in {"tt99", "tt200"} else "tt99"
    if canonical_metric and canonical_metric in CANONICAL_CODES:
        return CANONICAL_CODES[canonical_metric].get(tgt)
    src = source_standard if source_standard in {"tt99", "tt200"} else "tt99"
    src_metrics = metrics_for_standard(src)
    if metric_code not in src_metrics.get(statement, {}):
        # If code does not exist in source standard, check the other standard (e.g. TT99 canonical).
        alt = "tt99" if src == "tt200" else "tt200"
        if metric_code in metrics_for_standard(alt).get(statement, {}):
            src = alt
    canonical = _CANONICAL_BY_STD_CODE[src].get((statement, str(metric_code)))
    if canonical:
        return CANONICAL_CODES[canonical].get(tgt)
    if str(metric_code) in metrics_for_standard(tgt).get(statement, {}):
        return (statement, str(metric_code))
    return (statement, str(metric_code))


def statement_kind(text):
    header = fold(text[:550]).replace(" ", "")
    if (
        "banthuyetminh" in header
        or "thuyetminhbaocao" in header
        or "notestothefinancialstatements" in header
        or "notestofinancialstatements" in header
    ):
        return None
    if (
        ("baocaoketqua" in header and "kinhdoanh" in header)
        or "incomestatement" in header
        or "statementofincome" in header
        or "statementofprofitorloss" in header
        or "resultsofoperations" in header
    ):
        return "income"
    if (
        "baocaotinhhinh" in header
        or "bangcandoiketoan" in header
        or "balancesheet" in header
        or "statementoffinancialposition" in header
    ):
        return "balance"
    if (
        "baocaoluu" in header
        or "cashflowstatement" in header
        or "statementofcashflows" in header
    ):
        return "cashflow"
    if "b01-dn" in header or "b01a-dn" in header:
        return "balance"
    if "b02-dn" in header or "b02a-dn" in header:
        return "income"
    if "b03-dn" in header or "b03a-dn" in header:
        return "cashflow"
    return None


def spatial_lines(words):
    groups = []
    for word in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        center = (word[1] + word[3]) / 2
        if groups and abs(center - groups[-1][0]) <= 4:
            groups[-1][1].append(word)
        else:
            groups.append((center, [word]))
    return [(y, sorted(line, key=lambda w: w[0])) for y, line in groups]


_BASE_INTEGER_UNITS = {"vnd", "dong"}
_INT_DIGITS_RE = re.compile(r"^(?:\d{1,3}(?:[.,]\d{3})+|\d+)$")


def _unit_allows_decimal(unit: str | None, allow_decimal: bool | None) -> bool | None:
    if allow_decimal is not None:
        return allow_decimal
    if not unit:
        return None
    norm_unit = " ".join(fold(unit).split())
    return norm_unit not in _BASE_INTEGER_UNITS


def money(
    raw: str,
    *,
    unit: str | None = None,
    allow_decimal: bool | None = None,
) -> int | float | None:
    value = (raw or "").replace(" ", "").replace("\u00a0", "")
    if not value or value in {"-", "—", "–"}:
        return None  # A dash is not automatically equated with zero.
    if value.startswith("(") and value.endswith(")"):
        unsigned = value[1:-1]
        if not unsigned or unsigned[0] in "+-":
            return None
        negative = True
    elif "(" in value or ")" in value:
        return None
    elif value.startswith("-"):
        unsigned = value[1:]
        if not unsigned or not unsigned[0].isdigit():
            return None
        negative = True
    else:
        unsigned = value
        negative = False

    if _INT_DIGITS_RE.fullmatch(unsigned):
        integer = int(unsigned.replace(".", "").replace(",", ""))
        return -integer if negative else integer

    decimal_mode = _unit_allows_decimal(unit, allow_decimal)
    if decimal_mode is False:
        return None
    # Without an explicit scaled unit (e.g., 'triệu đồng' / 'tỷ đồng'), a bare '1.23'
    # with only a single dot and 1-2 digits is treated as a truncated VND thousands group.
    if decimal_mode is None and "." in unsigned and "," not in unsigned:
        return None

    try:
        parsed = parse_localized_number(value)
    except ValueError:
        return None
    return int(parsed) if parsed.is_integer() else parsed


def _period_span(header_text: str) -> str | None:
    folded = fold(header_text)
    compact = folded.replace(" ", "")
    if (
        "bathang" in compact
        or "threemonths" in compact
        or "3months" in compact
        or re.search(r"(?<!\d)0?3\s*(?:thang|months?)", folded)
        or re.search(r"\bq[1-4]\b", folded)
    ):
        return "quarter"
    if (
        "sauthang" in compact
        or "bannien" in compact
        or "giuaniendo" in compact
        or "sixmonths" in compact
        or "6months" in compact
        or "halfyear" in compact
        or "interim" in compact
        or re.search(r"(?<!\d)0?6\s*(?:thang|months?)", folded)
    ):
        return "half_year"
    if (
        "chinthang" in compact
        or "ninemonths" in compact
        or "9months" in compact
        or re.search(r"(?<!\d)0?9\s*(?:thang|months?)", folded)
    ):
        return "nine_months"
    if (
        any(
            token in compact
            for token in (
                "canam",
                "namtaichinh",
                "chokynam",
                "namketthuc",
                "twelvemonths",
                "12months",
                "fortheyear",
                "fiscalyear",
                "yearended",
            )
        )
        or re.search(r"(?<!\d)12\s*(?:thang|months?)", folded)
    ):
        return "year"
    for range_pat in (
        r"tu\s+ngay\s+0?1/0?1/(20\d{2})\s+den\s+ngay\s+(\d{1,2})/(\d{1,2})/(20\d{2})",
        r"tu\s+ngay\s+0?1\s+thang\s+0?1\s+nam\s+(20\d{2})\s+den\s+ngay\s+(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s+(20\d{2})",
    ):
        if m := re.search(range_pat, folded):
            start_yr, _, end_mo, end_yr = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            if start_yr == end_yr:
                if end_mo == 3:
                    return "quarter"
                if end_mo == 6:
                    return "half_year"
                if end_mo == 9:
                    return "nine_months"
                if end_mo == 12:
                    return "year"
    return None


def _format_period(dt: date, kind: str, span: str | None) -> tuple[str, str]:
    if kind == "balance":
        return dt.isoformat(), "instant"
    if span == "half_year":
        return f"{dt.year}-H{1 if dt.month <= 6 else 2}", "half_year"
    if span == "nine_months":
        return f"{dt.year}-9M", "nine_months"
    if span == "year":
        return str(dt.year), "year"
    return f"{dt.year}-Q{(dt.month - 1) // 3 + 1}", "quarter"


def _parse_dmy(day: int, month: int, year: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


_EN_MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}


def _extract_reference_date(text: str) -> date | None:
    folded = fold(text)
    month_pat = "|".join(sorted(_EN_MONTHS, key=len, reverse=True))
    for pattern in (
        r"(?:tai|ket\s+thuc|den)\s+ngay\s+(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s+(20\d{2})",
        r"(?:tai|ket\s+thuc|den)\s+ngay\s+(\d{1,2})/(\d{1,2})/(20\d{2})",
    ):
        if m := re.search(pattern, folded):
            day, month, year = map(int, m.groups())
            if dt := _parse_dmy(day, month, year):
                return dt
    if m := re.search(
        rf"(?:as\s+at|at|ended)\s+(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_pat})\s+(20\d{{2}})",
        folded,
    ):
        day = int(m.group(1))
        month = _EN_MONTHS[m.group(2)]
        year = int(m.group(3))
        if dt := _parse_dmy(day, month, year):
            return dt
    if m := re.search(
        rf"(?:as\s+at|at|ended)\s+({month_pat})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d{{2}})",
        folded,
    ):
        month = _EN_MONTHS[m.group(1)]
        day = int(m.group(2))
        year = int(m.group(3))
        if dt := _parse_dmy(day, month, year):
            return dt

    circular_markers = (
        "thong tu",
        "ban hanh",
        "bo truong",
        "bo tai chinh",
        "circular",
        "issued with",
        "minister of finance",
    )
    candidates: list[tuple[int, date, bool]] = []
    for pattern in (
        r"ngay\s+(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s+(20\d{2})",
        r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b",
    ):
        for m in re.finditer(pattern, folded):
            day, month, year = map(int, m.groups())
            dt = _parse_dmy(day, month, year)
            if not dt:
                continue
            window = folded[max(0, m.start() - 80) : m.end() + 80]
            is_circular = any(marker in window for marker in circular_markers)
            candidates.append((m.start(), dt, is_circular))
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_pat})\s+(20\d{{2}})\b", folded):
        dt = _parse_dmy(int(m.group(1)), _EN_MONTHS[m.group(2)], int(m.group(3)))
        if dt:
            window = folded[max(0, m.start() - 80) : m.end() + 80]
            candidates.append((m.start(), dt, any(marker in window for marker in circular_markers)))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    for _, dt, is_circular in candidates:
        if not is_circular:
            return dt
    return candidates[-1][1]


_NOTE_REF_RE = re.compile(r"^(?:[IVXLC]{1,4}\.\d+[a-z]?|\d+\.\d+[a-z]?)$", re.IGNORECASE)


def _extract_note_ref(words: list, code_hi: float, starts: float) -> str | None:
    for w in words:
        cx = (w[0] + w[2]) / 2
        if code_hi <= cx < starts:
            token = str(w[4]).strip().rstrip(".,;:")
            if _NOTE_REF_RE.fullmatch(token):
                return token.upper() if token[0].upper() in {"I", "V", "X", "L", "C"} else token
    return None


def _code_x_bounds(
    page: PageContent, header_y: float, starts: float
) -> tuple[float, float] | None:
    """Detect X-coordinate bounds for the 'Mã số' column from header words."""
    code_cx: float | None = None
    note_cxs: list[float] = []
    for w in page.words:
        if w[1] >= page.height * 0.30 or w[3] > header_y + 25:
            continue
        cx = (w[0] + w[2]) / 2
        if not (page.width * 0.35 < cx < starts):
            continue
        label = re.sub(r"\s+", " ", fold(str(w[4]))).strip()
        if label in {"ma", "ma so", "maso", "code", "cod"} and code_cx is None:
            code_cx = cx
        elif any(token in label for token in ("thuyet", "minh", "note")):
            note_cxs.append(cx)
    if code_cx is None:
        return None
    code_lo = max(page.width * 0.30, code_cx - page.width * 0.035)
    code_hi = min(code_cx + page.width * 0.035, starts - 4.0)
    right_notes = [cx for cx in note_cxs if cx > code_cx]
    if right_notes:
        code_hi = min(code_hi, (code_cx + min(right_notes)) / 2)
    if code_hi <= code_lo:
        return None
    return (code_lo, code_hi)


def _detect_relative_headers(page: PageContent, kind: str) -> list[tuple[list, date]]:
    ref_dt = _extract_reference_date(page.text[:650])
    if ref_dt is None:
        return []
    header_words = [
        w
        for w in page.words
        if w[0] > page.width * 0.48 and w[1] < page.height * 0.30 and str(w[4]).strip()
    ]
    if not header_words:
        return []
    merged_boxes: list[list] = []
    for _, line_words in spatial_lines(header_words):
        cur: list | None = None
        for w in line_words:
            if cur is None:
                cur = [w[0], w[1], w[2], w[3], str(w[4]).strip()]
            elif w[0] - cur[2] <= 18:
                cur[0] = min(cur[0], w[0])
                cur[1] = min(cur[1], w[1])
                cur[2] = max(cur[2], w[2])
                cur[3] = max(cur[3], w[3])
                cur[4] = f"{cur[4]} {str(w[4]).strip()}".strip()
            else:
                merged_boxes.append(cur)
                cur = [w[0], w[1], w[2], w[3], str(w[4]).strip()]
        if cur is not None:
            merged_boxes.append(cur)

    if kind == "balance":
        prev_dt = date(ref_dt.year - 1, 12, 31)
        targets = [
            (
                (
                    "so cuoi ky",
                    "cuoi ky",
                    "so cuoi nam",
                    "cuoi nam",
                    "closing balance",
                    "ending balance",
                    "end of period",
                ),
                ref_dt,
            ),
            (
                (
                    "so dau ky",
                    "dau ky",
                    "so dau nam",
                    "dau nam",
                    "opening balance",
                    "beginning balance",
                    "start of period",
                ),
                prev_dt,
            ),
        ]
    else:
        prev_year = ref_dt.year - 1
        prev_day = min(ref_dt.day, monthrange(prev_year, ref_dt.month)[1])
        prev_dt = date(prev_year, ref_dt.month, prev_day)
        targets = [
            (
                ("ky nay", "nam nay", "luy ke nam nay", "current period", "this period", "current year"),
                ref_dt,
            ),
            (
                ("ky truoc", "nam truoc", "luy ke nam truoc", "prior period", "previous period", "prior year"),
                prev_dt,
            ),
        ]

    matched: list[tuple[list, date]] = []
    for phrases, dt in targets:
        best = None
        for box in merged_boxes:
            label = re.sub(r"\s+", " ", fold(str(box[4]))).strip()
            if any(phrase in label for phrase in phrases):
                best = box
                break
        if best is None:
            return []
        matched.append((best, dt))

    matched.sort(key=lambda item: item[0][0])
    c0 = (matched[0][0][0] + matched[0][0][2]) / 2
    c1 = (matched[1][0][0] + matched[1][0][2]) / 2
    if c1 - c0 < page.width * 0.08:
        return []
    return matched


def _detect_four_column_headers(page: PageContent, kind: str) -> list[tuple[list, date, str]]:
    """Detect 4-column interim income/cashflow headers: (Quarter cur/prev, YTD cur/prev)."""
    if kind not in {"income", "cashflow"}:
        return []
    ref_dt = _extract_reference_date(page.text[:650])
    if ref_dt is None:
        return []
    header_words = [
        w
        for w in page.words
        if w[0] > page.width * 0.42 and w[1] < page.height * 0.32 and str(w[4]).strip()
    ]
    if not header_words:
        return []
    merged_boxes: list[list] = []
    for _, line_words in spatial_lines(header_words):
        cur: list | None = None
        for w in line_words:
            if cur is None:
                cur = [w[0], w[1], w[2], w[3], str(w[4]).strip()]
            elif w[0] - cur[2] <= 18:
                cur[0] = min(cur[0], w[0])
                cur[1] = min(cur[1], w[1])
                cur[2] = max(cur[2], w[2])
                cur[3] = max(cur[3], w[3])
                cur[4] = f"{cur[4]} {str(w[4]).strip()}".strip()
            else:
                merged_boxes.append(cur)
                cur = [w[0], w[1], w[2], w[3], str(w[4]).strip()]
        if cur is not None:
            merged_boxes.append(cur)

    folded_header = re.sub(
        r"\s+", " ", fold(" ".join(str(b[4]) for b in merged_boxes))
    ).strip()
    has_quarter_group = bool(re.search(r"quy\s*(?:iv|iii|ii|i|[1-4])", folded_header))
    has_ytd_group = "luy ke" in folded_header or "dau nam" in folded_header
    if not (has_quarter_group and has_ytd_group):
        return []

    cur_boxes: list[tuple[str, list]] = []
    prev_boxes: list[tuple[str, list]] = []
    for box in merged_boxes:
        label = re.sub(r"\s+", " ", fold(str(box[4]))).strip()
        if any(p in label for p in ("nam nay", "ky nay")):
            cur_boxes.append(("cur", box))
        elif any(p in label for p in ("nam truoc", "ky truoc")):
            prev_boxes.append(("prev", box))

    if len(cur_boxes) != 2 or len(prev_boxes) != 2:
        return []

    combined = sorted(cur_boxes + prev_boxes, key=lambda item: item[1][0])
    if [item[0] for item in combined] != ["cur", "prev", "cur", "prev"]:
        return []
    centers = [(item[1][0] + item[1][2]) / 2 for item in combined]
    if any(centers[i + 1] - centers[i] < page.width * 0.05 for i in range(3)):
        return []

    prev_year = ref_dt.year - 1
    prev_dt = date(prev_year, ref_dt.month, min(ref_dt.day, monthrange(prev_year, ref_dt.month)[1]))
    ytd_span = {6: "half_year", 9: "nine_months", 12: "year"}.get(
        ref_dt.month, "half_year" if ref_dt.month <= 6 else "nine_months"
    )
    return [
        (combined[0][1], ref_dt, "quarter"),
        (combined[1][1], prev_dt, "quarter"),
        (combined[2][1], ref_dt, ytd_span),
        (combined[3][1], prev_dt, ytd_span),
    ]


def _detect_year_headers(page: PageContent) -> list[tuple[list, date]]:
    ref_dt = _extract_reference_date(page.text[:650])
    year_words = [
        w
        for w in page.words
        if w[0] > page.width * 0.48
        and w[1] < page.height * 0.30
        and re.fullmatch(r"20\d{2}", str(w[4]).strip())
    ]
    if len(year_words) < 2:
        return []
    year_words.sort(key=lambda w: w[0])
    chosen: list[tuple[list, date]] = []
    seen_years: set[int] = set()
    for w in year_words:
        yr = int(str(w[4]).strip())
        if yr in seen_years:
            continue
        seen_years.add(yr)
        if ref_dt is not None:
            dt = date(yr, ref_dt.month, min(ref_dt.day, monthrange(yr, ref_dt.month)[1]))
        else:
            dt = date(yr, 12, 31)
        chosen.append((w, dt))
        if len(chosen) == 2:
            break
    if len(chosen) != 2:
        return []
    c0 = (chosen[0][0][0] + chosen[0][0][2]) / 2
    c1 = (chosen[1][0][0] + chosen[1][0][2]) / 2
    return chosen if c1 - c0 >= page.width * 0.08 else []


_MARKER_CODES = {"21", "22", "23", "24", "27", "270", "280"}


def _evaluate_code_label_signal(
    kind: str | None, code: str, label_text: str
) -> tuple[int, int]:
    """Return (tt99_score, tt200_score) for a row's (statement_kind, code, folded_label)."""
    tt99, tt200 = 0, 0
    if code == "280" and (
        kind == "balance" or "tong" in label_text or "total" in label_text
    ):
        tt99 += 2
    elif code == "270" and kind in {"balance", None}:
        if any(
            tok in label_text
            for tok in ("tai san dai han khac", "other non current", "other long term")
        ):
            tt99 += 2
        elif "tong" in label_text or "total" in label_text:
            tt200 += 2
        elif kind == "balance":
            tt200 += 1
    elif code == "21" and kind in {"income", None}:
        if ("doanh thu" in label_text and "tai chinh" in label_text) or any(
            tok in label_text for tok in ("financial income", "finance income")
        ):
            tt200 += 2
        elif any(
            tok in label_text
            for tok in ("bat dong san", "thanh ly", "investment propert", "disposal")
        ):
            tt99 += 2
    elif code == "22" and kind in {"income", None}:
        if any(
            tok in label_text
            for tok in ("chi phi tai chinh", "financial expense", "finance cost")
        ):
            tt200 += 2
        elif ("doanh thu" in label_text and "tai chinh" in label_text) or any(
            tok in label_text for tok in ("financial income", "finance income")
        ):
            tt99 += 2
    elif code == "23" and kind in {"income", None}:
        if "lai vay" in label_text or "interest" in label_text:
            tt200 += 2
        elif any(
            tok in label_text
            for tok in ("chi phi tai chinh", "financial expense", "finance cost")
        ):
            tt99 += 2
    elif code == "24" and kind in {"income", None}:
        if "lai vay" in label_text or "interest" in label_text:
            tt99 += 2
        elif any(
            tok in label_text
            for tok in ("lien doanh", "lien ket", "associate", "joint venture")
        ):
            tt200 += 2
    elif (
        code == "27"
        and kind in {"income", None}
        and any(
            tok in label_text
            for tok in ("lien doanh", "lien ket", "associate", "joint venture")
        )
    ):
        tt99 += 2
    return tt99, tt200


def _unrot_box_to_upright(
    box: Sequence[float], rotation: int, unrot_w: float, unrot_h: float
) -> list[float]:
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    rot = int(rotation) % 360
    if rot == 90:
        return [unrot_h - y1, x0, unrot_h - y0, x1]
    if rot == 180:
        return [unrot_w - x1, unrot_h - y1, unrot_w - x0, unrot_h - y0]
    if rot == 270:
        return [y0, unrot_w - x1, y1, unrot_w - x0]
    return [x0, y0, x1, y1]


def _upright_box_to_unrot(
    box: Sequence[float], rotation: int, unrot_w: float, unrot_h: float
) -> list[float]:
    vx0, vy0, vx1, vy1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    rot = int(rotation) % 360
    if rot == 90:
        ux0, uy0, ux1, uy1 = vy0, unrot_h - vx1, vy1, unrot_h - vx0
    elif rot == 180:
        ux0, uy0, ux1, uy1 = unrot_w - vx1, unrot_h - vy1, unrot_w - vx0, unrot_h - vy0
    elif rot == 270:
        ux0, uy0, ux1, uy1 = unrot_w - vy1, vx0, unrot_w - vy0, vx1
    else:
        ux0, uy0, ux1, uy1 = vx0, vy0, vx1, vy1
    return [
        max(0.0, min(ux0, unrot_w)),
        max(0.0, min(uy0, unrot_h)),
        max(0.0, min(ux1, unrot_w)),
        max(0.0, min(uy1, unrot_h)),
    ]


def _upright_page_view(page: PageContent) -> tuple[PageContent, tuple[int, float, float] | None]:
    """Project a rotated PageContent's unrotated word boxes into upright visual space."""
    rot = int(getattr(page, "rotation", 0) or 0) % 360
    if rot not in {90, 180, 270} or page.width <= 0 or page.height <= 0:
        return page, None
    unrot_w, unrot_h = float(page.width), float(page.height)
    vis_w, vis_h = (unrot_h, unrot_w) if rot in {90, 270} else (unrot_w, unrot_h)
    up_words = [
        [*_unrot_box_to_upright(w[:4], rot, unrot_w, unrot_h), *w[4:]]
        for w in page.words
        if len(w) >= 5
    ]
    up_secondary = [
        [*_unrot_box_to_upright(w[:4], rot, unrot_w, unrot_h), *w[4:]]
        for w in page.secondary_words
        if len(w) >= 5
    ]
    up_page = page.model_copy(
        update={
            "rotation": 0,
            "width": vis_w,
            "height": vis_h,
            "words": up_words,
            "secondary_words": up_secondary,
        }
    )
    return up_page, (rot, unrot_w, unrot_h)


def detect_accounting_standard(
    pages: Document | Sequence[PageContent] | PageContent | str,
    *,
    year: int | None = None,
) -> Literal["tt99", "tt200", "unknown"]:
    """Detect Vietnamese accounting standard ('tt99' | 'tt200' | 'unknown').

    Priority:
    (a) Distinctive statement codes & line labels (280 vs 270; income 21/22/23/24).
    (b) Statement titles ('Báo cáo tình hình tài chính' vs 'Bảng cân đối kế toán').
    (c) Report year (>= 2026 -> tt99, <= 2025 -> tt200).
    """
    if isinstance(pages, Document):
        if year is None:
            year = pages.year
        page_list = list(pages.pages)
    elif isinstance(pages, PageContent):
        page_list = [pages]
    elif isinstance(pages, str):
        page_list = [PageContent(page=1, text=pages)]
    else:
        page_list = list(pages)

    tt99_a = 0
    tt200_a = 0
    saw_280 = False
    active_kind: str | None = None

    for raw_page in page_list:
        page, _ = _upright_page_view(raw_page)
        detected_kind = statement_kind(page.text)
        kind = detected_kind or (active_kind if page.words else None)
        if detected_kind is not None:
            active_kind = detected_kind
        elif not page.words:
            active_kind = None

        if page.words and page.width:
            lines = spatial_lines(page.words)
            for row_idx, (y, words) in enumerate(lines):
                code_tokens = [
                    w
                    for w in words
                    if page.width * 0.25 < (w[0] + w[2]) / 2 < page.width * 0.72
                    and str(w[4]).strip(".") in _MARKER_CODES
                ]
                if not code_tokens and page.secondary_words:
                    code_tokens = [
                        w
                        for w in page.secondary_words
                        if abs((w[1] + w[3]) / 2 - y) <= 4
                        and page.width * 0.25 < (w[0] + w[2]) / 2 < page.width * 0.72
                        and str(w[4]).strip(".") in _MARKER_CODES
                    ]
                if len(code_tokens) != 1:
                    continue
                cw = code_tokens[0]
                code = str(cw[4]).strip(".")
                cx = (cw[0] + cw[2]) / 2
                label_words = [w for w in words if (w[0] + w[2]) / 2 < cx - 4]
                if not label_words and row_idx > 0 and y - lines[row_idx - 1][0] < 20:
                    label_words = [w for w in lines[row_idx - 1][1] if (w[0] + w[2]) / 2 < cx - 4]
                label_text = re.sub(
                    r"\s+", " ", fold(" ".join(str(w[4]) for w in label_words))
                ).strip()
                if code == "280" and kind in {"balance", None}:
                    saw_280 = True
                s99, s200 = _evaluate_code_label_signal(kind, code, label_text)
                tt99_a += s99
                tt200_a += s200
        else:
            for tbl in page.structured_tables:
                by_row: dict[int, list] = {}
                for cell in tbl.cells:
                    by_row.setdefault(cell.row, []).append(cell)
                for r_idx in sorted(by_row):
                    row_cells = sorted(by_row[r_idx], key=lambda c: c.col)
                    for idx, cell in enumerate(row_cells):
                        token = (cell.text or "").strip().strip(".")
                        if token in _MARKER_CODES and idx > 0:
                            prefix = re.sub(
                                r"\s+",
                                " ",
                                fold(" ".join(c.text for c in row_cells[:idx])),
                            ).strip()
                            if token == "280" and kind in {"balance", None}:
                                saw_280 = True
                            s99, s200 = _evaluate_code_label_signal(kind, token, prefix)
                            tt99_a += s99
                            tt200_a += s200
            for line in page.text.splitlines():
                folded_line = re.sub(r"\s+", " ", fold(line)).strip()
                for code in _MARKER_CODES:
                    if m := re.search(rf"(?<!\d){code}(?!\d)", folded_line):
                        prefix = folded_line[: m.start()].strip()
                        if not prefix:
                            continue
                        if code == "280" and kind in {"balance", None}:
                            saw_280 = True
                        s99, s200 = _evaluate_code_label_signal(kind, code, prefix)
                        tt99_a += s99
                        tt200_a += s200

    # If 280 appeared on balance sheet, ambiguous bare-270 without label must not trigger tt200.
    if saw_280 and tt99_a > 0 and tt200_a == 1:
        tt200_a = 0
    if tt99_a > tt200_a:
        return "tt99"
    if tt200_a > tt99_a:
        return "tt200"

    # Priority (b): Table title & explicit Circular reference
    has_tt99_title = False
    has_tt200_title = False
    has_circ_99 = False
    has_circ_200 = False
    for page in page_list:
        header = fold(page.text[:650])
        compact = header.replace(" ", "")
        if "baocaotinhhinhtaichinh" in compact or "statementoffinancialposition" in compact:
            has_tt99_title = True
        if "bangcandoiketoan" in compact or "balancesheet" in compact:
            has_tt200_title = True
        if re.search(r"(?:thong\s*tu(?:\s+so)?|circular(?:\s+no\.?)?)\s*99/2025", header):
            has_circ_99 = True
        if re.search(r"(?:thong\s*tu(?:\s+so)?|circular(?:\s+no\.?)?)\s*200/2014", header):
            has_circ_200 = True

    if has_tt99_title and not has_tt200_title:
        return "tt99"
    if has_tt200_title and not has_tt99_title:
        return "tt200"
    if has_circ_99 and not has_circ_200:
        return "tt99"
    if has_circ_200 and not has_circ_99:
        return "tt200"

    # Priority (c): Report year
    effective_year = year
    if effective_year is None:
        for page in page_list:
            ref_dt = _extract_reference_date(page.text[:650])
            if ref_dt is not None:
                effective_year = ref_dt.year
                break
        if effective_year is None:
            for page in page_list:
                yrs = re.findall(r"\b(20\d{2})\b", page.text[:650])
                if yrs:
                    effective_year = max(int(y) for y in yrs)
                    break
    if effective_year is not None:
        return "tt99" if effective_year >= 2026 else "tt200"
    return "unknown"


def infer_standard_from_facts(facts: Sequence[Any]) -> Literal["tt99", "tt200", "unknown"]:
    """Infer accounting standard from extracted FinancialFacts when metadata is absent."""
    explicit_tt99 = any(getattr(f, "accounting_standard", "unknown") == "tt99" for f in facts)
    explicit_tt200 = any(getattr(f, "accounting_standard", "unknown") == "tt200" for f in facts)
    if explicit_tt99 and not explicit_tt200:
        return "tt99"
    if explicit_tt200 and not explicit_tt99:
        return "tt200"

    tt99_score, tt200_score = 0, 0
    saw_280 = False
    for f in facts:
        stmt = getattr(f, "statement", None)
        code = getattr(f, "metric_code", None)
        label = re.sub(r"\s+", " ", fold(str(getattr(f, "metric", "") or ""))).strip()
        if not code:
            continue
        if stmt == "balance" and code == "280":
            saw_280 = True
        s99, s200 = _evaluate_code_label_signal(stmt, str(code), label)
        tt99_score += s99
        tt200_score += s200
    if saw_280 and tt99_score > 0 and tt200_score == 1:
        tt200_score = 0
    if tt99_score > tt200_score:
        return "tt99"
    if tt200_score > tt99_score:
        return "tt200"

    periods = [int(p) for f in facts if (p := getattr(f, "period", None)) is not None]
    if periods:
        return "tt99" if max(periods) >= 2026 else "tt200"
    return "unknown"


_STATEMENT_UNIT_RE = re.compile(
    r"(?:đơn\s+vị(?:\s+tính)?|đvt|unit)\s*[:\-]?\s*"
    r"(nghìn\s+tỷ\s+(?:đồng|vnd)|ngàn\s+tỷ\s+(?:đồng|vnd)|"
    r"triệu\s+(?:đồng|vnd)|nghìn\s+(?:đồng|vnd)|ngàn\s+(?:đồng|vnd)|"
    r"tỷ\s+(?:đồng|vnd)|vnd|đồng)\b",
    re.IGNORECASE,
)
_SCALED_UNIT_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹĐđ])"
    r"(nghìn\s+tỷ\s+(?:đồng|vnd)|ngàn\s+tỷ\s+(?:đồng|vnd)|"
    r"triệu\s+(?:đồng|vnd)|nghìn\s+(?:đồng|vnd)|ngàn\s+(?:đồng|vnd)|"
    r"tỷ\s+(?:đồng|vnd))"
    r"(?![A-Za-zÀ-ỹĐđ])",
    re.IGNORECASE,
)
_PAGE_FOOTER_RE = re.compile(
    r"^(?:(?:trang|page)\s*\d+(?:\s*(?:/|của|of)\s*\d+)?|[-–—]?\s*\d{1,4}\s*[-–—]?)$",
    re.IGNORECASE,
)


def _normalize_statement_unit(token: str) -> str:
    compact = re.sub(r"\s+", " ", fold(token)).strip()
    if "nghin ty" in compact or "ngan ty" in compact:
        return "nghìn tỷ đồng"
    if "trieu" in compact:
        return "triệu đồng"
    if "nghin" in compact or "ngan" in compact:
        return "nghìn đồng"
    if "ty" in compact:
        return "tỷ đồng"
    if compact == "vnd":
        return "VND"
    return "đồng"


def _detect_statement_unit(text: str) -> str | None:
    head = text[:1200]
    if m := _STATEMENT_UNIT_RE.search(head):
        return _normalize_statement_unit(m.group(1))
    if m := _SCALED_UNIT_RE.search(head):
        return _normalize_statement_unit(m.group(1))
    if re.search(r"\bVND\b", head):
        return "VND"
    return None


def extract_statement(page: PageContent, document: Document, context: dict | None = None):
    page, inv_rot_info = _upright_page_view(page)
    kind = statement_kind(page.text)
    if not page.words or not page.width:
        if context:
            context.clear()
        return [], []
    detected_std: str = (
        document.accounting_standard
        if document.accounting_standard in {"tt99", "tt200"}
        else (
            context["accounting_standard"]
            if context and context.get("accounting_standard") in {"tt99", "tt200"}
            else detect_accounting_standard([page], year=document.year)
        )
    )
    metrics_map = metrics_for_standard(detected_std)
    warnings = []
    headers: list[tuple[list, date, str | None]] = []

    # Check for date headers on the current page
    for w in page.words:
        match = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(20\d{2})", w[4])
        if match and w[0] > page.width * 0.55 and w[1] < page.height * 0.3:
            day, month, year = map(int, match.groups())
            try:
                dt = date(year, month, day)
            except ValueError:
                continue
            headers.append((w, dt, None))
    headers.sort(key=lambda item: item[0][0])
    if len(headers) != 2 and kind in {"income", "cashflow"}:
        four_headers = _detect_four_column_headers(page, kind)
        if len(four_headers) == 4:
            headers = list(four_headers)
    if len(headers) not in {2, 4} and kind:
        rel_headers = _detect_relative_headers(page, kind)
        if len(rel_headers) == 2:
            headers = [(w, dt, None) for w, dt in rel_headers]
    if len(headers) not in {2, 4} and kind:
        year_headers = _detect_year_headers(page)
        if len(year_headers) == 2:
            headers = [(w, dt, None) for w, dt in year_headers]

    span = _period_span(page.text[:650])
    code_lo, code_hi = page.width * 0.43, page.width * 0.50
    is_continuation = False
    statement_unit: str | None = None
    mids: list[float] = []
    centers: list[float] = []

    def _compute_col_geometry(hdrs: list[tuple[list, date, str | None]]):
        col_centers = [(w[0] + w[2]) / 2 for w, _, _ in hdrs]
        col_mids = [(col_centers[i] + col_centers[i + 1]) / 2 for i in range(len(col_centers) - 1)]
        first_gap = col_centers[1] - col_centers[0]
        last_gap = col_centers[-1] - col_centers[-2]
        col_starts = col_centers[0] - first_gap * 0.58
        col_ends = col_centers[-1] + last_gap * 0.6
        return col_centers, col_mids, col_starts, col_ends

    # Check if page is continuing an active statement from the preceding page
    if context and context.get("kind") and page.page == context.get("page_num", -1) + 1:
        cand_kind = context["kind"]
        if kind is None or kind == cand_kind:
            cand_lo, cand_hi = context.get("code_bounds", (page.width * 0.43, page.width * 0.50))
            all_words = page.words + page.secondary_words
            cand_metrics = metrics_map[cand_kind]
            has_codes = any(
                w[4].strip(".") in cand_metrics
                for w in all_words
                if cand_lo < (w[0] + w[2]) / 2 < cand_hi
            ) or bool(page.recovered_codes)
            needs_stitch = (
                len(headers) not in {2, 4}
                or kind is None
                or (cand_kind != "balance" and span is None and not all(c_sp for _, _, c_sp in headers))
            )
            if has_codes and needs_stitch:
                kind = cand_kind
                span = context.get("span")
                statement_unit = context.get("unit") or _detect_statement_unit(page.text) or "VND"
                if len(headers) in {2, 4}:
                    centers, mids, starts, ends = _compute_col_geometry(headers)
                    header_y = max(w[3] for w, _, _ in headers)
                    code_lo, code_hi = _code_x_bounds(page, header_y, starts) or (cand_lo, cand_hi)
                else:
                    ctx_headers = context["headers"]
                    headers = [
                        (item[0], item[1], item[2] if len(item) >= 3 else None)
                        for item in ctx_headers
                    ]
                    centers = context.get("centers") or [
                        (w[0] + w[2]) / 2 for w, _, _ in headers
                    ]
                    mids = context.get("mids") or [context["boundary"]]
                    starts = context["starts"]
                    ends = context["ends"]
                    header_y = -10.0  # Do not clip rows near the top of a continuation page.
                    code_lo, code_hi = cand_lo, cand_hi
                is_continuation = True
                warnings.append(
                    f"Trang {page.page}: nối tiếp bảng {kind} từ trang {context['page_num']}."
                )

    if not is_continuation:
        if not kind:
            if context:
                context.clear()
            return [], []
        if len(headers) not in {2, 4}:
            if context:
                context.clear()
            return [], [f"Trang {page.page}: chưa xác định chắc chắn hai cột kỳ báo cáo."]
        centers, mids, starts, ends = _compute_col_geometry(headers)
        header_y = max(w[3] for w, _, _ in headers)
        code_lo, code_hi = _code_x_bounds(page, header_y, starts) or (
            page.width * 0.43,
            page.width * 0.50,
        )
        if kind != "balance" and span is None and not all(c_sp for _, _, c_sp in headers):
            if context:
                context.clear()
            return [], [
                f"Trang {page.page}: chưa hỗ trợ tự gán kỳ cho bảng không rõ giai đoạn ba tháng."
            ]
        statement_unit = _detect_statement_unit(page.text)
        if not statement_unit:
            if context:
                context.clear()
            return [], [f"Trang {page.page}: thiếu đơn vị tiền tệ rõ ràng."]
    assert statement_unit is not None
    boundary = mids[0]
    lines = spatial_lines(page.words)
    chunks = []
    for row_index, (y, words) in enumerate(lines):
        if y <= header_y + 10 or y > page.height * 0.94:
            continue
        row_str = re.sub(r"\s+", " ", " ".join(str(w[4]) for w in words)).strip()
        if y >= page.height * 0.85 and _PAGE_FOOTER_RE.fullmatch(row_str):
            continue
        code_words = [
            w
            for w in words
            if code_lo < (w[0] + w[2]) / 2 < code_hi
            and w[4].strip(".") in metrics_map[kind]
        ]
        if not code_words:
            code_words = [
                w
                for w in page.secondary_words
                if abs((w[1] + w[3]) / 2 - y) <= 4
                and code_lo < (w[0] + w[2]) / 2 < code_hi
                and w[4].strip(".") in metrics_map[kind]
            ]
        code_note = None
        if len(code_words) == 1:
            code = code_words[0][4].strip(".")
        elif not code_words:
            recovered = [r for r in page.recovered_codes if abs(r["y"] - y) <= 4]
            if len(recovered) != 1:
                continue
            code = recovered[0]["code"]
            code_note = f"Mã dòng {code} được đọc lại từ vùng ảnh; chưa xác minh thủ công."
            warnings.append(f"Trang {page.page}: {code_note}")
        else:
            continue
        note_ref = _extract_note_ref(words, code_hi, starts)
        values = []
        bbox = [
            max(0, min(w[0] for w in words) - 2),
            min(w[1] for w in words) - 3,
            min(page.width, max(w[2] for w in words) + 2),
            max(w[3] for w in words) + 3,
        ]
        for col, (_, dt, col_span) in enumerate(headers):
            col_lo = starts if col == 0 else mids[col - 1]
            col_hi = ends if col == len(headers) - 1 else mids[col]
            col_words = [
                w
                for w in words
                if col_lo <= (w[0] + w[2]) / 2 <= col_hi
            ]
            if page.ocr_engine == "colab_gpu" and any(
                (
                    len(str(w[4]).split()) > 1
                    and len(re.findall(r"\d[\d.,]*", str(w[4]))) > 1
                )
                or (col > 0 and w[0] < centers[col - 1] + (centers[col] - centers[col - 1]) * 0.25)
                or (
                    col < len(headers) - 1
                    and w[2] > centers[col] + (centers[col + 1] - centers[col]) * 0.75
                )
                for w in col_words
            ):
                col_words = []
            tokens = [w[4] for w in col_words]
            raw = "".join(tokens)
            value = money(raw, unit=statement_unit)
            recognition_note = code_note
            if value is None and page.secondary_words:
                alternative = "".join(
                    w[4]
                    for w in sorted(page.secondary_words, key=lambda w: w[0])
                    if abs((w[1] + w[3]) / 2 - y) <= 4
                    and col_lo <= (w[0] + w[2]) / 2 <= col_hi
                )
                alt_val = money(alternative, unit=statement_unit)
                if alt_val is not None:
                    recognition_note = (code_note or "") + (
                        f" OCR bổ sung: {raw} → {alternative}; chưa xác minh thủ công."
                    )
                    raw, value = alternative, alt_val
                    warnings.append(f"Trang {page.page}, mã {code}, cột {dt}: {recognition_note}")
            if value is None:
                warnings.append(
                    f"Trang {page.page}, mã {code}, cột {dt}: số OCR không chắc chắn ({raw}); bỏ khỏi phép tính."
                )
                continue
            effective_span = col_span or span
            period, period_kind = _format_period(dt, kind, effective_span)
            values.append(
                {
                    "metric": metrics_map[kind][code],
                    "metric_code": code,
                    "value": value,
                    "raw_value": raw,
                    "period": dt.year,
                    "period_label": period,
                    "period_kind": period_kind,
                    "unit": statement_unit,
                    "statement": kind,
                    "recognition_note": recognition_note,
                    "note_ref": note_ref,
                    "accounting_standard": detected_std,
                }
            )
        if not values:
            continue
        # Preserve preceding wrapped label for source highlighting.
        if row_index and y - lines[row_index - 1][0] < 20:
            previous = lines[row_index - 1][1]
            if all(w[2] < starts for w in previous):
                bbox[1] = min(bbox[1], min(w[1] for w in previous) - 2)
        body = " | ".join(f"{v['period_label']}: {v['raw_value']} {v['unit']}" for v in values)
        row_bbox = (
            _upright_box_to_unrot(bbox, *inv_rot_info) if inv_rot_info is not None else bbox
        )
        chunks.append(
            Chunk(
                id=_stable_id(document.id, page.page, kind, code, row_index),
                document_id=document.id,
                source=document.source,
                page=page.page,
                ticker=document.ticker,
                year=document.year,
                scope=document.scope,
                text=f"{metrics_map[kind][code]} (mã {code}; {document.scope}): {body}",
                bbox=row_bbox,
                extraction_method=page.extraction_method,
                financial_rows=values,
                accounting_standard=detected_std,
            )
        )
    if context is not None:
        last_code = chunks[-1].financial_rows[0].get("metric_code") if chunks else None
        if (kind, last_code) in {("balance", "440"), ("income", "60"), ("cashflow", "70")}:
            context.clear()
        elif chunks:
            context.update(
                {
                    "kind": kind,
                    "span": span,
                    "headers": headers,
                    "centers": centers,
                    "mids": mids,
                    "boundary": boundary,
                    "starts": starts,
                    "ends": ends,
                    "code_bounds": (code_lo, code_hi),
                    "page_num": page.page,
                    "accounting_standard": detected_std,
                    "unit": statement_unit,
                }
            )
    return chunks, warnings
