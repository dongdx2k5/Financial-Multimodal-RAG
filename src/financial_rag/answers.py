"""Evidence-bound answering and explicit arithmetic for supported financial intents."""

import math
import re
from decimal import Decimal, localcontext
from typing import Any

from .calculator import CURRENCY_SCALES, calculate, evaluate_formula
from .extraction import parse_vietnamese_number
from .financial_tables import (
    fold,
    infer_standard_from_facts,
    money,
    resolve_code_for_standard,
)
from .models import AskResponse, Evidence

ALIASES = {
    "lnst": "loi nhuan sau thue",
    "lai rong": "loi nhuan sau thue",
    "loi nhuan rong": "loi nhuan sau thue",
    "doanh thu thuan": "doanh thu thuan",
    "bien lai rong": "bien loi nhuan rong",
    "ln gop": "loi nhuan gop",
    "tong cong tai san": "tong tai san",
    "tong cong nguon von": "tong nguon von",
    "von csh": "von chu so huu",
    "vcsh": "von chu so huu",
    "chi phi qldn": "chi phi quan ly doanh nghiep",
    "loi nhuan hdkd": "loi nhuan thuan tu hoat dong kinh doanh",
    "tien va tuong duong tien": "tien va cac khoan tuong duong tien",
    "dong tien tu hoat dong kinh doanh": "dong tien kinh doanh",
    "luu chuyen tien thuan tu hoat dong kinh doanh": "dong tien kinh doanh",
    "dong tien tu hoat dong dau tu": "dong tien dau tu",
    "luu chuyen tien thuan tu hoat dong dau tu": "dong tien dau tu",
    "dong tien tu hoat dong tai chinh": "dong tien tai chinh",
    "luu chuyen tien thuan tu hoat dong tai chinh": "dong tien tai chinh",
    "total assets": "tong tai san",
    "total resources": "tong nguon von",
    "current assets": "tai san ngan han",
    "non current assets": "tai san dai han",
    "long term assets": "tai san dai han",
    "cash and cash equivalents": "tien va cac khoan tuong duong tien",
    "inventories": "hang ton kho",
    "total liabilities": "no phai tra",
    "owners equity": "von chu so huu",
    "owner s equity": "von chu so huu",
    "shareholders equity": "von chu so huu",
    "net revenue": "doanh thu thuan",
    "net sales": "doanh thu thuan",
    "cost of goods sold": "gia von",
    "gross profit": "loi nhuan gop",
    "profit before tax": "loi nhuan truoc thue",
    "profit after tax": "loi nhuan sau thue",
    "net profit": "loi nhuan sau thue",
    "operating profit": "loi nhuan thuan tu hoat dong kinh doanh",
    "financial income": "doanh thu hoat dong tai chinh",
    "chi phi tai chinh": "chi phi tai chinh",
    "lai lo cua hoat dong ban thanh ly bat dong san dau tu": "lai lo ban thanh ly bat dong san dau tu",
    "lai lo hoat dong ban thanh ly bat dong san dau tu": "lai lo ban thanh ly bat dong san dau tu",
    "lai lo thanh ly bat dong san dau tu": "lai lo ban thanh ly bat dong san dau tu",
    "lai lo ban bat dong san dau tu": "lai lo ban thanh ly bat dong san dau tu",
    "cac khoan phai thu ngan han": "phai thu ngan han",
    "cac khoan phai thu dai han": "phai thu dai han",
    "no phai tra ngan han": "no ngan han",
    "no phai tra dai han": "no dai han",
    "giam tru doanh thu": "cac khoan giam tru doanh thu",
    "chi phi thue thu nhap doanh nghiep hien hanh": "thue tndn hien hanh",
    "thue thu nhap doanh nghiep hien hanh": "thue tndn hien hanh",
    "chi phi thue tndn hien hanh": "thue tndn hien hanh",
    "chi phi thue thu nhap doanh nghiep hoan lai": "thue tndn hoan lai",
    "thue thu nhap doanh nghiep hoan lai": "thue tndn hoan lai",
    "chi phi thue tndn hoan lai": "thue tndn hoan lai",
    "short term financial investments": "dau tu tai chinh ngan han",
    "long term financial investments": "dau tu tai chinh dai han",
    "short term receivables": "phai thu ngan han",
    "long term receivables": "phai thu dai han",
    "other current assets": "tai san ngan han khac",
    "other non current assets": "tai san dai han khac",
    "fixed assets": "tai san co dinh",
    "investment properties": "bat dong san dau tu",
    "long term assets in progress": "tai san do dang dai han",
    "current liabilities": "no ngan han",
    "short term liabilities": "no ngan han",
    "non current liabilities": "no dai han",
    "long term liabilities": "no dai han",
    "other income": "thu nhap khac",
    "other expenses": "chi phi khac",
    "other profit": "loi nhuan khac",
    "financial expenses": "chi phi tai chinh",
    "interest expenses": "chi phi lai vay",
    "selling expenses": "chi phi ban hang",
    "general and administrative expenses": "chi phi quan ly doanh nghiep",
}
INTENTS = [
    ("loi nhuan sau thue", "income", "60"),
    ("loi nhuan truoc thue", "income", "50"),
    ("thue tndn hien hanh", "income", "51"),
    ("thue tndn hoan lai", "income", "52"),
    ("loi nhuan khac", "income", "40"),
    ("thu nhap khac", "income", "31"),
    ("chi phi khac", "income", "32"),
    ("loi nhuan thuan tu hoat dong kinh doanh", "income", "30"),
    ("loi nhuan gop", "income", "20"),
    ("doanh thu thuan", "income", "10"),
    ("lai lo ban thanh ly bat dong san dau tu", "income", "21"),
    ("doanh thu hoat dong tai chinh", "income", "22"),
    ("cac khoan giam tru doanh thu", "income", "02"),
    ("doanh thu ban hang", "income", "01"),
    ("doanh thu", "income", "10"),
    ("gia von", "income", "11"),
    ("chi phi tai chinh", "income", "23"),
    ("chi phi lai vay", "income", "24"),
    ("chi phi ban hang", "income", "25"),
    ("chi phi quan ly doanh nghiep", "income", "26"),
    ("tong tai san", "balance", "280"),
    ("tong nguon von", "balance", "440"),
    ("tai san ngan han khac", "balance", "160"),
    ("tai san ngan han", "balance", "100"),
    ("tien va cac khoan tuong duong tien", "balance", "110"),
    ("dau tu tai chinh ngan han", "balance", "120"),
    ("phai thu ngan han", "balance", "130"),
    ("tai san dai han khac", "balance", "270"),
    ("tai san dai han", "balance", "200"),
    ("phai thu dai han", "balance", "210"),
    ("tai san co dinh", "balance", "220"),
    ("bat dong san dau tu", "balance", "240"),
    ("tai san do dang dai han", "balance", "250"),
    ("dau tu tai chinh dai han", "balance", "260"),
    ("von chu so huu", "balance", "400"),
    ("no ngan han", "balance", "310"),
    ("no dai han", "balance", "330"),
    ("no phai tra", "balance", "300"),
    ("hang ton kho", "balance", "140"),
    ("dong tien kinh doanh", "cashflow", "20"),
    ("dong tien dau tu", "cashflow", "30"),
    ("dong tien tai chinh", "cashflow", "40"),
    ("luu chuyen tien thuan trong ky", "cashflow", "50"),
    ("tien dau ky", "cashflow", "60"),
    ("tien cuoi ky", "cashflow", "70"),
]
RATIO_INTENTS = [
    ("he so no tren von chu so huu", "balance", "300", "400", "Hệ số nợ phải trả / VCSH"),
    ("no tren von chu so huu", "balance", "300", "400", "Hệ số nợ phải trả / VCSH"),
    ("kha nang thanh toan hien hanh", "balance", "100", "310", "Khả năng thanh toán hiện hành"),
    ("he so thanh toan hien hanh", "balance", "100", "310", "Khả năng thanh toán hiện hành"),
    ("bien loi nhuan hoat dong", "income", "30", "10", "Biên lợi nhuận hoạt động"),
    ("bien loi nhuan tu hoat dong kinh doanh", "income", "30", "10", "Biên lợi nhuận hoạt động"),
    ("operating profit margin", "income", "30", "10", "Biên lợi nhuận hoạt động"),
    ("operating margin", "income", "30", "10", "Biên lợi nhuận hoạt động"),
    (
        "ty trong chi phi ban hang tren doanh thu thuan",
        "income",
        "25",
        "10",
        "Tỷ trọng chi phí bán hàng / Doanh thu thuần",
    ),
    (
        "ty trong chi phi ban hang",
        "income",
        "25",
        "10",
        "Tỷ trọng chi phí bán hàng / Doanh thu thuần",
    ),
    (
        "chi phi ban hang tren doanh thu thuan",
        "income",
        "25",
        "10",
        "Tỷ trọng chi phí bán hàng / Doanh thu thuần",
    ),
    (
        "ty trong chi phi quan ly doanh nghiep tren doanh thu thuan",
        "income",
        "26",
        "10",
        "Tỷ trọng chi phí quản lý doanh nghiệp / Doanh thu thuần",
    ),
    (
        "ty trong chi phi quan ly doanh nghiep",
        "income",
        "26",
        "10",
        "Tỷ trọng chi phí quản lý doanh nghiệp / Doanh thu thuần",
    ),
    (
        "chi phi quan ly doanh nghiep tren doanh thu thuan",
        "income",
        "26",
        "10",
        "Tỷ trọng chi phí quản lý doanh nghiệp / Doanh thu thuần",
    ),
    ("he so no tren tong tai san", "balance", "300", "280", "Hệ số nợ trên tổng tài sản"),
    ("ty le no tren tong tai san", "balance", "300", "280", "Hệ số nợ trên tổng tài sản"),
    ("no phai tra tren tong tai san", "balance", "300", "280", "Hệ số nợ trên tổng tài sản"),
    ("no tren tong tai san", "balance", "300", "280", "Hệ số nợ trên tổng tài sản"),
    (
        "ty le von chu so huu tren tong nguon von",
        "balance",
        "400",
        "440",
        "Tỷ lệ VCSH trên tổng nguồn vốn",
    ),
    (
        "he so von chu so huu tren tong nguon von",
        "balance",
        "400",
        "440",
        "Tỷ lệ VCSH trên tổng nguồn vốn",
    ),
    (
        "von chu so huu tren tong nguon von",
        "balance",
        "400",
        "440",
        "Tỷ lệ VCSH trên tổng nguồn vốn",
    ),
]
RETURN_RATIO_INTENTS = [
    ("ty suat sinh loi tren tong tai san", "total_assets", "ROA (LNST / Tổng tài sản)"),
    ("loi nhuan tren tong tai san", "total_assets", "ROA (LNST / Tổng tài sản)"),
    ("roa", "total_assets", "ROA (LNST / Tổng tài sản)"),
    ("ty suat sinh loi tren von chu so huu", "equity", "ROE (LNST / Vốn chủ sở hữu)"),
    ("loi nhuan tren von chu so huu", "equity", "ROE (LNST / Vốn chủ sở hữu)"),
    ("roe", "equity", "ROE (LNST / Vốn chủ sở hữu)"),
]


def expand_query(question):
    result = fold(question)
    result = re.sub(r"\b((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\b", r"\3/\2/\1", result)
    result = re.sub(r"\blai/lo\b", "lai lo", result)
    result = re.sub(r"\bban,\s*thanh ly\b", "ban thanh ly", result)
    result = re.sub(r"\bq([1-4])\b", r"quy \1", result)
    for alias, full in ALIASES.items():
        result = re.sub(r"\b" + re.escape(alias) + r"\b", full, result)
    return result


def _ensure_finite_decimal(value) -> Decimal:
    dec = Decimal(str(value))
    if not dec.is_finite():
        raise ValueError("Số liệu không hữu hạn; cần đối chiếu nguồn.")
    return dec


def safe_quantize_str(value, places: int = 2) -> str:
    dec = _ensure_finite_decimal(value)
    quantum = Decimal(10) ** (-places)
    with localcontext() as ctx:
        exp = dec.as_tuple().exponent
        exp_abs = abs(int(exp)) if isinstance(exp, int) else 0
        ctx.prec = max(50, len(dec.as_tuple().digits) + exp_abs + places + 8)
        return str(dec.quantize(quantum))


def number(value):
    dec = _ensure_finite_decimal(value)
    with localcontext() as ctx:
        exp = dec.as_tuple().exponent
        exp_abs = abs(int(exp)) if isinstance(exp, int) else 0
        ctx.prec = max(50, len(dec.as_tuple().digits) + exp_abs + 8)
        norm = dec.normalize()
        norm_exp = norm.as_tuple().exponent
        places = max(0, -int(norm_exp)) if isinstance(norm_exp, int) else 0
    return decimal_vi(dec, places)


def decimal_vi(value, places=2):
    dec = _ensure_finite_decimal(value)
    quantized = safe_quantize_str(dec, places)
    int_part, _, frac_part = quantized.partition(".")
    sign = ""
    if int_part.startswith("-"):
        sign = "-"
        int_part = int_part[1:]
    grouped = f"{int(int_part):,}".replace(",", ".")
    return f"{sign}{grouped},{frac_part}" if places > 0 else f"{sign}{grouped}"


def clarification(message, reason):
    return AskResponse(
        answer=message,
        evidence=[],
        mode="evidence",
        answer_status="needs_clarification",
        reason_code=reason,
    )


_QUALITATIVE_TERMS = (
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
    "danh gia",
    "nhan xet",
    "an toan khong",
    "co an toan",
    "co tot khong",
    "co on khong",
    "suc khoe tai chinh",
    "xu huong",
    "giai trinh",
    "dien giai",
)


def supported_wording(q, matches, ticker=None, ratio_phrases=()):
    """Conservative vocabulary gate; never answer just the recognized half of a question."""
    remainder = q
    for phrase in sorted(ratio_phrases, key=len, reverse=True):
        remainder = re.sub(r"\b" + re.escape(phrase) + r"\b", " ", remainder)
    for phrase, _, _ in sorted(matches, key=lambda item: len(item[0]), reverse=True):
        remainder = re.sub(r"\b" + re.escape(phrase) + r"\b", " ", remainder)
    if ticker:
        remainder = re.sub(r"\b" + re.escape(fold(ticker)) + r"\b", " ", remainder)
    remainder = re.sub(r"\b(?:19|20)\d{2}-\d{1,2}-\d{1,2}\b", " ", remainder)
    remainder = re.sub(r"\b\d{1,2}/\d{1,2}/20\d{2}\b", " ", remainder)
    remainder = re.sub(r"\bquy\s*(iv|iii|ii|i|[1-4])\b", " ", remainder)
    remainder = re.sub(r"\b20\d{2}\b", " ", remainder)
    allowed_words = (
        "la bao nhieu vao tai ngay nam quy ky dau cuoi cung so voi tang giam "
        "truong chenh lech sanh phan tram rieng hop nhat bao cao cua cong ty "
        "hay cho biet tinh gia tri bien ca toan trong va "
        "thoi diem ban nien giua do hien sau thang 6 06 3 03 9 09 nay truoc tong cong"
    )
    return set(re.findall(r"\w+", remainder)).issubset(allowed_words.split())


_MANUAL_EDIT_NOTE_TOKENS = (
    "thu cong",
    "chinh sua",
    "da duyet",
    "da doi chieu",
    "xac minh tay",
    "manual",
    "human",
)


def _has_manual_edit_provenance(fact) -> bool:
    if fact.quality == "verified":
        return True
    if fact.quality == "needs_review":
        return False
    note_fold = fold(getattr(fact, "recognition_note", None) or "")
    if not note_fold or "chua xac minh" in note_fold:
        return False
    return any(tok in note_fold for tok in _MANUAL_EDIT_NOTE_TOKENS)


def matches_numeric_source(fact, chunk):
    """Check that the selected value still agrees with the saved source literal or valid manual edit."""
    raw = re.sub(r"\s+", "", fact.raw_value or "")
    if not raw:
        return False
    try:
        fact_dec = Decimal(str(fact.value))
        if not fact_dec.is_finite():
            return False
        parsed = money(raw, unit=getattr(fact, "unit", None))
        if parsed is None:
            parsed = parse_vietnamese_number(raw)
        value = Decimal(str(parsed))
    except (ValueError, ArithmeticError):
        return False
    if not value.is_finite() or value != fact_dec:
        return False
    # Human-verified or explicitly manually edited corrections may replace an erroneous OCR literal.
    if _has_manual_edit_provenance(fact):
        return True
    text = re.sub(r"\s+", "", chunk.text)
    return re.search(r"(?<![\d.,])" + re.escape(raw) + r"(?![\d.,])", text) is not None


def _resolve_multi_factual(service, document_id: str, q: str, matches: list[tuple[str, str, str]]) -> AskResponse | None:
    ordered: list[tuple[str, str, str]] = []
    seen_intents: set[tuple[str, str]] = set()
    for item in sorted(matches, key=lambda m: q.find(m[0])):
        key = (item[1], item[2])
        if key not in seen_intents:
            seen_intents.add(key)
            ordered.append(item)
    if not (2 <= len(ordered) <= 3):
        return None
    if any(term in q for term in ["tang", "giam", "so voi", "cung ky", "chenh lech", "so sanh"]):
        return None
    parts: list[AskResponse] = []
    for item in ordered:
        res = _resolve_single_factual(service, document_id, q, [item], None, False)
        if res is None or res.mode != "structured" or not res.evidence:
            return None
        parts.append(res)

    combined_evidence: list[Evidence] = []
    answer_lines: list[str] = []
    dedup_warnings: list[str] = []
    seen_warnings: set[str] = set()
    for res in parts:
        idx = len(combined_evidence) + 1
        combined_evidence.append(res.evidence[0])
        answer_lines.append(res.answer.replace("[1]", f"[{idx}]"))
        for w in res.warnings:
            if w not in seen_warnings:
                seen_warnings.add(w)
                dedup_warnings.append(w)
    return AskResponse(
        answer="\n".join(answer_lines),
        evidence=combined_evidence,
        mode="structured",
        warnings=dedup_warnings,
    )


def factual_answer(service, question, document_id):
    if not document_id:
        return None  # Never silently combine different reports.
    q = expand_query(question)
    if not any(c.document_id == document_id and c.financial_rows for c in service.retriever.chunks):
        return None
    return_matches = [item for item in RETURN_RATIO_INTENTS if re.search(r"\b" + re.escape(item[0]) + r"\b", q)]
    return_matches = [
        item
        for item in return_matches
        if not any(item[0] != other[0] and item[0] in other[0] for other in return_matches)
    ]
    return_spec = return_matches[0] if len(return_matches) == 1 else None
    if len(return_matches) > 1:
        return None
    ratio_matches = [item for item in RATIO_INTENTS if item[0] in q]
    ratio_matches = [
        item
        for item in ratio_matches
        if not any(item[0] != other[0] and item[0] in other[0] for other in ratio_matches)
    ]
    margin = "bien" in q and ("loi nhuan" in q or "lai" in q)
    matches = [(phrase, statement, code) for phrase, statement, code in INTENTS if phrase in q]
    matches = [
        item
        for item in matches
        if not any(item[0] != other[0] and item[0] in other[0] for other in matches)
    ]
    ratio_spec = ratio_matches[0] if len(ratio_matches) == 1 else None
    if len(ratio_matches) > 1 or (return_spec and ratio_spec):
        return None
    if return_spec:
        margin = False
        matches = [m for m in matches if m[0] not in return_spec[0]]
        if matches:
            return None
    elif ratio_spec:
        margin = False
        # Remove component phrases subsumed by the ratio name (e.g. "von chu so huu").
        matches = [m for m in matches if m[0] not in ratio_spec[0]]
        if matches:
            return None
    requested = {(statement, code) for _, statement, code in matches}
    # Qualitative questions are retrieval-only, never generated by a language model.
    if any(term in q for term in _QUALITATIVE_TERMS):
        return None
    report = service.graph.get_report(document_id) or {}
    if return_spec:
        ratio_phrases = (return_spec[0],)
    elif ratio_spec:
        ratio_phrases = (ratio_spec[0],)
    else:
        ratio_phrases = ()
    if not supported_wording(q, matches, report.get("ticker"), ratio_phrases=ratio_phrases):
        return None
    if return_spec:
        return _resolve_return_ratio(service, document_id, q, return_spec)
    if len(requested) > 1:
        if margin or ratio_spec:
            return None
        return _resolve_multi_factual(service, document_id, q, matches)
    return _resolve_single_factual(service, document_id, q, matches, ratio_spec, margin)


def _select_total_assets_facts(all_facts, doc_std: str | None) -> list:
    target_code = "270" if doc_std == "tt200" else "280"
    facts = [f for f in all_facts if (f.statement, f.metric_code) == ("balance", target_code)]
    if not facts:
        facts = [
            f
            for f in all_facts
            if f.statement == "balance"
            and (
                f.metric_code == "440"
                or (
                    doc_std != "tt99"
                    and f.metric_code == "270"
                    and any(tok in fold(f.metric) for tok in ("tong", "total"))
                )
            )
        ]
    return facts


def _resolve_return_ratio(service, document_id: str, q: str, return_spec: tuple[str, str, str]) -> AskResponse:
    _, denom_key, display_label = return_spec
    if "hop nhat" in q and "rieng" in q:
        return clarification("Hãy chọn một phạm vi: báo cáo riêng hoặc hợp nhất.", "multiple_scopes")
    if any(term in q for term in ["tang", "giam", "chenh lech", "so voi", "so sanh"]):
        return clarification(
            "Hiện chỉ tính tỷ số tài chính của một kỳ; chưa tính thay đổi tỷ số giữa hai kỳ.",
            "margin_comparison_unsupported",
        )
    all_facts = service.graph.get_facts(document_id)
    report = service.graph.get_report(document_id) or {}
    doc_std = report.get("accounting_standard")
    if doc_std not in {"tt99", "tt200"}:
        doc_std = infer_standard_from_facts(all_facts)

    num_facts = [f for f in all_facts if (f.statement, f.metric_code) == ("income", "60")]
    if not num_facts:
        return AskResponse(
            answer="Thiếu lợi nhuận sau thuế (mã 60) để tính chỉ số sinh lời.",
            evidence=[],
            mode="evidence",
            reason_code="missing_numerator",
        )
    if ("hop nhat" in q and num_facts[0].scope != "consolidated") or (
        "rieng" in q and num_facts[0].scope != "separate"
    ):
        return AskResponse(
            answer=f"Phạm vi câu hỏi không khớp báo cáo đã chọn. Đây là báo cáo {num_facts[0].scope}.",
            evidence=[],
            mode="evidence",
        )
    years = re.findall(r"\b20\d{2}\b", q)
    if len(set(years)) > 1:
        return clarification("Hãy chọn một năm cụ thể để tính ROA/ROE.", "multiple_periods")
    if re.search(r"quy\s*(iv|iii|ii|i|[1-4])\b", q):
        return clarification("Hiện chỉ tính ROA/ROE trên số liệu năm tài chính đầy đủ.", "quarter_required")
    yearly_nums = [f for f in num_facts if f.period_kind == "year"]
    if not yearly_nums:
        return clarification(
            "Báo cáo chỉ có số phát sinh theo quý; không tự quy đổi sang ROA/ROE cả năm.",
            "quarter_required",
        )
    if years:
        yearly_nums = [f for f in yearly_nums if str(f.period) == years[0]]
        if not yearly_nums:
            return AskResponse(
                answer="Không tìm thấy lợi nhuận sau thuế cả năm cho kỳ được yêu cầu.",
                evidence=[],
                mode="evidence",
            )
    if len({f.period_label for f in yearly_nums}) < len(yearly_nums):
        return AskResponse(
            answer="Có nhiều số liệu lợi nhuận sau thuế trùng kỳ; cần đối chiếu trước khi tính.",
            evidence=[],
            mode="evidence",
        )
    yearly_nums.sort(key=lambda f: f.period_label or "", reverse=True)
    num_fact = yearly_nums[0]
    target_year = num_fact.period
    if target_year is None:
        return AskResponse(
            answer="Dữ kiện lợi nhuận sau thuế thiếu năm tài chính.",
            evidence=[],
            mode="evidence",
            reason_code="incomplete_metadata",
        )

    if denom_key == "total_assets":
        denom_pool = _select_total_assets_facts(all_facts, doc_std)
    else:
        denom_pool = [f for f in all_facts if (f.statement, f.metric_code) == ("balance", "400")]
    denom_pool = [f for f in denom_pool if f.scope == num_fact.scope]
    end_candidates = [f for f in denom_pool if f.period_label == f"{target_year}-12-31"]
    if not end_candidates:
        end_candidates = [
            f
            for f in denom_pool
            if f.period == target_year and not (f.period_label or "").endswith("-01-01")
        ]
    if len(end_candidates) != 1:
        return AskResponse(
            answer=f"Thiếu hoặc trùng số dư cuối kỳ {target_year} để tính {display_label}.",
            evidence=[],
            mode="evidence",
            reason_code="missing_denominator",
        )
    end_fact = end_candidates[0]
    jan_starts = [f for f in denom_pool if f.period_label == f"{target_year}-01-01"]
    prev_ends = [f for f in denom_pool if f.period_label == f"{target_year - 1}-12-31"]
    start_candidates = jan_starts or prev_ends
    start_fact = start_candidates[0] if len(start_candidates) == 1 else None

    chosen = [num_fact, end_fact] + ([start_fact] if start_fact else [])
    evidence = []
    for fact in chosen:
        chunk = next((c for c in service.retriever.chunks if c.id == fact.chunk_id), None)
        if (
            chunk is None
            or chunk.document_id != document_id
            or chunk.page != fact.page
            or chunk.source != fact.source
        ):
            return AskResponse(
                answer="Không đối chiếu được dữ kiện với chunk nguồn. Cần nạp lại báo cáo.",
                evidence=[],
                mode="evidence",
                reason_code="invalid_provenance",
            )
        evidence.append(
            Evidence(
                chunk_id=chunk.id,
                source=chunk.source,
                page=chunk.page,
                text=chunk.text,
                score=1,
                graph_facts=[fact],
                document_id=document_id,
                source_url=f"/documents/{document_id}/file#page={chunk.page}",
                bbox=fact.bbox or chunk.bbox,
                extraction_method=fact.extraction_method,
            )
        )
        if not matches_numeric_source(fact, chunk):
            return AskResponse(
                answer="Giá trị không khớp chuỗi số trong bằng chứng đã lưu. Cần đối chiếu trước khi trả lời.",
                evidence=evidence,
                mode="evidence",
                reason_code="source_value_mismatch",
            )

    warnings = ["Kiểm tra khớp công thức không thay thế xác minh trang gốc."]
    if any(f.quality == "needs_review" for f in chosen):
        return AskResponse(
            answer="Số liệu không khớp kiểm tra kế toán. Cần đối chiếu nguồn trước khi kết luận.",
            evidence=evidence,
            mode="evidence",
            warnings=warnings,
        )
    try:
        if start_fact is not None:
            result = evaluate_formula(
                "f0 / avg(f1, f2) * 100",
                {"f0": num_fact, "f1": end_fact, "f2": start_fact},
                result_unit="%",
            )
            basis_step = (
                f"Dùng bình quân {end_fact.metric.lower()} giữa cuối kỳ ({end_fact.period_label}) "
                f"và đầu kỳ ({start_fact.period_label}) bằng Decimal: f0 / avg(f1, f2) * 100."
            )
        else:
            result = evaluate_formula(
                "f0 / f1 * 100",
                {"f0": num_fact, "f1": end_fact},
                result_unit="%",
            )
            basis_step = (
                f"Chỉ có 1 kỳ số dư ({end_fact.period_label}); tính {display_label} "
                f"theo số dư cuối kỳ thay cho bình quân đầu/cuối kỳ."
            )
            warnings.append(basis_step)
    except ValueError as exc:
        return AskResponse(answer=str(exc), evidence=evidence, mode="evidence", warnings=warnings)

    value = Decimal(result["value"])
    scope = "riêng" if num_fact.scope == "separate" else num_fact.scope
    refs = " ".join(f"[{i}]" for i in range(1, len(chosen) + 1))
    text = f"{display_label}: {decimal_vi(value)} %. Báo cáo {scope} {refs}.\n" + "\n".join(
        f"[{i}] {f.metric} — {f.period_label}: {number(f.value)} {f.unit} (trang PDF {f.page})."
        for i, f in enumerate(chosen, 1)
    ) + f"\nCông thức: {result['formula']} = {safe_quantize_str(value)} %"
    return AskResponse(
        answer=text,
        evidence=evidence,
        mode="calculation",
        warnings=warnings,
        answer_status="answered",
        reason_code="supported_calculation",
        steps=[
            f"Giới hạn dữ kiện trong báo cáo: {document_id}",
            basis_step,
            "Thực thi phép tính bằng Decimal cục bộ qua calculator.evaluate_formula.",
        ],
    )


def _resolve_single_factual(service, document_id, q, matches, ratio_spec, margin):
    if ratio_spec:
        intent = (ratio_spec[1], ratio_spec[2])
    else:
        intent = (matches[0][1], matches[0][2]) if matches else None
    if margin:
        # Only gross/net margins are implemented; do not silently map every margin to net.
        if not ({"20", "60"} & {code for _, statement, code in matches if statement == "income"}):
            return None
        intent = ("income", "20" if "gop" in q else "60")
    if not intent:
        return None
    if "hop nhat" in q and "rieng" in q:
        return clarification(
            "Hãy chọn một phạm vi: báo cáo riêng hoặc hợp nhất.", "multiple_scopes"
        )
    if (margin or ratio_spec) and any(
        term in q for term in ["tang", "giam", "chenh lech", "so voi", "so sanh"]
    ):
        return clarification(
            "Hiện chỉ tính tỷ số tài chính của một kỳ; chưa tính thay đổi tỷ số giữa hai kỳ.",
            "margin_comparison_unsupported",
        )
    all_facts = service.graph.get_facts(document_id)
    report = service.graph.get_report(document_id) or {}
    doc_std = report.get("accounting_standard")
    if doc_std not in {"tt99", "tt200"}:
        doc_std = infer_standard_from_facts(all_facts)
    if ratio_spec and doc_std in {"tt99", "tt200"}:
        mapped_num = resolve_code_for_standard(
            ratio_spec[1], ratio_spec[2], doc_std, source_standard="tt99"
        )
        mapped_den = resolve_code_for_standard(
            ratio_spec[1], ratio_spec[3], doc_std, source_standard="tt99"
        )
        if mapped_num is None or mapped_den is None:
            return AskResponse(
                answer="Chỉ tiêu tỷ số này không thuộc hệ thống mã chỉ tiêu của báo cáo hiện tại.",
                evidence=[],
                mode="evidence",
            )
        ratio_spec = (ratio_spec[0], mapped_num[0], mapped_num[1], mapped_den[1], ratio_spec[4])
        intent = mapped_num
    elif not ratio_spec and not margin and doc_std in {"tt99", "tt200"}:
        resolved_intent = resolve_code_for_standard(
            intent[0], intent[1], doc_std, source_standard="tt99"
        )
        if resolved_intent is None:
            return AskResponse(
                answer="Chỉ tiêu này không thuộc hệ thống mã chỉ tiêu của báo cáo hiện tại.",
                evidence=[],
                mode="evidence",
            )
        intent = resolved_intent
    facts = [f for f in all_facts if (f.statement, f.metric_code) == intent]
    if not facts and (
        intent == ("balance", "280")
        or (doc_std == "tt200" and intent == ("balance", "270"))
    ):
        facts = _select_total_assets_facts(all_facts, doc_std)
    if not facts:
        return AskResponse(
            answer="Chưa có số liệu trích xuất đủ chắc chắn cho chỉ tiêu này. Cần kiểm tra trang gốc.",
            evidence=[],
            mode="evidence",
            warnings=["Không dùng số OCR thiếu hoặc không hợp lệ để tính."],
        )
    if any(not f.period_label or f.period is None for f in facts):
        return AskResponse(
            answer="Dữ kiện chỉ tiêu thiếu kỳ; chưa thể chọn kỳ mới nhất hoặc kỳ được hỏi.",
            evidence=[],
            mode="evidence",
            reason_code="incomplete_metadata",
        )
    if ("hop nhat" in q and facts[0].scope != "consolidated") or (
        "rieng" in q and facts[0].scope != "separate"
    ):
        return AskResponse(
            answer="Phạm vi câu hỏi không khớp báo cáo đã chọn. Đây là báo cáo "
            + facts[0].scope
            + ".",
            evidence=[],
            mode="evidence",
        )
    years = re.findall(r"\b20\d{2}\b", q)
    quarters = re.findall(r"quy\s*(iv|iii|ii|i|[1-4])\b", q)
    quarter_values = {{"i": "1", "ii": "2", "iii": "3", "iv": "4"}.get(v, v) for v in quarters}
    if len(quarter_values) > 1:
        return clarification(
            "Chưa hỗ trợ so sánh khác quý. Hãy hỏi một quý hoặc so sánh cùng quý giữa hai năm.",
            "multiple_quarters",
        )
    quarter = re.search(r"quy\s*(iv|iii|ii|i|[1-4])\b", q)
    if quarter and any(term in q for term in ["ca nam", "toan nam"]):
        return clarification("Hãy chọn kỳ quý hoặc cả năm, không dùng đồng thời.", "mixed_periods")
    if (
        any(term in q for term in ["dau nam", "dau ky"])
        and "cuoi ky" in q
        and not any(term in q for term in ["so voi", "chenh lech", "so sanh", "tang", "giam"])
    ):
        return clarification(
            "Hãy chọn đầu kỳ hoặc cuối kỳ, hoặc nêu rõ phép so sánh.", "mixed_periods"
        )
    if quarter:
        quarter_value = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}.get(quarter[1], quarter[1])
        if all(f.period_kind == "instant" for f in facts):
            return clarification(
                "Chỉ tiêu là số dư tại ngày. Hãy ghi ngày cụ thể hoặc đầu năm/cuối kỳ.",
                "instant_requires_date",
            )
        facts = [f for f in facts if (f.period_label or "").endswith("Q" + quarter_value)]
    growth = any(
        term in q for term in ["tang", "giam", "so voi", "cung ky", "chenh lech", "so sanh"]
    )
    if not growth and len(set(years)) > 1:
        return clarification(
            "Hãy hỏi một kỳ hoặc nêu rõ yêu cầu so sánh hai kỳ.", "multiple_periods"
        )
    if years and not growth:
        if "dau nam" in q:
            year_set = set(years)
            prev_ends = {f"{int(y) - 1}-12-31" for y in year_set}
            facts = [
                f for f in facts if str(f.period) in year_set or f.period_label in prev_ends
            ]
        elif "dau ky" in q and len(set(years)) == 1:
            target_year = int(years[0])
            prev_end = f"{target_year - 1}-12-31"
            facts = [
                f for f in facts if str(f.period) == str(target_year) or f.period_label == prev_end
            ]
        else:
            facts = [f for f in facts if str(f.period) in years]
    if not facts:
        return AskResponse(
            answer="Không tìm thấy chỉ tiêu đúng kỳ được yêu cầu trong báo cáo này.",
            evidence=[],
            mode="evidence",
        )
    if (
        not quarter
        and any(f.period_kind == "quarter" for f in facts)
        and (years or "ca nam" in q or "toan nam" in q)
    ):
        return clarification(
            "Báo cáo chỉ có số phát sinh theo quý, không phải cả năm. "
            "Hãy ghi rõ quý cần hỏi; không dùng số một quý thay cho số cả năm.",
            "quarter_required",
        )
    dates = re.findall(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b", q)
    if dates and any(f.period_kind != "instant" for f in facts):
        return clarification(
            "Chỉ tiêu phát sinh cần kỳ báo cáo, không phải một ngày. Hãy ghi rõ quý.",
            "period_not_date",
        )
    if dates:
        wanted = {f"{int(y):04d}-{int(m):02d}-{int(d):02d}" for d, m, y in dates}
        if len(wanted) != (2 if growth else 1):
            return clarification(
                "Hãy nêu đúng một ngày để tra số dư hoặc hai ngày để so sánh.",
                "ambiguous_dates",
            )
        facts = [f for f in facts if f.period_label in wanted]
    if growth and len(set(years)) == 2 and not dates:
        facts = [f for f in facts if str(f.period) in years]
    elif growth and len(set(years)) == 1 and not dates:
        target_year = int(years[0])
        facts = [f for f in facts if f.period is not None and f.period <= target_year]
    if not facts:
        return AskResponse(
            answer="Không có số liệu đúng ngày yêu cầu.", evidence=[], mode="evidence"
        )
    # Any ambiguous duplicate at the same period must be resolved, not selected arbitrarily.
    period_counts = {
        p: sum(f.period_label == p for f in facts) for p in {f.period_label for f in facts}
    }
    if any(count > 1 for count in period_counts.values()):
        return AskResponse(
            answer="Có nhiều số liệu cùng chỉ tiêu và kỳ; cần đối chiếu trước khi trả lời.",
            evidence=[],
            mode="evidence",
        )
    facts.sort(key=lambda f: f.period_label or "", reverse=True)
    if (
        intent != ("cashflow", "60")
        and not growth
        and not margin
        and not ratio_spec
        and any(term in q for term in ["dau nam", "dau ky"])
    ):
        if any(f.period_kind != "instant" for f in facts):
            return AskResponse(
                answer="Chỉ tiêu này là số phát sinh trong kỳ, không phải số dư đầu kỳ.",
                evidence=[],
                mode="evidence",
            )
        # Beginning of year accepts Jan 1 (or prior Dec 31 if Jan 1 is absent).
        if "dau nam" in q:
            jan_ones = [f for f in facts if (f.period_label or "").endswith("-01-01")]
            if jan_ones:
                facts = jan_ones
            else:
                facts = [f for f in facts if (f.period_label or "").endswith("-12-31")]
        elif "dau ky" in q and years and len(facts) < 2:
            facts = []
        if not facts:
            return AskResponse(
                answer="Không có số dư đầu năm trong dữ liệu.", evidence=[], mode="evidence"
            )
        facts.sort(key=lambda f: f.period_label or "")
    chosen = facts[:2] if growth else facts[:1]
    if growth and len(set(years)) > 2:
        return clarification("Hiện chỉ so sánh hai kỳ trong một lần hỏi.", "too_many_periods")
    if growth and years and not set(years).issubset({str(f.period) for f in chosen}):
        return AskResponse(
            answer="Không đủ các năm cần so sánh trong báo cáo.", evidence=[], mode="evidence"
        )
    if growth and len(set(years)) == 1 and str(chosen[0].period) != years[0]:
        return clarification(
            "Không có đủ dữ liệu để lấy năm yêu cầu làm kỳ so sánh mới.", "wrong_target_year"
        )
    if growth and len(set(years)) == 2 and "so voi" in q and years[0] != str(chosen[0].period):
        return clarification(
            "Hiện tính kỳ mới so với kỳ cũ. Hãy đặt kỳ mới trước trong câu hỏi.",
            "reverse_comparison",
        )
    if margin:
        revenue = [
            f
            for f in all_facts
            if f.statement == "income"
            and f.metric_code == "10"
            and f.period_label == chosen[0].period_label
        ]
        if len(revenue) != 1:
            return AskResponse(
                answer="Thiếu doanh thu cùng kỳ để tính biên lợi nhuận.",
                evidence=[],
                mode="evidence",
            )
        chosen = [chosen[0], revenue[0]]
    elif ratio_spec:
        _, r_stmt, _, den_code, _ = ratio_spec
        denom = [
            f
            for f in all_facts
            if f.statement == r_stmt
            and f.metric_code == den_code
            and f.period_label == chosen[0].period_label
        ]
        if not denom and r_stmt == "balance" and den_code in {"280", "270"}:
            denom = [
                f
                for f in _select_total_assets_facts(all_facts, doc_std)
                if f.period_label == chosen[0].period_label
            ]
        if len(denom) != 1:
            return AskResponse(
                answer="Thiếu chỉ tiêu mẫu số cùng kỳ để tính tỷ số tài chính.",
                evidence=[],
                mode="evidence",
            )
        chosen = [chosen[0], denom[0]]
    evidence = []
    for fact in chosen:
        chunk = next((c for c in service.retriever.chunks if c.id == fact.chunk_id), None)
        if (
            chunk is None
            or chunk.document_id != document_id
            or chunk.page != fact.page
            or chunk.source != fact.source
        ):
            return AskResponse(
                answer="Không đối chiếu được dữ kiện với chunk nguồn. Cần nạp lại báo cáo.",
                evidence=[],
                mode="evidence",
                reason_code="invalid_provenance",
            )
        evidence.append(
            Evidence(
                chunk_id=chunk.id,
                source=chunk.source,
                page=chunk.page,
                text=chunk.text,
                score=1,
                graph_facts=[fact],
                document_id=document_id,
                source_url=f"/documents/{document_id}/file#page={chunk.page}",
                bbox=fact.bbox or chunk.bbox,
                extraction_method=chunk.extraction_method,
            )
        )
        if not matches_numeric_source(fact, chunk):
            return AskResponse(
                answer="Giá trị không khớp chuỗi số trong bằng chứng đã lưu. "
                "Cần đối chiếu và nạp lại tài liệu trước khi trả lời.",
                evidence=evidence,
                mode="evidence",
                reason_code="source_value_mismatch",
            )
    warnings = ["Kiểm tra khớp công thức không thay thế xác minh trang gốc."]
    if any(e.extraction_method == "ocr" for e in evidence):
        warnings.append("Số liệu được nhận dạng bằng OCR, có thể đọc sai chữ hoặc số.")
    if not years and not dates and not any(term in q for term in ["dau nam", "dau ky"]):
        warnings.append("Chưa chỉ định kỳ cụ thể: dùng kỳ mới nhất phù hợp trong báo cáo.")
    if any(
        not f.unit
        or f.scope not in {"separate", "consolidated"}
        or not f.period_label
        or f.period is None
        or f.period_kind not in {"instant", "quarter", "half_year", "nine_months", "year"}
        or not Decimal(str(f.value)).is_finite()
        for f in chosen
    ):
        return AskResponse(
            answer="Dữ kiện thiếu đơn vị, kỳ hoặc phạm vi đã xác định; chưa đủ điều kiện trả số.",
            evidence=evidence,
            mode="evidence",
            reason_code="incomplete_metadata",
            warnings=warnings,
        )
    if any(f.quality == "needs_review" for f in chosen):
        return AskResponse(
            answer="Số liệu không khớp kiểm tra kế toán. Cần đối chiếu nguồn trước khi kết luận.",
            evidence=evidence,
            mode="evidence",
            warnings=warnings,
        )
    scope = "riêng" if chosen[0].scope == "separate" else chosen[0].scope
    if growth or margin or ratio_spec:
        if len(chosen) != 2:
            return AskResponse(
                answer="Chưa đủ hai kỳ để tính tăng trưởng.", evidence=evidence, mode="evidence"
            )
        operation = (
            "ratio"
            if (margin or ratio_spec)
            else (
                "difference"
                if "chenh lech" in q and "%" not in q and "phan tram" not in q
                else "growth"
            )
        )
        try:
            result = calculate(operation, *chosen)
        except ValueError as exc:
            return AskResponse(
                answer=str(exc), evidence=evidence, mode="evidence", warnings=warnings
            )
        value = Decimal(result["value"])
        label = (
            "Biên lợi nhuận"
            if margin
            else (
                ratio_spec[4]
                if ratio_spec
                else ("Chênh lệch" if operation == "difference" else "Thay đổi")
            )
        )
        metric_label = chosen[0].metric.lower()
        if margin:
            metric_label = metric_label.removeprefix("lợi nhuận ")
        prefix = label if ratio_spec else f"{label} {metric_label}"
        text = (
            f"{prefix}: {decimal_vi(value)} {result['unit']}. "
            f"Báo cáo {scope} [1] [2].\n"
        )
        text += "\n".join(
            f"[{i}] {f.metric} — {f.period_label}: {number(f.value)} {f.unit} (trang PDF {f.page})."
            for i, f in enumerate(chosen, 1)
        )
        text += (
            "\nCông thức: "
            + result["formula"]
            + " = "
            + safe_quantize_str(value)
            + " "
            + result["unit"]
        )
        return AskResponse(answer=text, evidence=evidence, mode="calculation", warnings=warnings)
    f = chosen[0]
    converted = (
        f" (≈ {decimal_vi(Decimal(str(f.value)) / Decimal(10**9), 3)} tỷ đồng)"
        if f.unit in {"VND", "đồng"}
        else ""
    )
    code_part = f" (mã {f.metric_code})" if f.metric_code else ""
    ans_line = (
        f"{f.metric}{code_part} — {f.period_label}, báo cáo {scope}: {number(f.value)} {f.unit}"
        f"{converted} [1]. Trang PDF {f.page}."
    )
    # Include quick opening/prior comparison when comparative fact resides in the same table chunk.
    same_chunk_older = sorted(
        (
            cand
            for cand in all_facts
            if cand.id != f.id
            and (cand.statement, cand.metric_code) == (f.statement, f.metric_code)
            and cand.scope == f.scope
            and cand.chunk_id == f.chunk_id
            and (cand.period_label or "") < (f.period_label or "")
            and cand.quality != "needs_review"
            and cand.unit == f.unit
        ),
        key=lambda item: item.period_label or "",
        reverse=True,
    )
    if same_chunk_older:
        from .metric_linking import _format_quick_comparison

        comp_fact = same_chunk_older[0]
        comp_chunk = evidence[0]
        if matches_numeric_source(comp_fact, next(c for c in service.retriever.chunks if c.id == f.chunk_id)):
            comp_txt = _format_quick_comparison(f, comp_fact, "[1]")
            if comp_txt:
                comp_chunk.graph_facts.append(comp_fact)
                ans_line = f"{ans_line}\n{comp_txt}"

    return AskResponse(
        answer=ans_line,
        evidence=evidence,
        mode="structured",
        warnings=warnings,
    )


def _normalize_intent_period(raw_period: str) -> str:
    text = str(raw_period).strip()
    if m := re.fullmatch(r"((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})", text):
        return f"{int(m.group(3)):02d}/{int(m.group(2)):02d}/{m.group(1)}"
    if m := re.fullmatch(r"((?:19|20)\d{2})-Q([1-4])", text, re.IGNORECASE):
        return f"Q{m.group(2)}/{m.group(1)}"
    return text


def _resolve_ratio_intent_payload(
    service,
    document_id: str,
    *,
    statement: str,
    metric_code: str,
    denom_statement: str,
    denom_code: str,
    periods: list[str],
    scope: str | None,
    scope_text: str,
    result_unit: str | None = None,
) -> AskResponse | None:
    report = service.graph.get_report(document_id) or {}
    all_facts = service.graph.get_facts(document_id)
    doc_std = report.get("accounting_standard")
    if doc_std not in {"tt99", "tt200"}:
        doc_std = infer_standard_from_facts(all_facts)

    # Map to canonical TT99 codes first to check built-in ratio/return/margin intents.
    tt99_num = (
        resolve_code_for_standard(statement, metric_code, "tt99", source_standard="tt200")
        if doc_std == "tt200"
        else (statement, metric_code)
    ) or (statement, metric_code)
    tt99_den = (
        resolve_code_for_standard(denom_statement, denom_code, "tt99", source_standard="tt200")
        if doc_std == "tt200"
        else (denom_statement, denom_code)
    ) or (denom_statement, denom_code)

    period_part = _normalize_intent_period(periods[0]) if periods else ""
    if tt99_num == ("income", "60") and tt99_den[0] == "balance":
        if tt99_den[1] in {"280", "270", "440"}:
            return _resolve_return_ratio(
                service,
                f"roa {period_part} {scope_text}".strip(),
                document_id,
                denom_key="total_assets",
                display_label="ROA (LNST / Tổng tài sản bình quân)",
            )
        if tt99_den[1] == "400":
            return _resolve_return_ratio(
                service,
                f"roe {period_part} {scope_text}".strip(),
                document_id,
                denom_key="equity",
                display_label="ROE (LNST / Vốn chủ sở hữu bình quân)",
            )

    ratio_label: str | None = None
    default_unit = "%"
    if tt99_num[0] == "income" and tt99_den == ("income", "10"):
        if tt99_num[1] == "20":
            ratio_label = "Biên lợi nhuận gộp"
        elif tt99_num[1] == "60":
            ratio_label = "Biên lợi nhuận sau thuế"
    elif tt99_num[0] == tt99_den[0]:
        for _r_phrase, r_stmt, r_num, r_den, r_label in RATIO_INTENTS:
            if (r_stmt, r_num, r_den) == (tt99_num[0], tt99_num[1], tt99_den[1]):
                ratio_label = r_label
                if "thanh toán" in r_label.lower():
                    default_unit = "lần"
                break

    # Generic deterministic two-fact ratio fallback for any valid coded pair in the report.
    eff_num = (
        resolve_code_for_standard(statement, metric_code, doc_std, source_standard=doc_std)
        if doc_std in {"tt99", "tt200"}
        else (statement, metric_code)
    ) or (statement, metric_code)
    eff_den = (
        resolve_code_for_standard(denom_statement, denom_code, doc_std, source_standard=doc_std)
        if doc_std in {"tt99", "tt200"}
        else (denom_statement, denom_code)
    ) or (denom_statement, denom_code)

    num_pool = [f for f in all_facts if (f.statement, f.metric_code) == eff_num]
    den_pool = [f for f in all_facts if (f.statement, f.metric_code) == eff_den]
    if scope in {"separate", "consolidated"}:
        num_pool = [f for f in num_pool if f.scope == scope]
        den_pool = [f for f in den_pool if f.scope == scope]
    if periods:
        num_pool = [f for f in num_pool if _fact_matches_intent_period(f, periods[0])]
    if not num_pool or not den_pool:
        return None
    num_pool.sort(key=lambda f: f.period_label or "", reverse=True)
    target_period = num_pool[0].period_label
    same_num = [f for f in num_pool if f.period_label == target_period]
    same_den = [f for f in den_pool if f.period_label == target_period]
    if len(same_num) != 1 or len(same_den) != 1:
        return None
    chosen = [same_num[0], same_den[0]]
    if any(
        f.quality == "needs_review"
        or not f.unit
        or f.scope not in {"separate", "consolidated"}
        or not Decimal(str(f.value)).is_finite()
        for f in chosen
    ):
        return None
    chunk_map = {c.id: c for c in service.retriever.chunks}
    evidence: list[Evidence] = []
    for fact in chosen:
        chunk = chunk_map.get(fact.chunk_id)
        if (
            chunk is None
            or chunk.document_id != document_id
            or chunk.page != fact.page
            or chunk.source != fact.source
            or not matches_numeric_source(fact, chunk)
        ):
            return None
        evidence.append(
            Evidence(
                chunk_id=chunk.id,
                source=chunk.source,
                page=chunk.page,
                text=chunk.text,
                score=1.0,
                graph_facts=[fact],
                document_id=document_id,
                source_url=f"/documents/{document_id}/file#page={chunk.page}",
                bbox=fact.bbox or chunk.bbox,
                extraction_method=chunk.extraction_method,
            )
        )
    req_unit = str(result_unit or default_unit).strip()
    is_times = fold(req_unit) in {"lan", "x", "times"}
    target_unit = "lần" if is_times else "%"
    expr = "f0 / f1" if is_times else "f0 / f1 * 100"
    try:
        calc = evaluate_formula(
            expr,
            {"f0": chosen[0], "f1": chosen[1]},
            result_unit=target_unit,
        )
    except ValueError:
        return None
    val = Decimal(calc["value"])
    scope_vi = "riêng" if chosen[0].scope == "separate" else chosen[0].scope
    title = ratio_label or f"Tỷ số {chosen[0].metric} / {chosen[1].metric}"
    ans_text = (
        f"{title}: {decimal_vi(val)} {target_unit}. "
        f"Báo cáo {scope_vi} [1] [2].\n"
        + "\n".join(
            f"[{i}] {f.metric} — {f.period_label}: {number(f.value)} {f.unit} (trang PDF {f.page})."
            for i, f in enumerate(chosen, 1)
        )
        + f"\nCông thức: {calc['formula']} = {safe_quantize_str(val)} {target_unit}"
    )
    return AskResponse(
        answer=ans_text,
        evidence=evidence,
        mode="calculation",
        warnings=["Kiểm tra khớp công thức không thay thế xác minh trang gốc."],
    )


def _canonicalize_intent_period(raw_period: str) -> tuple[str, tuple[str, ...]]:
    """Map an intent period string (ISO date, DD/MM/YYYY, Qn/YYYY, 6TYYYY, YYYY) to canonical labels."""
    text = str(raw_period).strip()
    if m := re.fullmatch(r"((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})", text):
        iso = f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        return iso, (iso,)
    if m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})", text):
        iso = f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
        return iso, (iso,)
    if m := re.fullmatch(r"((?:19|20)\d{2})-Q([1-4])", text, re.IGNORECASE):
        y, qn = int(m.group(1)), int(m.group(2))
        q_end = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}[qn]
        return f"{y}-Q{qn}", (f"{y}-Q{qn}", f"{y}-{q_end}")
    if m := re.fullmatch(r"Q([1-4])\s*[/\-]?\s*((?:19|20)\d{2})", text, re.IGNORECASE):
        qn, y = int(m.group(1)), int(m.group(2))
        q_end = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}[qn]
        return f"{y}-Q{qn}", (f"{y}-Q{qn}", f"{y}-{q_end}")
    if m := re.fullmatch(r"(?:6T|H1)\s*[/\-]?\s*((?:19|20)\d{2})|((?:19|20)\d{2})-(?:6T|H1)", text, re.IGNORECASE):
        y = int(m.group(1) or m.group(2))
        return f"{y}-H1", (f"{y}-H1", f"{y}-Q2", f"{y}-06-30")
    if m := re.fullmatch(r"(?:9T|9M)\s*[/\-]?\s*((?:19|20)\d{2})|((?:19|20)\d{2})-(?:9T|9M)", text, re.IGNORECASE):
        y = int(m.group(1) or m.group(2))
        return f"{y}-9M", (f"{y}-9M", f"{y}-Q3", f"{y}-09-30")
    if re.fullmatch(r"(?:19|20)\d{2}", text):
        return text, (text, f"{text}-12-31")
    return text, (text,)


def _fact_matches_intent_period(fact, raw_period: str) -> bool:
    canon, candidates = _canonicalize_intent_period(raw_period)
    if (fact.period_label or "") in candidates:
        return True
    if canon.isdigit() and str(fact.period) == canon and not (fact.period_label or "").endswith("-01-01"):
        return fact.period_kind in {"year", "instant"}
    return False


def answer_from_intent_payload(service, document_id: str, payload: dict) -> AskResponse | None:
    """Resolve a Colab-parsed structured intent dict directly on FinancialFacts & calculator.py (no synthetic_q)."""
    statement = payload.get("statement")
    metric_code = payload.get("metric_code")
    operation = payload.get("operation", "lookup")
    if not statement or not metric_code:
        return None
    raw_periods = [str(p).strip() for p in (payload.get("periods") or []) if p and str(p).strip()]
    scope = payload.get("scope")
    scope_text = "rieng" if scope == "separate" else ("hop nhat" if scope == "consolidated" else "")

    if operation == "ratio":
        denom_code = (
            payload.get("denominator_metric_code")
            or payload.get("right_metric_code")
            or ("10" if statement == "income" and str(metric_code) in {"20", "30", "60"} else None)
        )
        denom_stmt = (
            payload.get("denominator_statement")
            or payload.get("right_statement")
            or statement
        )
        if not denom_code:
            return None
        return _resolve_ratio_intent_payload(
            service,
            document_id,
            statement=str(statement),
            metric_code=str(metric_code),
            denom_statement=str(denom_stmt),
            denom_code=str(denom_code),
            periods=raw_periods,
            scope=scope,
            scope_text=scope_text,
            result_unit=payload.get("result_unit") or payload.get("unit"),
        )

    if operation not in {"lookup", "growth", "difference"}:
        return None

    all_facts = service.graph.get_facts(document_id)
    if not all_facts:
        return None
    report = service.graph.get_report(document_id) or {}
    doc_std = report.get("accounting_standard")
    if doc_std not in {"tt99", "tt200"}:
        doc_std = infer_standard_from_facts(all_facts)

    stmt_str, code_str = str(statement), str(metric_code)
    target_pair = (
        resolve_code_for_standard(stmt_str, code_str, doc_std, source_standard="tt99")
        if doc_std in {"tt99", "tt200"}
        else (stmt_str, code_str)
    ) or (stmt_str, code_str)

    pool = [f for f in all_facts if (f.statement, str(f.metric_code)) == target_pair]
    if not pool and (stmt_str, code_str) != target_pair:
        pool = [f for f in all_facts if (f.statement, str(f.metric_code)) == (stmt_str, code_str)]
    if not pool and stmt_str == "balance" and code_str in {"280", "270"}:
        pool = _select_total_assets_facts(all_facts, doc_std)
    if not pool:
        return None

    available_scopes = {f.scope for f in pool if f.scope in {"separate", "consolidated"}}
    if scope in {"separate", "consolidated"}:
        pool = [f for f in pool if f.scope == scope]
    elif "consolidated" in available_scopes:
        pool = [f for f in pool if f.scope == "consolidated"]
    if not pool:
        return None

    if any(
        not f.unit
        or not f.period_label
        or f.period is None
        or f.period_kind not in {"instant", "quarter", "half_year", "nine_months", "year"}
        or f.scope not in {"separate", "consolidated"}
        or f.quality == "needs_review"
        or not Decimal(str(f.value)).is_finite()
        for f in pool
    ):
        # Filter out invalid facts if valid ones exist for requested period; else stop
        pool = [
            f
            for f in pool
            if f.unit
            and f.period_label
            and f.period is not None
            and f.period_kind in {"instant", "quarter", "half_year", "nine_months", "year"}
            and f.scope in {"separate", "consolidated"}
            and f.quality != "needs_review"
            and Decimal(str(f.value)).is_finite()
        ]
        if not pool:
            return None

    pool.sort(key=lambda f: f.period_label or "", reverse=True)
    chunk_map = {c.id: c for c in service.retriever.chunks}

    def _build_verified_ev(fact_obj) -> Evidence | None:
        ch = chunk_map.get(fact_obj.chunk_id)
        if (
            ch is None
            or ch.document_id != document_id
            or ch.page != fact_obj.page
            or ch.source != fact_obj.source
            or not matches_numeric_source(fact_obj, ch)
        ):
            return None
        return Evidence(
            chunk_id=ch.id,
            source=ch.source,
            page=ch.page,
            text=ch.text,
            score=1.0,
            graph_facts=[fact_obj],
            document_id=document_id,
            source_url=f"/documents/{document_id}/file#page={ch.page}",
            bbox=fact_obj.bbox or ch.bbox,
            extraction_method=fact_obj.extraction_method or ch.extraction_method,
        )

    if operation == "lookup":
        matched = (
            [f for f in pool if _fact_matches_intent_period(f, raw_periods[0])]
            if raw_periods
            else pool[:1]
        )
        if not matched:
            return None
        top_lbl = matched[0].period_label
        same_lbl = [f for f in matched if f.period_label == top_lbl]
        if len({round(float(f.value), 4) for f in same_lbl}) > 1:
            return None
        f = same_lbl[0]
        ev = _build_verified_ev(f)
        if ev is None:
            return None
        scope_vi = "riêng" if f.scope == "separate" else f.scope
        converted = (
            f" (≈ {decimal_vi(Decimal(str(f.value)) / Decimal(10**9), 3)} tỷ đồng)"
            if f.unit in {"VND", "đồng"}
            else ""
        )
        warnings = ["Kiểm tra khớp công thức không thay thế xác minh trang gốc."]
        if not raw_periods:
            warnings.append("Chưa chỉ định kỳ cụ thể: dùng kỳ mới nhất phù hợp trong báo cáo.")
        return AskResponse(
            answer=(
                f"{f.metric} — {f.period_label}, báo cáo {scope_vi}: "
                f"{number(f.value)} {f.unit}{converted} [1]. Trang PDF {f.page}."
            ),
            evidence=[ev],
            mode="structured",
            warnings=warnings,
        )

    # operation in {"growth", "difference"}
    if len(raw_periods) >= 2:
        p1 = [f for f in pool if _fact_matches_intent_period(f, raw_periods[0])]
        p2 = [f for f in pool if _fact_matches_intent_period(f, raw_periods[1])]
        if not p1 or not p2:
            return None
        pair = sorted([p1[0], p2[0]], key=lambda f: f.period_label or "", reverse=True)
    elif len(raw_periods) == 1:
        p1 = [f for f in pool if _fact_matches_intent_period(f, raw_periods[0])]
        if not p1:
            return None
        newer = p1[0]
        older_cands = [
            f
            for f in pool
            if (f.period_label or "") < (newer.period_label or "")
            and f.period_kind == newer.period_kind
        ]
        if not older_cands:
            return None
        pair = [newer, older_cands[0]]
    else:
        if len(pool) < 2:
            return None
        pair = [pool[0], pool[1]]

    left_f, right_f = pair[0], pair[1]
    ev_left = _build_verified_ev(left_f)
    ev_right = _build_verified_ev(right_f)
    if ev_left is None or ev_right is None:
        return None
    try:
        calc = calculate(operation, left_f, right_f)
    except ValueError:
        return None
    val = Decimal(calc["value"])
    scope_vi = "riêng" if left_f.scope == "separate" else left_f.scope
    label_prefix = "Chênh lệch" if operation == "difference" else "Thay đổi"
    text = (
        f"{label_prefix} {left_f.metric.lower()}: {decimal_vi(val)} {calc['unit']}. "
        f"Báo cáo {scope_vi} [1] [2].\n"
        f"[1] {left_f.metric} — {left_f.period_label}: {number(left_f.value)} {left_f.unit} (trang PDF {left_f.page}).\n"
        f"[2] {right_f.metric} — {right_f.period_label}: {number(right_f.value)} {right_f.unit} (trang PDF {right_f.page}).\n"
        f"Công thức: {calc['formula']} = {safe_quantize_str(val)} {calc['unit']}"
    )
    return AskResponse(
        answer=text,
        evidence=[ev_left, ev_right],
        mode="calculation",
        warnings=["Kiểm tra khớp công thức không thay thế xác minh trang gốc."],
    )


_TABLE_CHART_STOPWORDS = frozenset(
    {
        "la",
        "bao",
        "nhieu",
        "cho",
        "biet",
        "gia",
        "tri",
        "chi",
        "tieu",
        "cua",
        "trong",
        "bang",
        "bieu",
        "do",
        "thuyet",
        "minh",
        "nam",
        "quy",
        "ky",
        "tai",
        "ngay",
        "so",
        "lieu",
        "muc",
        "rieng",
        "hop",
        "nhat",
        "cao",
    }
)


def structured_table_or_chart_answer(
    service, question: str, document_id: str | None
) -> AskResponse | None:
    """Direct lookup over unverified/ocr_unverified table & chart facts when unique."""
    if not document_id:
        return None
    q = re.sub(r"\b((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\b", r"\3/\2/\1", fold(question))
    if any(term in q for term in _QUALITATIVE_TERMS):
        return None
    if any(
        term in q
        for term in [
            "tang ",
            "giam ",
            "tang giam",
            "chenh lech",
            "so voi",
            "so sanh",
            "ty le",
            "ty trong",
            "ty suat",
            "he so",
            "bien ",
            "phan tram",
            "%",
        ]
    ):
        return None
    if "hop nhat" in q and "rieng" in q:
        return clarification(
            "Hãy chọn một phạm vi: báo cáo riêng hoặc hợp nhất.", "multiple_scopes"
        )

    facts = [
        f
        for f in service.graph.get_facts(document_id)
        if f.statement in {"table", "chart"} and f.quality != "needs_review"
    ]
    if not facts:
        return None

    q_clean = re.sub(r"\b\d{1,2}/\d{1,2}/20\d{2}\b", " ", q)
    q_clean = re.sub(r"\bquy\s*(iv|iii|ii|i|[1-4])\b", " ", q_clean)
    q_clean = re.sub(r"\b20\d{2}\b", " ", q_clean)
    q_tokens = {
        tok
        for tok in re.findall(r"\w+", q_clean)
        if len(tok) >= 2 and tok not in _TABLE_CHART_STOPWORDS
    }
    if not q_tokens:
        return None

    scored: list[tuple[float, int, Any]] = []
    for fact in facts:
        m_fold = re.sub(r"\s+", " ", fold(fact.metric)).strip()
        if not m_fold:
            continue
        m_tokens = {tok for tok in re.findall(r"\w+", m_fold) if len(tok) >= 2}
        if not m_tokens:
            continue
        overlap = len(m_tokens & q_tokens)
        recall = overlap / len(m_tokens)
        exact_sub = bool(re.search(r"\b" + re.escape(m_fold) + r"\b", q))
        if not exact_sub and (recall < 0.75 or overlap < 2):
            continue
        # Require extra alignment or high precision so generic metrics don't swallow whole queries.
        precision = overlap / len(q_tokens)
        score = (1.5 if exact_sub else 0.0) + recall + 0.35 * precision
        scored.append((score, len(m_tokens), fact))

    if not scored:
        return None

    max_score = max(item[0] for item in scored)
    best_group = [item[2] for item in scored if item[0] >= max_score - 0.15]
    distinct_metrics = {re.sub(r"\s+", " ", fold(f.metric)).strip() for f in best_group}
    if len(distinct_metrics) > 1:
        # Prefer exact longest metric phrase match if one uniquely contains the others.
        exact_longest = max(distinct_metrics, key=len)
        if all(other in exact_longest for other in distinct_metrics):
            best_group = [
                f
                for f in best_group
                if re.sub(r"\s+", " ", fold(f.metric)).strip() == exact_longest
            ]
        else:
            return clarification(
                "Có nhiều chỉ tiêu tương tự trong bảng thuyết minh/biểu đồ; hãy nêu chính xác tên chỉ tiêu.",
                "ambiguous_table_fact",
            )

    # Filter by requested scope / period if present.
    if "hop nhat" in q:
        best_group = [f for f in best_group if f.scope == "consolidated"]
    elif "rieng" in q:
        best_group = [f for f in best_group if f.scope == "separate"]
    if not best_group:
        return None

    years = re.findall(r"\b20\d{2}\b", q)
    quarter = re.search(r"quy\s*(iv|iii|ii|i|[1-4])\b", q)
    dates = re.findall(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b", q)
    if years:
        best_group = [
            f
            for f in best_group
            if (f.period is not None and str(f.period) in years)
            or any(y in (f.period_label or "") for y in years)
        ]
    if quarter:
        q_num = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}.get(quarter[1], quarter[1])
        best_group = [f for f in best_group if (f.period_label or "").endswith("Q" + q_num)]
    if dates:
        wanted = {f"{int(y):04d}-{int(m):02d}-{int(d):02d}" for d, m, y in dates}
        best_group = [f for f in best_group if f.period_label in wanted]
    if not best_group:
        return None

    if len(best_group) > 1:
        period_labels = {f.period_label or str(f.period or "") for f in best_group}
        # Disambiguate distinct chronological periods ONLY when period tags are uniquely orderable.
        orderable = re.compile(r"^(?:(?:19|20)\d{2}(?:-(?:Q[1-4]|H[12]|9M|\d{2}-\d{2}))?)$")
        if (
            not years
            and not quarter
            and not dates
            and len(period_labels) == len(best_group)
            and all(orderable.fullmatch(lbl) for lbl in period_labels)
        ):
            best_group.sort(key=lambda f: f.period_label or "", reverse=True)
            chosen_fact = best_group[0]
        else:
            return clarification(
                "Có nhiều dòng khớp chỉ tiêu trong bảng thuyết minh/biểu đồ; hãy nêu rõ kỳ hoặc bảng cần tra.",
                "ambiguous_table_fact",
            )
    else:
        chosen_fact = best_group[0]

    chunk = next((c for c in service.retriever.chunks if c.id == chosen_fact.chunk_id), None)
    if (
        chunk is None
        or chunk.document_id != document_id
        or chunk.page != chosen_fact.page
        or chunk.source != chosen_fact.source
    ):
        return AskResponse(
            answer="Không đối chiếu được dữ kiện với chunk nguồn. Cần nạp lại báo cáo.",
            evidence=[],
            mode="evidence",
            reason_code="invalid_provenance",
        )
    if not math.isfinite(chosen_fact.value) or not Decimal(str(chosen_fact.value)).is_finite():
        return AskResponse(
            answer="Số liệu không hữu hạn; cần đối chiếu trang gốc.",
            evidence=[],
            mode="evidence",
            answer_status="insufficient_evidence",
            reason_code="incomplete_metadata",
        )

    evidence = [
        Evidence(
            chunk_id=chunk.id,
            source=chunk.source,
            page=chunk.page,
            text=chunk.text,
            score=1.0,
            graph_facts=[chosen_fact],
            document_id=document_id,
            source_url=f"/documents/{document_id}/file#page={chunk.page}",
            bbox=chosen_fact.bbox or chunk.bbox,
            extraction_method=chosen_fact.extraction_method,
        )
    ]
    status_tag = chosen_fact.quality or "unverified"
    warnings = [
        (
            "Số liệu trích từ bảng thuyết minh/biểu đồ (unverified/ocr_unverified), "
            "chưa qua đối chiếu đẳng thức kế toán Thông tư 200/99; cần đối chiếu PDF gốc."
        )
    ]
    unit_part = f" {chosen_fact.unit}" if chosen_fact.unit else ""
    period_part = f" — {chosen_fact.period_label}" if chosen_fact.period_label else ""
    source_kind = "biểu đồ" if chosen_fact.statement == "chart" else "bảng thuyết minh"
    return AskResponse(
        answer=(
            f"{chosen_fact.metric}{period_part} ({source_kind}, trạng thái {status_tag}): "
            f"{number(chosen_fact.value)}{unit_part} [1]. Trang PDF {chosen_fact.page}."
        ),
        evidence=evidence,
        mode="structured",
        warnings=warnings,
        answer_status="answered",
        reason_code="supported_table_or_chart_fact",
        steps=[
            f"Giới hạn dữ kiện bảng thuyết minh/biểu đồ trong báo cáo: {document_id}",
            f"Khớp duy nhất chỉ tiêu '{chosen_fact.metric}' ({chosen_fact.statement}, quality={status_tag}).",
            "Gắn trích dẫn bbox cấp ô/dữ kiện kèm cảnh báo chưa kiểm toán kế toán.",
        ],
    )


def detect_multi_document_targets(
    service,
    question: str,
    explicit_doc_ids: list[str] | None = None,
) -> list[str] | None:
    """Detect whether a query targets >= 2 indexed reports (multi-company or time series)."""
    if explicit_doc_ids:
        unique_ids: list[str] = []
        for doc_id in explicit_doc_ids:
            if doc_id and doc_id not in unique_ids:
                unique_ids.append(doc_id)
        return unique_ids if len(unique_ids) >= 2 else None

    indexed_ids = {c.document_id for c in service.retriever.chunks}
    reports = [
        r for r in service.graph.list_reports() if r.get("id") in indexed_ids and r.get("ticker")
    ]
    if len(reports) < 2:
        return None

    by_ticker: dict[str, list[dict[str, Any]]] = {}
    for rep in reports:
        ticker = str(rep["ticker"]).strip().upper()
        if len(ticker) >= 2 and ticker.isalnum():
            by_ticker.setdefault(ticker, []).append(rep)

    matched_tickers: list[str] = []
    for ticker in sorted(by_ticker, key=len, reverse=True):
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(ticker)}(?![A-Za-z0-9])", question, re.IGNORECASE):
            matched_tickers.append(ticker)

    if not matched_tickers:
        return None

    q_years = [int(y) for y in re.findall(r"\b(20\d{2})\b", fold(question))]
    if len(matched_tickers) >= 2:
        chosen_ids: list[str] = []
        for ticker in matched_tickers:
            reps = sorted(
                by_ticker[ticker],
                key=lambda r: (int(r.get("year") or 0), str(r.get("id"))),
                reverse=True,
            )
            picked = None
            if q_years:
                for rep in reps:
                    if rep.get("year") in q_years:
                        picked = rep
                        break
            picked = picked or reps[0]
            if picked["id"] not in chosen_ids:
                chosen_ids.append(picked["id"])
        return chosen_ids if len(chosen_ids) >= 2 else None

    only_ticker = matched_tickers[0]
    ticker_reps = by_ticker[only_ticker]
    if len(ticker_reps) < 2:
        return None

    q_fold = fold(question)
    multi_period_signal = len(set(q_years)) >= 2 or any(
        phrase in q_fold
        for phrase in (
            "qua cac nam",
            "xu huong",
            "chuoi thoi gian",
            "cac nam",
            "nhieu nam",
            "so sanh",
            "tang truong",
            "bien dong",
        )
    )
    if not multi_period_signal:
        return None

    sorted_reps = sorted(
        ticker_reps,
        key=lambda r: (int(r.get("year") or 0), str(r.get("id"))),
    )
    if len(set(q_years)) >= 2:
        filtered = [r for r in sorted_reps if r.get("year") in q_years]
        if len(filtered) >= 2:
            return [r["id"] for r in filtered]
    return [r["id"] for r in sorted_reps]


def multi_document_answer(
    service,
    question: str,
    document_ids: list[str],
) -> AskResponse | None:
    """Resolve deterministic comparison or time-series QA across >= 2 reports."""
    q = expand_query(question)
    if any(term in q for term in _QUALITATIVE_TERMS):
        return None

    matched_intent: tuple[str, str, str] | None = None
    for phrase, stmt, code in sorted(INTENTS, key=lambda item: len(item[0]), reverse=True):
        if re.search(r"\b" + re.escape(phrase) + r"\b", q):
            matched_intent = (phrase, stmt, code)
            break

    if matched_intent is None:
        return clarification(
            "Chưa nhận diện được chỉ tiêu tài chính cụ thể để so sánh giữa nhiều báo cáo.",
            "unsupported_multi_doc_metric",
        )

    phrase, base_stmt, base_code = matched_intent
    wanted_scope = "consolidated" if "hop nhat" in q else ("separate" if "rieng" in q else None)
    wanted_years = {int(y) for y in re.findall(r"\b(20\d{2})\b", q)}

    collected: list[tuple[Any, Any, dict[str, Any]]] = []
    for doc_id in document_ids:
        meta = service.store.get_document_metadata(doc_id) or service.graph.get_report(doc_id) or {}
        doc_std = meta.get("accounting_standard")
        all_doc_facts = service.store.load_facts(doc_id) or service.graph.get_facts(doc_id)
        if doc_std not in {"tt99", "tt200"}:
            doc_std = infer_standard_from_facts(all_doc_facts)
        resolved = resolve_code_for_standard(base_stmt, base_code, doc_std, source_standard="tt99")
        if resolved is None:
            continue
        tgt_stmt, tgt_code = resolved
        facts = service.store.get_facts_by_code(doc_id, tgt_stmt, tgt_code)
        if not facts:
            facts = service.graph.get_facts(doc_id, statement=tgt_stmt, metric_code=tgt_code)
        facts = [f for f in facts if f.quality != "needs_review"]
        if wanted_scope:
            facts = [f for f in facts if f.scope == wanted_scope]
        if wanted_years:
            year_filtered = [
                f
                for f in facts
                if f.period in wanted_years
                or any(str(y) in (f.period_label or "") for y in wanted_years)
            ]
            if year_filtered:
                facts = year_filtered
        if not facts:
            continue

        facts.sort(
            key=lambda f: (
                f.quality == "verified",
                f.period_label or str(f.period or ""),
            ),
            reverse=True,
        )
        chosen_fact = facts[0]
        chunk = next((c for c in service.retriever.chunks if c.id == chosen_fact.chunk_id), None)
        if (
            chunk is None
            or chunk.document_id != doc_id
            or chunk.page != chosen_fact.page
            or chunk.source != chosen_fact.source
        ):
            continue
        collected.append((chosen_fact, chunk, meta))

    # Deduplicate same (ticker, period_label, scope) preferring verified / later document
    deduped: list[tuple[Any, Any, dict[str, Any]]] = []
    seen_keys: dict[tuple[str, str, str], int] = {}
    for item in collected:
        f, _, _ = item
        key = (
            (f.ticker or f.document_id or "").upper(),
            f.period_label or str(f.period or ""),
            f.scope or "unknown",
        )
        if key in seen_keys:
            prev_idx = seen_keys[key]
            if f.quality == "verified" and deduped[prev_idx][0].quality != "verified":
                deduped[prev_idx] = item
        else:
            seen_keys[key] = len(deduped)
            deduped.append(item)

    if len(deduped) < 2:
        return AskResponse(
            answer="Chưa đủ dữ kiện hợp lệ ở ít nhất 2 báo cáo để so sánh hoặc lập chuỗi thời gian.",
            evidence=[],
            mode="evidence",
            answer_status="insufficient_evidence",
            reason_code="insufficient_multi_doc_facts",
        )

    tickers = {(f.ticker or f.document_id or "").upper() for f, _, _ in deduped}
    same_ticker = len(tickers) == 1
    if same_ticker:
        deduped.sort(key=lambda item: (item[0].period_label or str(item[0].period or ""), item[0].page))

    evidence: list[Evidence] = []
    lines: list[str] = []
    for idx, (f, chunk, meta) in enumerate(deduped, 1):
        evidence.append(
            Evidence(
                chunk_id=chunk.id,
                source=chunk.source,
                page=chunk.page,
                text=chunk.text,
                score=1.0,
                graph_facts=[f],
                document_id=f.document_id,
                source_url=f"/documents/{f.document_id}/file#page={chunk.page}",
                bbox=f.bbox or chunk.bbox,
                extraction_method=f.extraction_method,
            )
        )
        label = (f.ticker or meta.get("name") or f.document_id or "").strip()
        std_tag = (
            f" ({f.accounting_standard.upper()})"
            if f.accounting_standard in {"tt99", "tt200"}
            else ""
        )
        lines.append(
            f"[{idx}] {label}{std_tag} — kỳ {f.period_label or f.period}: "
            f"{number(f.value)} {f.unit or ''} (trang {f.page})."
        )

    def _unit_scale(unit: str | None) -> Decimal | None:
        if not unit:
            return None
        return CURRENCY_SCALES.get(" ".join(unit.casefold().split()))

    warnings: list[str] = []
    calc_summary = ""
    mode: str = "structured"
    reason_code = "supported_time_series" if same_ticker or len(deduped) >= 3 else "supported_multi_document_comparison"

    if len(deduped) == 2:
        f1, f2 = deduped[0][0], deduped[1][0]
        s1, s2 = _unit_scale(f1.unit), _unit_scale(f2.unit)
        compatible = (
            f1.unit
            and f2.unit
            and (f1.unit == f2.unit or (s1 is not None and s2 is not None))
            and f1.scope == f2.scope
            and f1.period_kind == f2.period_kind
        )
        if compatible:
            assert s1 is not None or f1.unit == f2.unit
            scale1 = s1 if s1 is not None and s2 is not None else Decimal(1)
            scale2 = s2 if s1 is not None and s2 is not None else Decimal(1)
            v1 = Decimal(str(f1.value)) * scale1
            v2 = Decimal(str(f2.value)) * scale2
            diff = (v2 - v1) / scale1
            diff_str = f"{decimal_vi(diff, 2)} {f1.unit}"
            if v1 > 0:
                pct = ((v2 - v1) / v1) * Decimal(100)
                calc_summary = f"\nChênh lệch ({deduped[1][0].ticker or 'Báo cáo 2'} so với {deduped[0][0].ticker or 'Báo cáo 1'}): {diff_str} ({decimal_vi(pct, 2)}%)."
            else:
                calc_summary = f"\nChênh lệch: {diff_str}."
            mode = "calculation"
            reason_code = "supported_multi_document_comparison"
    elif same_ticker and len(deduped) >= 3:
        first_f, last_f = deduped[0][0], deduped[-1][0]
        s1, s2 = _unit_scale(first_f.unit), _unit_scale(last_f.unit)
        if (
            first_f.unit
            and last_f.unit
            and (first_f.unit == last_f.unit or (s1 is not None and s2 is not None))
            and first_f.period_kind == last_f.period_kind
            and first_f.scope == last_f.scope
        ):
            scale1 = s1 if s1 is not None and s2 is not None else Decimal(1)
            scale2 = s2 if s1 is not None and s2 is not None else Decimal(1)
            v1 = Decimal(str(first_f.value)) * scale1
            v2 = Decimal(str(last_f.value)) * scale2
            if v1 > 0:
                pct = ((v2 - v1) / v1) * Decimal(100)
                calc_summary = (
                    f"\nBiến động từ {first_f.period_label} đến {last_f.period_label}: "
                    f"{decimal_vi(pct, 2)}%."
                )

    header = f"Tổng hợp chỉ tiêu '{deduped[0][0].metric}' qua {len(deduped)} báo cáo:"
    return AskResponse(
        answer=header + "\n" + "\n".join(lines) + calc_summary,
        evidence=evidence,
        mode=mode,  # type: ignore[arg-type]
        warnings=warnings,
        answer_status="answered",
        reason_code=reason_code,
        steps=[
            f"Xác định {len(deduped)} báo cáo mục tiêu và dịch mã chỉ tiêu '{phrase}' theo chuẩn từng báo cáo.",
            "Kiểm tra provenance và loại trùng theo (ticker, kỳ, phạm vi).",
            "Tổng hợp số liệu và tính biến động bằng Decimal." if calc_summary else "Tổng hợp bảng chuỗi số liệu có trích dẫn.",
        ],
    )

