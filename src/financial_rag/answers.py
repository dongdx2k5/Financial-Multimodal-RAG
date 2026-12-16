"""Evidence-bound answering and explicit arithmetic for supported financial intents."""

import re
from decimal import Decimal

from .calculator import calculate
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
    "financial expenses": "chi phi tai chinh",
    "interest expenses": "chi phi lai vay",
    "selling expenses": "chi phi ban hang",
    "general and administrative expenses": "chi phi quan ly doanh nghiep",
}
INTENTS = [
    ("loi nhuan sau thue", "income", "60"),
    ("loi nhuan truoc thue", "income", "50"),
    ("loi nhuan thuan tu hoat dong kinh doanh", "income", "30"),
    ("loi nhuan gop", "income", "20"),
    ("doanh thu thuan", "income", "10"),
    ("lai lo ban thanh ly bat dong san dau tu", "income", "21"),
    ("doanh thu hoat dong tai chinh", "income", "22"),
    ("doanh thu ban hang", "income", "01"),
    ("doanh thu", "income", "10"),
    ("gia von", "income", "11"),
    ("chi phi tai chinh", "income", "23"),
    ("chi phi lai vay", "income", "24"),
    ("chi phi ban hang", "income", "25"),
    ("chi phi quan ly doanh nghiep", "income", "26"),
    ("tong tai san", "balance", "280"),
    ("tong nguon von", "balance", "440"),
    ("tai san ngan han", "balance", "100"),
    ("tien va cac khoan tuong duong tien", "balance", "110"),
    ("tai san dai han", "balance", "200"),
    ("von chu so huu", "balance", "400"),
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
]


def expand_query(question):
    result = fold(question)
    result = re.sub(r"\blai/lo\b", "lai lo", result)
    result = re.sub(r"\bban,\s*thanh ly\b", "ban thanh ly", result)
    result = re.sub(r"\bq([1-4])\b", r"quy \1", result)
    for alias, full in ALIASES.items():
        result = re.sub(r"\b" + re.escape(alias) + r"\b", full, result)
    return result


def number(value):
    value = Decimal(str(value))
    return decimal_vi(value, max(0, -value.normalize().as_tuple().exponent))


def decimal_vi(value, places=2):
    return (
        f"{Decimal(str(value)):,.{places}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    )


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


def matches_numeric_source(fact, chunk):
    """Check that the selected value still agrees with the saved source literal."""
    raw = re.sub(r"\s+", "", fact.raw_value)
    if not raw:
        return False
    try:
        parsed = money(raw)
        if parsed is None:
            parsed = parse_vietnamese_number(raw)
        value = Decimal(str(parsed))
    except (ValueError, ArithmeticError):
        return False
    if not value.is_finite() or value != Decimal(str(fact.value)):
        return False
    # Human-verified corrections may replace an erroneous OCR literal in chunk.text.
    if fact.quality == "verified":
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
    if len(ratio_matches) > 1:
        return None
    if ratio_spec:
        # Remove component phrases subsumed by the ratio name (e.g. "von chu so huu").
        matches = [m for m in matches if m[0] not in ratio_spec[0]]
        if matches:
            return None
    requested = {(statement, code) for _, statement, code in matches}
    # Qualitative questions are retrieval-only, never generated by a language model.
    if any(term in q for term in _QUALITATIVE_TERMS):
        return None
    report = service.graph.get_report(document_id) or {}
    ratio_phrases = (ratio_spec[0],) if ratio_spec else ()
    if not supported_wording(q, matches, report.get("ticker"), ratio_phrases=ratio_phrases):
        return None
    if len(requested) > 1:
        if margin or ratio_spec:
            return None
        return _resolve_multi_factual(service, document_id, q, matches)
    return _resolve_single_factual(service, document_id, q, matches, ratio_spec, margin)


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
    if not ratio_spec and not margin and doc_std in {"tt99", "tt200"}:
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
        if any(f.period_kind != "quarter" for f in facts):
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
                bbox=chunk.bbox,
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
            + str(value.quantize(Decimal("0.01")))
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
    return AskResponse(
        answer=f"{f.metric} — {f.period_label}, báo cáo {scope}: {number(f.value)} {f.unit}"
        f"{converted} [1]. Trang PDF {f.page}.",
        evidence=evidence,
        mode="structured",
        warnings=warnings,
    )


def answer_from_intent_payload(service, document_id: str, payload: dict) -> AskResponse | None:
    """Resolve a Colab-parsed structured intent dict deterministically using local facts."""
    statement = payload.get("statement")
    metric_code = payload.get("metric_code")
    operation = payload.get("operation", "lookup")
    if not statement or not metric_code:
        return None
    label_map = {(stmt, code): phrase for phrase, stmt, code in INTENTS}
    phrase = label_map.get((statement, str(metric_code)))
    if not phrase:
        report = service.graph.get_report(document_id) or {}
        doc_std = report.get("accounting_standard")
        if doc_std not in {"tt99", "tt200"}:
            doc_std = infer_standard_from_facts(service.graph.get_facts(document_id))
        if doc_std == "tt200":
            mapped = resolve_code_for_standard(
                statement, str(metric_code), "tt99", source_standard="tt200"
            )
            if mapped:
                phrase = label_map.get(mapped)
    if not phrase:
        return None
    periods = [str(p) for p in payload.get("periods", []) if p]
    scope = payload.get("scope")
    scope_text = "rieng" if scope == "separate" else ("hop nhat" if scope == "consolidated" else "")
    op_text = "tang bao nhieu phan tram so voi" if operation == "growth" else (
        "chenh lech so voi" if operation == "difference" else "la bao nhieu"
    )
    if operation in {"growth", "difference"} and len(periods) == 2:
        synthetic_q = f"{phrase} {periods[0]} {op_text} {periods[1]} {scope_text}".strip()
    elif periods:
        synthetic_q = f"{phrase} {periods[0]} {scope_text}".strip()
    else:
        synthetic_q = f"{phrase} {scope_text}".strip()
    return factual_answer(service, synthetic_q, document_id)

