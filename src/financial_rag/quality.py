from calendar import monthrange
from collections import defaultdict
from decimal import Decimal

from .calculator import _unit_scale
from .financial_tables import infer_standard_from_facts


def _resolve_fact_scales(facts_list) -> tuple[list[Decimal], Decimal] | None:
    """Return per-fact multipliers and target divisor to express all facts in facts_list[0]'s unit."""
    units = [(f.unit or "").strip() for f in facts_list]
    if len(set(units)) == 1:
        return [Decimal(1)] * len(facts_list), Decimal(1)
    if any(not u for u in units):
        return None
    scales = [_unit_scale(u) for u in units]
    if any(s is None for s in scales):
        return None
    assert all(s is not None for s in scales)
    typed_scales = [s for s in scales if s is not None]
    return typed_scales, typed_scales[0]


def _cashflow_reconciliation_dates(
    period_kind: str | None, period_label: str | None, metric_code: str
) -> tuple[set[str], str] | None:
    """Resolve candidate balance.110 instant dates and primary date_label for cashflow 60/70."""
    if not period_label or metric_code not in {"60", "70"}:
        return None
    if period_kind == "quarter" and "-Q" in period_label:
        year_str, quarter_str = period_label.split("-Q", 1)
        if not (year_str.isdigit() and quarter_str.isdigit()):
            return None
        year, quarter = int(year_str), int(quarter_str)
        if not 1 <= quarter <= 4:
            return None
        if metric_code == "60":
            month = (quarter - 1) * 3 + 1
            start_label = f"{year}-{month:02d}-01"
            if quarter == 1:
                prev_end_label = f"{year - 1}-12-31"
            else:
                prev_month = (quarter - 1) * 3
                prev_end_label = f"{year}-{prev_month:02d}-{monthrange(year, prev_month)[1]:02d}"
            return {start_label, prev_end_label}, start_label
        month = quarter * 3
        date_label = f"{year}-{month:02d}-{monthrange(year, month)[1]:02d}"
        return {date_label}, date_label

    if period_kind == "year" and len(period_label) == 4 and period_label.isdigit():
        year = int(period_label)
        if metric_code == "60":
            start_label = f"{year}-01-01"
            return {start_label, f"{year - 1}-12-31"}, start_label
        date_label = f"{year}-12-31"
        return {date_label}, date_label

    if period_kind == "half_year" and "-H" in period_label:
        year_str, half_str = period_label.split("-H", 1)
        if not (len(year_str) == 4 and year_str.isdigit() and half_str in {"1", "2"}):
            return None
        year, half = int(year_str), int(half_str)
        if half == 1:
            if metric_code == "60":
                start_label = f"{year}-01-01"
                return {start_label, f"{year - 1}-12-31"}, start_label
            date_label = f"{year}-06-30"
            return {date_label}, date_label
        if metric_code == "60":
            start_label = f"{year}-07-01"
            return {start_label, f"{year}-06-30"}, start_label
        date_label = f"{year}-12-31"
        return {date_label}, date_label

    if period_kind == "nine_months" and period_label.endswith("-9M"):
        year_str = period_label.removesuffix("-9M")
        if not (len(year_str) == 4 and year_str.isdigit()):
            return None
        year = int(year_str)
        if metric_code == "60":
            start_label = f"{year}-01-01"
            return {start_label, f"{year - 1}-12-31"}, start_label
        date_label = f"{year}-09-30"
        return {date_label}, date_label

    return None

RULES_TT99 = {
    "income": [
        ("10", {"01": 1, "02": -1}),
        ("20", {"10": 1, "11": -1}),
        ("30", {"20": 1, "21": 1, "22": 1, "23": -1, "25": -1, "26": -1, "27": 1}),
        ("40", {"31": 1, "32": -1}),
        ("50", {"30": 1, "40": 1}),
        ("60", {"50": 1, "51": -1, "52": -1}),
    ],
    "balance": [
        ("280", {"100": 1, "200": 1}),
        ("300", {"310": 1, "330": 1}),
        ("440", {"300": 1, "400": 1}),
        ("280", {"440": 1}),
    ],
    "cashflow": [("50", {"20": 1, "30": 1, "40": 1}), ("70", {"50": 1, "60": 1, "61": 1})],
}

RULES_TT200 = {
    "income": [
        ("10", {"01": 1, "02": -1}),
        ("20", {"10": 1, "11": -1}),
        ("30", {"20": 1, "21": 1, "22": -1, "24": 1, "25": -1, "26": -1}),
        ("40", {"31": 1, "32": -1}),
        ("50", {"30": 1, "40": 1}),
        ("60", {"50": 1, "51": -1, "52": -1}),
    ],
    "balance": [
        ("270", {"100": 1, "200": 1}),
        ("300", {"310": 1, "330": 1}),
        ("440", {"300": 1, "400": 1}),
        ("270", {"440": 1}),
    ],
    "cashflow": [("50", {"20": 1, "30": 1, "40": 1}), ("70", {"50": 1, "60": 1, "61": 1})],
}

_OPTIONAL_TERM_NOTES: dict[tuple[str, str, str], str] = {
    ("tt99", "income", "02"): "mã 02 (Các khoản giảm trừ doanh thu)",
    ("tt200", "income", "02"): "mã 02 (Các khoản giảm trừ doanh thu)",
    ("tt99", "income", "21"): "mã 21 (Lãi/lỗ bán, thanh lý BĐSĐT)",
    ("tt99", "income", "27"): "mã 27 (Lãi/lỗ công ty liên doanh, liên kết)",
    ("tt200", "income", "24"): "mã 24 (Lãi/lỗ công ty liên doanh, liên kết)",
    ("tt99", "income", "31"): "mã 31 (Thu nhập khác)",
    ("tt200", "income", "31"): "mã 31 (Thu nhập khác)",
    ("tt99", "income", "32"): "mã 32 (Chi phí khác)",
    ("tt200", "income", "32"): "mã 32 (Chi phí khác)",
    ("tt99", "income", "51"): "mã 51 (Thuế TNDN hiện hành)",
    ("tt200", "income", "51"): "mã 51 (Thuế TNDN hiện hành)",
    ("tt99", "income", "52"): "mã 52 (Thuế TNDN hoãn lại)",
    ("tt200", "income", "52"): "mã 52 (Thuế TNDN hoãn lại)",
    ("tt99", "cashflow", "61"): "mã 61 (Ảnh hưởng thay đổi tỷ giá)",
    ("tt200", "cashflow", "61"): "mã 61 (Ảnh hưởng thay đổi tỷ giá)",
}

_OPTIONAL_TERMS_BY_RULE: dict[tuple[str, str], tuple[str, ...]] = {
    ("income", "10"): ("02",),
    ("income", "30"): ("21", "27", "24"),
    ("income", "40"): ("31", "32"),
    ("income", "60"): ("51", "52"),
    ("cashflow", "70"): ("61",),
}

RULES = RULES_TT99


def rules_for_standard(accounting_standard: str | None) -> dict:
    return RULES_TT200 if accounting_standard == "tt200" else RULES_TT99


def check_facts(facts, accounting_standard: str | None = None):
    facts_by_doc = defaultdict(list)
    for fact in facts:
        facts_by_doc[fact.document_id or fact.source].append(fact)

    doc_standards: dict[str, str] = {}
    for doc_key, doc_facts in facts_by_doc.items():
        if accounting_standard in {"tt99", "tt200"}:
            doc_standards[doc_key] = accounting_standard
        else:
            inferred = infer_standard_from_facts(doc_facts)
            doc_standards[doc_key] = inferred if inferred in {"tt99", "tt200"} else "tt99"

    groups = defaultdict(lambda: defaultdict(list))
    for fact in facts:
        if fact.metric_code:
            groups[
                (
                    fact.document_id or fact.source,
                    fact.scope,
                    fact.period_kind,
                    fact.statement,
                    fact.period_label,
                )
            ][fact.metric_code].append(fact)
    checks = []
    for (doc_key, _, _, statement, period), candidates in groups.items():
        doc_std = doc_standards.get(doc_key, "tt99")
        ruleset = rules_for_standard(doc_std)
        mapping = {code: items[0] for code, items in candidates.items() if len(items) == 1}
        for target, terms in ruleset.get(statement, []):
            active_terms = dict(terms)
            omitted_optional: list[str] = []
            for opt_code in _OPTIONAL_TERMS_BY_RULE.get((statement, target), ()):
                if (
                    opt_code in active_terms
                    and (doc_std, statement, opt_code) in _OPTIONAL_TERM_NOTES
                    and opt_code not in candidates
                    and len(active_terms) > 1
                ):
                    active_terms.pop(opt_code, None)
                    omitted_optional.append(opt_code)
            omitted_optional.sort()
            codes = [target, *active_terms]
            missing = [code for code in codes if code not in mapping]
            item = {
                "statement": statement,
                "period": period,
                "target_code": target,
                "accounting_standard": doc_std,
                "formula": f"{target} = "
                + " ".join(f"{coef:+d}*{code}" for code, coef in active_terms.items()),
            }
            if omitted_optional:
                item["omitted_optional_codes"] = omitted_optional
                labels = [
                    _OPTIONAL_TERM_NOTES[(doc_std, statement, opt_code)]
                    for opt_code in omitted_optional
                ]
                item["note"] = (
                    "Bảng không có "
                    + ", ".join(labels)
                    + "; đối chiếu theo các chỉ tiêu hiện diện."
                )
            if missing:
                ambiguous = [code for code in missing if code in candidates]
                for code in ambiguous:
                    for fact in candidates[code]:
                        fact.quality = "needs_review"
                checks.append(
                    {
                        **item,
                        "status": "incomplete",
                        "missing_codes": missing,
                        "ambiguous_codes": ambiguous,
                    }
                )
                continue
            involved_facts = [mapping[target], *[mapping[code] for code in active_terms]]
            scale_info = _resolve_fact_scales(involved_facts)
            if scale_info is None:
                checks.append(
                    {
                        **item,
                        "status": "fail",
                        "reason": "Đơn vị không đồng nhất giữa các chỉ tiêu trong công thức.",
                        "fact_ids": [mapping[code].id for code in codes],
                    }
                )
                for code in codes:
                    mapping[code].quality = "needs_review"
                continue
            scales, target_scale = scale_info
            term_scales = dict(zip(active_terms, scales[1:], strict=True))
            expected = (
                sum(
                    Decimal(str(mapping[code].value)) * term_scales[code] * coef
                    for code, coef in active_terms.items()
                )
                / target_scale
            )
            actual = Decimal(str(mapping[target].value))
            ok = actual == expected
            checks.append(
                {
                    **item,
                    "status": "pass" if ok else "fail",
                    "difference": str(actual - expected),
                    "fact_ids": [mapping[code].id for code in codes],
                }
            )
            for code in codes:
                fact = mapping[code]
                if not ok:
                    fact.quality = "needs_review"
                elif fact.quality != "needs_review":
                    fact.quality = "consistent"  # Arithmetic consistency is not human verification.
    # Match only the exact cash-flow opening/closing dates, entity, and report scope.
    for fact in facts:
        if fact.statement != "cashflow" or fact.metric_code not in {"60", "70"}:
            continue
        resolved_dates = _cashflow_reconciliation_dates(
            fact.period_kind, fact.period_label, fact.metric_code
        )
        if resolved_dates is None:
            continue
        candidate_dates, date_label = resolved_dates
        matches = [
            other
            for other in facts
            if other.statement == "balance"
            and other.metric_code == "110"
            and other.period_label in candidate_dates
            and (other.document_id or other.source) == (fact.document_id or fact.source)
            and other.scope == fact.scope
        ]
        # Prefer exact quarter-start match when both start and prior-end balance exist.
        if len(matches) > 1:
            exact = [other for other in matches if other.period_label == date_label]
            if len(exact) == 1:
                matches = exact
        doc_std = doc_standards.get(fact.document_id or fact.source, "tt99")
        item = {
            "statement": "cross_statement",
            "period": fact.period_label,
            "target_code": fact.metric_code,
            "accounting_standard": doc_std,
            "formula": f"cashflow.{fact.metric_code} = balance.110 ({date_label})",
        }
        if len(matches) != 1:
            checks.append(
                {
                    **item,
                    "status": "incomplete",
                    "missing_codes": ["balance.110"],
                    "reason": "Thiếu hoặc trùng số dư tiền đúng ngày đối chiếu.",
                }
            )
            continue
        other = matches[0]
        pair_scales = _resolve_fact_scales([fact, other])
        if pair_scales is None:
            checks.append(
                {
                    **item,
                    "status": "fail",
                    "reason": "Đơn vị không đồng nhất giữa LCTT và CĐKT.",
                    "fact_ids": [fact.id, other.id],
                }
            )
            for involved in [fact, other]:
                involved.quality = "needs_review"
            continue
        p_scales, base_scale = pair_scales
        other_in_fact_unit = Decimal(str(other.value)) * p_scales[1] / base_scale
        delta = Decimal(str(fact.value)) - other_in_fact_unit
        ok = delta == 0
        checks.append(
            {
                **item,
                "status": "pass" if ok else "fail",
                "difference": str(delta),
                "fact_ids": [fact.id, other.id],
            }
        )
        for involved in [fact, other]:
            if not ok:
                involved.quality = "needs_review"
            elif involved.quality != "needs_review":
                involved.quality = "consistent"
    return checks
