from calendar import monthrange
from collections import defaultdict
from decimal import Decimal

from .financial_tables import infer_standard_from_facts

RULES_TT99 = {
    "income": [
        ("10", {"01": 1, "02": -1}),
        ("20", {"10": 1, "11": -1}),
        ("30", {"20": 1, "21": 1, "22": 1, "23": -1, "25": -1, "26": -1}),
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
        ("30", {"20": 1, "21": 1, "22": -1, "25": -1, "26": -1}),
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
            if doc_std == "tt99" and statement == "income" and target == "30" and "21" not in candidates:
                active_terms.pop("21", None)
                omitted_optional.append("21")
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
                item["note"] = (
                    "Bảng không có mã 21 (Lãi/lỗ bán, thanh lý BĐSĐT); "
                    "đối chiếu theo các chỉ tiêu hiện diện."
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
            expected = sum(
                Decimal(str(mapping[code].value)) * coef for code, coef in active_terms.items()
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
        if (
            fact.statement != "cashflow"
            or fact.metric_code not in {"60", "70"}
            or fact.period_kind != "quarter"
            or not fact.period_label
            or "-Q" not in fact.period_label
        ):
            continue
        year_str, quarter_str = fact.period_label.split("-Q", 1)
        if not (year_str.isdigit() and quarter_str.isdigit()):
            continue
        year, quarter = int(year_str), int(quarter_str)
        if fact.metric_code == "60":
            month = (quarter - 1) * 3 + 1
            start_label = f"{year}-{month:02d}-01"
            if quarter == 1:
                prev_end_label = f"{year - 1}-12-31"
            else:
                prev_month = (quarter - 1) * 3
                prev_end_label = f"{year}-{prev_month:02d}-{monthrange(year, prev_month)[1]:02d}"
            candidate_dates = {start_label, prev_end_label}
            date_label = start_label
        else:
            month = quarter * 3
            date_label = f"{year}-{month:02d}-{monthrange(year, month)[1]:02d}"
            candidate_dates = {date_label}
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
        delta = Decimal(str(fact.value)) - Decimal(str(other.value))
        ok = delta == 0 and fact.unit == other.unit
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
