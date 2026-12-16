"""Deterministic summaries. Missing, ambiguous, or rejected facts are never guessed."""

from collections import Counter

from .calculator import calculate
from .financial_tables import fold, infer_standard_from_facts, resolve_code_for_standard
from .models import FinancialFact

CARDS = [
    ("income", "10"),
    ("income", "60"),
    ("balance", "280"),
    ("balance", "400"),
    ("cashflow", "20"),
    ("cashflow", "70"),
    ("income", "22"),
    ("income", "23"),
    ("income", "24"),
]


def summarize(raw_facts, checks, accounting_standard: str | None = None):
    facts = [FinancialFact.model_validate(f) for f in raw_facts]
    std = (
        accounting_standard
        if accounting_standard in {"tt99", "tt200"}
        else infer_standard_from_facts(facts)
    )
    cards = []
    for base_statement, base_code in CARDS:
        if std in {"tt99", "tt200"}:
            resolved = resolve_code_for_standard(
                base_statement, base_code, std, source_standard="tt99"
            )
            if not resolved:
                continue
            statement, code = resolved
            pool = [f for f in facts if f.statement == statement and f.metric_code == code]
        else:
            statement, code = base_statement, base_code
            pool = [f for f in facts if f.statement == statement and f.metric_code == code]
            if not pool and (base_statement, base_code) == ("balance", "280"):
                pool = [
                    f
                    for f in facts
                    if f.statement == "balance"
                    and f.metric_code == "270"
                    and any(tok in fold(f.metric) for tok in ("tong", "total"))
                ]
        candidates = sorted(
            pool,
            key=lambda f: f.period_label or "",
            reverse=True,
        )
        if not candidates:
            continue
        latest = candidates[0]
        item = {
            "metric": latest.metric,
            "period": latest.period_label,
            "unit": latest.unit,
            "fact_ids": [latest.id],
            "page": latest.page,
            "chunk_id": latest.chunk_id,
            "value": latest.value,
            "quality": latest.quality,
            "comparison": None,
            "warning": None,
        }
        if sum(f.period_label == latest.period_label for f in candidates) > 1:
            item.update(value=None, warning="Nhiều số liệu cùng kỳ; chưa chọn giá trị.")
        elif latest.quality == "needs_review":
            item.update(value=None, warning="Không khớp kiểm tra; cần đối chiếu nguồn.")
        else:
            older = [f for f in candidates if f.period_label != latest.period_label]
            if older:
                previous = older[0]
                if sum(f.period_label == previous.period_label for f in older) == 1:
                    try:
                        result = calculate("growth", latest, previous)
                        item["comparison"] = {
                            "value": result["value"],
                            "unit": "%",
                            "period": previous.period_label,
                            "formula": result["formula"],
                            "fact_ids": [latest.id, previous.id],
                        }
                    except ValueError as error:
                        item["warning"] = str(error)
        cards.append(item)
    ratios = []
    for code, label in [("20", "Biên lợi nhuận gộp"), ("60", "Biên lợi nhuận ròng")]:
        revenues = [f for f in facts if f.statement == "income" and f.metric_code == "10"]
        for period in sorted({f.period_label for f in revenues if f.period_label}, reverse=True):
            denominator = [f for f in revenues if f.period_label == period]
            numerator = [
                f
                for f in facts
                if f.statement == "income" and f.metric_code == code and f.period_label == period
            ]
            if len(denominator) != 1 or len(numerator) != 1:
                continue
            try:
                calculation = calculate("ratio", numerator[0], denominator[0])
                ratios.append(
                    {
                        "metric": label,
                        "period": period,
                        "value": calculation["value"],
                        "unit": "%",
                        "formula": calculation["formula"],
                        "fact_ids": [numerator[0].id, denominator[0].id],
                    }
                )
            except ValueError:
                continue
    for num_code, den_code, label in [
        ("300", "400", "Hệ số nợ phải trả / VCSH"),
        ("100", "310", "Khả năng thanh toán hiện hành"),
    ]:
        dens = [f for f in facts if f.statement == "balance" and f.metric_code == den_code]
        for period in sorted({f.period_label for f in dens if f.period_label}, reverse=True):
            denominator = [f for f in dens if f.period_label == period]
            numerator = [
                f
                for f in facts
                if f.statement == "balance" and f.metric_code == num_code and f.period_label == period
            ]
            if len(denominator) != 1 or len(numerator) != 1:
                continue
            try:
                calculation = calculate("ratio", numerator[0], denominator[0])
                ratios.append(
                    {
                        "metric": label,
                        "period": period,
                        "value": calculation["value"],
                        "unit": "%",
                        "formula": calculation["formula"],
                        "fact_ids": [numerator[0].id, denominator[0].id],
                    }
                )
            except ValueError:
                continue
    return {
        "cards": cards,
        "ratios": ratios,
        "checks": dict(Counter(c["status"] for c in checks)),
        "warning": "Chỉ tóm tắt dữ liệu trích xuất, không phải xác nhận kiểm toán hoặc khuyến nghị đầu tư.",
    }
