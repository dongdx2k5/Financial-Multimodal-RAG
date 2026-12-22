import ast
import re
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel

from .financial_tables import canonical_metric_key
from .models import FinancialFact
from .text_utils import fold

CURRENCY_SCALES = {
    "vnd": Decimal(1),
    "đồng": Decimal(1),
    "dong": Decimal(1),
    "nghìn": Decimal(1000),
    "nghin": Decimal(1000),
    "nghìn đồng": Decimal(1000),
    "nghìn vnd": Decimal(1000),
    "triệu": Decimal(1000000),
    "trieu": Decimal(1000000),
    "triệu đồng": Decimal(1000000),
    "triệu vnd": Decimal(1000000),
    "tỷ": Decimal(1000000000),
    "ty": Decimal(1000000000),
    "tỷ đồng": Decimal(1000000000),
    "tỷ vnd": Decimal(1000000000),
    "nghìn tỷ": Decimal(1000000000000),
    "nghin ty": Decimal(1000000000000),
    "nghìn tỷ đồng": Decimal(1000000000000),
    "nghìn tỷ vnd": Decimal(1000000000000),
}

_ORDERABLE_PERIOD_RE = re.compile(
    r"^(?:(?:19|20)\d{2}(?:-(?:Q[1-4]|H[12]|9M|\d{2}-\d{2}))?)$"
)


class CalculationRequest(BaseModel):
    operation: Literal["growth", "difference", "ratio"]
    left_fact_id: str
    right_fact_id: str


def _unit_scale(unit: str | None) -> Decimal | None:
    if not unit:
        return None
    return CURRENCY_SCALES.get(" ".join(unit.casefold().split()))


def _same_metric(left: FinancialFact, right: FinancialFact) -> bool:
    if left.metric.casefold() == right.metric.casefold():
        return True
    lk = canonical_metric_key(
        left.statement, left.metric_code, left.accounting_standard, left.metric
    )
    rk = canonical_metric_key(
        right.statement, right.metric_code, right.accounting_standard, right.metric
    )
    return lk is not None and lk == rk


def calculate(
    operation: str,
    left: FinancialFact,
    right: FinancialFact,
    *,
    allow_cross_document: bool = False,
) -> dict:
    if operation not in {"growth", "difference", "ratio"}:
        raise ValueError("Phép tính không được hỗ trợ.")
    if "needs_review" in {left.quality, right.quality}:
        raise ValueError("Số liệu không khớp kiểm tra kế toán; cần đối chiếu nguồn trước khi tính.")
    if left.scope != right.scope or left.period_kind != right.period_kind:
        raise ValueError("Không trộn phạm vi báo cáo hoặc loại kỳ kế toán.")
    if not allow_cross_document and (left.source != right.source or left.ticker != right.ticker):
        raise ValueError("Chọn hai fact trong cùng báo cáo và doanh nghiệp.")
    if not left.unit or not right.unit:
        raise ValueError("Đơn vị thiếu hoặc khác nhau; cần xác minh trước khi tính.")
    left_scale = _unit_scale(left.unit)
    right_scale = _unit_scale(right.unit)
    if left.unit == right.unit:
        scale_left = Decimal(1)
        scale_right = Decimal(1)
        diff_unit = left.unit
    elif left_scale is not None and right_scale is not None:
        scale_left = left_scale
        scale_right = right_scale
        diff_unit = left.unit
    else:
        raise ValueError("Đơn vị thiếu hoặc khác nhau; cần xác minh trước khi tính.")
    if left.period is None or right.period is None:
        raise ValueError("Thiếu kỳ kế toán.")
    if operation in {"growth", "difference"}:
        left_period = left.period_label or str(left.period)
        right_period = right.period_label or str(right.period)
        if not (
            _ORDERABLE_PERIOD_RE.fullmatch(left_period)
            and _ORDERABLE_PERIOD_RE.fullmatch(right_period)
        ):
            raise ValueError(
                "Nhãn kỳ không thuộc định dạng chuẩn để so sánh thứ tự (cần dạng YYYY, YYYY-Qn hoặc YYYY-MM-DD)."
            )
        if left.period_kind in {"quarter", "half_year", "nine_months"} and (
            left_period.split("-", 1)[-1] != right_period.split("-", 1)[-1]
        ):
            raise ValueError("Tăng trưởng cùng kỳ cần cùng quý.")
        if not _same_metric(left, right) or left_period <= right_period:
            raise ValueError("Cần cùng chỉ tiêu; fact bên trái thuộc năm sau fact bên phải.")
    elif (left.period_label or str(left.period)) != (right.period_label or str(right.period)):
        raise ValueError("Tỷ số cần hai chỉ tiêu cùng kỳ.")
    raw_a, raw_b = Decimal(str(left.value)), Decimal(str(right.value))
    if not raw_a.is_finite() or not raw_b.is_finite():
        raise ValueError("Số liệu không hữu hạn; cần đối chiếu nguồn.")
    a, b = raw_a * scale_left, raw_b * scale_right
    if operation != "difference" and b == 0:
        raise ValueError("Không thể chia cho 0.")
    if operation == "growth" and b < 0:
        raise ValueError("Nền âm: không tự diễn giải tỷ lệ tăng trưởng.")
    if operation == "difference":
        result = (a - b) / scale_left
        formula = (
            f"{raw_a} - {raw_b}"
            if scale_left == scale_right
            else f"({a} - {b}) / {scale_left}"
        )
    elif operation == "growth":
        result = (a - b) / b * 100
        formula = f"({a} - {b}) / {b} * 100"
    else:
        result = a / b * 100
        formula = f"{a} / {b} * 100"
    return {
        "operation": operation,
        "value": str(result),
        "formula": formula,
        "unit": diff_unit if operation == "difference" else "%",
        "facts": [left.model_dump(), right.model_dump()],
    }


_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
}


def _is_numeric_constant(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _raise_unsafe_node(label: str) -> None:
    raise ValueError(label)


_BINOP_TYPES = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_UNARYOP_TYPES = (ast.UAdd, ast.USub)
_VALID_PERIOD_KINDS = {"instant", "quarter", "half_year", "nine_months", "year"}


def evaluate_formula(
    expression: str,
    facts_by_id: dict[str, FinancialFact],
    *,
    result_unit: str | None = None,
    allow_cross_document: bool = False,
    var_to_fact_id: dict[str, str] | None = None,
) -> dict:
    """Safely parse and evaluate an arithmetic AST over FinancialFacts using Decimal."""
    expr_text = (expression or "").strip()
    if not expr_text:
        raise ValueError("Công thức trống.")
    try:
        tree = ast.parse(expr_text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Cú pháp công thức không hợp lệ: {exc.msg}") from exc

    referenced_vars: list[str] = []

    def _collect_refs(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            _collect_refs(node.body)
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BINOP_TYPES:
                _raise_unsafe_node(f"Toán tử không được phép: {type(node.op).__name__}.")
            _collect_refs(node.left)
            _collect_refs(node.right)
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARYOP_TYPES:
                _raise_unsafe_node(f"Toán tử đơn ngôi không được phép: {type(node.op).__name__}.")
            _collect_refs(node.operand)
        elif isinstance(node, ast.Constant):
            if not _is_numeric_constant(node.value):
                _raise_unsafe_node("Hằng số trong công thức chỉ chấp nhận số thực hoặc số nguyên.")
            if not Decimal(str(node.value)).is_finite():
                _raise_unsafe_node("Hằng số không hữu hạn.")
        elif isinstance(node, ast.Name):
            referenced_vars.append(node.id)
        elif isinstance(node, ast.Call):
            if node.keywords or not isinstance(node.func, ast.Name):
                _raise_unsafe_node("Chỉ hỗ trợ gọi hàm avg(a, b) hoặc abs(x) không có từ khóa.")
            if node.func.id == "avg":
                if len(node.args) != 2:
                    _raise_unsafe_node("Hàm avg(a, b) yêu cầu đúng 2 đối số.")
            elif node.func.id == "abs":
                if len(node.args) != 1:
                    _raise_unsafe_node("Hàm abs(x) yêu cầu đúng 1 đối số.")
            else:
                _raise_unsafe_node(f"Hàm không nằm trong danh sách cho phép: {node.func.id}.")
            for arg in node.args:
                _collect_refs(arg)
        else:
            _raise_unsafe_node(f"Biểu thức chứa thành phần không an toàn: {type(node).__name__}.")

    _collect_refs(tree)
    if not referenced_vars:
        raise ValueError("Công thức phải tham chiếu ít nhất một dữ kiện tài chính.")

    resolved_vars: dict[str, FinancialFact] = {}
    used_facts: list[FinancialFact] = []
    seen_fact_ids: set[str] = set()
    for var_name in referenced_vars:
        fact_key = var_to_fact_id[var_name] if var_to_fact_id and var_name in var_to_fact_id else var_name
        fact = facts_by_id.get(fact_key)
        if fact is None:
            raise ValueError(f"Không tìm thấy dữ kiện tham chiếu trong công thức: {var_name}.")
        resolved_vars[var_name] = fact
        if fact.id not in seen_fact_ids:
            seen_fact_ids.add(fact.id)
            used_facts.append(fact)

    if any(f.quality == "needs_review" for f in used_facts):
        raise ValueError("Số liệu không khớp kiểm tra kế toán; cần đối chiếu nguồn trước khi tính.")
    scopes = {f.scope for f in used_facts}
    if len(scopes) > 1 or any(s not in {"separate", "consolidated"} for s in scopes):
        raise ValueError("Không trộn hoặc dùng phạm vi báo cáo chưa xác định (riêng vs hợp nhất) trong cùng công thức.")
    if any(f.period_kind not in _VALID_PERIOD_KINDS for f in used_facts):
        raise ValueError("Dữ kiện thiếu hoặc sai loại kỳ kế toán hợp lệ.")
    flow_kinds = {f.period_kind for f in used_facts if f.period_kind != "instant"}
    if len(flow_kinds) > 1:
        raise ValueError("Không trộn các loại kỳ phát sinh khác nhau (quý, bán niên, 9 tháng, năm) trong cùng công thức.")
    if not allow_cross_document and (
        len({f.source for f in used_facts}) > 1 or len({f.ticker for f in used_facts}) > 1
    ):
        raise ValueError("Chỉ được tính công thức trên các dữ kiện trong cùng một báo cáo.")
    if any(not (f.unit or "").strip() for f in used_facts):
        raise ValueError("Dữ kiện thiếu đơn vị; không thể thực thi công thức.")
    if any(not Decimal(str(f.value)).is_finite() for f in used_facts):
        raise ValueError("Số liệu không hữu hạn; cần đối chiếu nguồn.")

    def _fact_quantity(fact: FinancialFact) -> tuple[Decimal, str, str, str]:
        raw_dec = Decimal(str(fact.value))
        scale = _unit_scale(fact.unit)
        unit_clean = (fact.unit or "").strip()
        p_cls = "instant" if fact.period_kind == "instant" else "flow"
        if scale is not None:
            scaled = raw_dec * scale
            return scaled, "currency", p_cls, str(scaled)
        if unit_clean == "%":
            return raw_dec, "percent", p_cls, f"{raw_dec}%"
        return raw_dec, f"unit:{unit_clean.casefold()}", p_cls, f"{raw_dec} {unit_clean}"

    def _combine_mul_div_dim(left_dim: str, op_name: str, right_dim: str) -> str:
        if right_dim == "dimensionless":
            return left_dim
        if op_name == "mult":
            if left_dim == "dimensionless":
                return right_dim
            if left_dim == right_dim:
                return f"{left_dim}^2"
            return f"{left_dim}*{right_dim}"
        if left_dim == right_dim:
            return "dimensionless"
        return f"{left_dim}/{right_dim}"

    def _combine_add_period_class(lp: str, rp: str) -> str:
        if lp == "scalar":
            return rp
        if rp == "scalar":
            return lp
        if lp != rp:
            raise ValueError(
                "Không thể cộng/trừ hoặc lấy bình quân giữa chỉ tiêu thời điểm (instant) và chỉ tiêu thời kỳ."
            )
        return lp

    def _combine_mul_div_period_class(lp: str, rp: str) -> str:
        if lp == "scalar":
            return rp
        if rp == "scalar":
            return lp
        return lp if lp == rp else "mixed"

    def _eval(node: ast.AST) -> tuple[Decimal, str, str, str]:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            val = Decimal(str(node.value))
            return val, "dimensionless", "scalar", str(val)
        if isinstance(node, ast.Name):
            return _fact_quantity(resolved_vars[node.id])
        if isinstance(node, ast.UnaryOp):
            val, dim, p_cls, txt = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -val, dim, p_cls, f"-({txt})"
            return val, dim, p_cls, txt
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            if node.func.id == "abs":
                v, dim, p_cls, txt = _eval(node.args[0])
                return abs(v), dim, p_cls, f"abs({txt})"
            v1, d1, p1, t1 = _eval(node.args[0])
            v2, d2, p2, t2 = _eval(node.args[1])
            if d1 != d2:
                raise ValueError("Hàm avg(a, b) không thể trộn các đơn vị khác loại.")
            p_merged = _combine_add_period_class(p1, p2)
            return (v1 + v2) / Decimal(2), d1, p_merged, f"avg({t1}, {t2})"
        if isinstance(node, ast.BinOp):
            lv, ld, lp, lt = _eval(node.left)
            rv, rd, rp, rt = _eval(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if ld != rd:
                    raise ValueError("Không thể cộng/trừ giữa các đại lượng khác đơn vị.")
                p_merged = _combine_add_period_class(lp, rp)
                sym = "+" if isinstance(node.op, ast.Add) else "-"
                return _SAFE_BINOPS[type(node.op)](lv, rv), ld, p_merged, f"({lt} {sym} {rt})"
            if isinstance(node.op, ast.Mult):
                return (
                    lv * rv,
                    _combine_mul_div_dim(ld, "mult", rd),
                    _combine_mul_div_period_class(lp, rp),
                    f"({lt} * {rt})",
                )
            if rv == 0:
                raise ValueError("Không thể chia cho 0.")
            return (
                lv / rv,
                _combine_mul_div_dim(ld, "div", rd),
                _combine_mul_div_period_class(lp, rp),
                f"({lt} / {rt})",
            )
        raise ValueError(f"Biểu thức không được hỗ trợ: {type(node).__name__}.")

    result, dim, _, readable = _eval(tree)
    if not result.is_finite():
        raise ValueError("Kết quả công thức không hữu hạn.")

    raw_ru = " ".join((result_unit or "").strip().split())
    if dim == "currency":
        if raw_ru:
            out_scale = _unit_scale(raw_ru)
            if out_scale is None:
                raise ValueError(
                    f"Biểu thức tiền tệ yêu cầu đơn vị kết quả là tiền tệ hợp lệ, không phải {raw_ru!r}."
                )
            final_unit = raw_ru
        else:
            first_curr = next(
                (f for f in used_facts if _unit_scale(f.unit) is not None),
                None,
            )
            if first_curr is None or not first_curr.unit:
                raise ValueError("Không xác định được đơn vị tiền tệ cho kết quả công thức.")
            final_unit = " ".join(first_curr.unit.strip().split())
            out_scale = _unit_scale(final_unit)
            if out_scale is None:
                raise ValueError(f"Đơn vị tiền tệ không hợp lệ: {final_unit!r}.")
        result = result / out_scale
        if out_scale != Decimal(1):
            readable = f"{readable} / {out_scale}"
    elif dim == "dimensionless":
        if raw_ru and _unit_scale(raw_ru) is not None:
            raise ValueError(
                f"Biểu thức không thứ nguyên (tỷ số/hệ số) không thể nhận đơn vị tiền tệ: {raw_ru!r}."
            )
        if not raw_ru:
            final_unit = "%"
        else:
            ru_fold = fold(raw_ru)
            if raw_ru == "%" or ru_fold in {"%", "phan tram"}:
                final_unit = "%"
            elif ru_fold in {"lan", "x", "he so", "times"}:
                final_unit = "lần"
            else:
                raise ValueError(
                    f"Đơn vị không hợp lệ cho biểu thức tỷ số/hệ số: {raw_ru!r} (chỉ dùng '%' hoặc 'lần')."
                )
    elif dim == "percent":
        if raw_ru and _unit_scale(raw_ru) is not None:
            raise ValueError(f"Biểu thức phần trăm không thể nhận đơn vị tiền tệ: {raw_ru!r}.")
        ru_fold = fold(raw_ru) if raw_ru else ""
        if not raw_ru or raw_ru == "%" or ru_fold in {"%", "phan tram"}:
            final_unit = "%"
        elif ru_fold in {"diem %", "diem phan tram"}:
            final_unit = "điểm %"
        else:
            raise ValueError(f"Đơn vị không khớp thứ nguyên phần trăm: {raw_ru!r}.")
    elif dim.startswith("unit:"):
        expected_unit = dim.removeprefix("unit:")
        if raw_ru:
            if _unit_scale(raw_ru) is not None or fold(raw_ru) != fold(expected_unit):
                raise ValueError(f"Đơn vị kết quả {raw_ru!r} không khớp đơn vị dữ kiện.")
            final_unit = raw_ru
        else:
            final_unit = next(
                (
                    " ".join((f.unit or "").strip().split())
                    for f in used_facts
                    if _unit_scale(f.unit) is None and (f.unit or "").strip() != "%"
                ),
                expected_unit,
            )
    else:
        raise ValueError(f"Thứ nguyên kết quả công thức không hợp lệ: {dim}.")

    if not result.is_finite():
        raise ValueError("Kết quả công thức không hữu hạn.")
    return {
        "operation": "formula",
        "value": str(result),
        "formula": readable,
        "unit": final_unit,
        "facts": [f.model_dump() for f in used_facts],
    }
