"""Program-of-Thought (PoT) Financial Reasoning & Safe AST Execution Engine.

Separates LLM fact extraction / formula planning from numerical computation:
1. The LLM outputs structured JSON (`intent`, `extracted_facts`, `formula`, `reasoning`)
   without performing mental arithmetic.
2. Python verifies every extracted fact against its cited evidence `[source_id]`.
3. Python evaluates `formula` deterministically via `ast.parse` (allowing ONLY
   `+`, `-`, `*`, `/`, unary `+/-`, `()`, and `abs(x)` — NEVER `eval()`).
4. Python synthesizes the final Vietnamese answer with exact `[1]`, `[2]` citations.
"""

from __future__ import annotations

import ast
import json
import keyword
import logging
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .calculator import CURRENCY_SCALES
from .models import Evidence
from .text_utils import fold, parse_localized_decimal

logger = logging.getLogger(__name__)

PotIntent = Literal["lookup", "calculation", "explanation"]

POT_SYSTEM_PROMPT = (
    "Bạn là bộ phân tích Báo cáo Tài chính theo kiến trúc Program-of-Thought "
    "(tách biệt hoàn toàn trích xuất số liệu khỏi tính toán).\n"
    "QUY TẮC BẮT BUỘC:\n"
    "1) TUYỆT ĐỐI KHÔNG tự tính nhẩm các phép toán tài chính (tăng trưởng, chênh lệch, "
    "biên lợi nhuận, Nợ/VCSH, tỷ trọng...).\n"
    "2) BẮT BUỘC trích xuất NGUYÊN VĂN giá trị số và đơn vị từ Bằng chứng gốc "
    "(KHÔNG tự làm tròn, KHÔNG quy đổi đơn vị hay viết tắt như đổi '13.217.639.635.987' "
    "thành '13,2 nghìn tỷ'; số âm trong ngoặc đơn như '(20.000.000.000)' phải ghi số âm -20000000000).\n"
    "3) Trả về DUY NHẤT một JSON object hợp lệ (không bọc văn bản thừa) theo đúng cấu trúc:\n"
    "{\n"
    '  "intent": "lookup" | "calculation" | "explanation",\n'
    '  "extracted_facts": [\n'
    '    {"name": "ten_bien_khong_dau", "value": 123456, "unit": "VND", "period": "2026", "source_id": 1}\n'
    "  ],\n"
    '  "formula": "(doanh_thu_2026 - doanh_thu_2025) / abs(doanh_thu_2025) * 100" | null,\n'
    '  "reasoning": "Giải thích ngắn gọn bằng tiếng Việt (KHÔNG tự điền số kết quả tự nhẩm vào đây)"\n'
    "}\n"
    "4) Quy định theo intent:\n"
    "- 'lookup': Chỉ tra cứu số liệu có sẵn trong bằng chứng -> đặt formula = null.\n"
    "- 'calculation': Cần tính toán từ các con số trong bằng chứng -> khai báo đủ biến trong "
    "extracted_facts (name là định danh chữ thường a-z, 0-9, dấu gạch dưới _) và viết formula "
    "CHỈ dùng tên biến, hằng số số học, các phép toán + - * / () và hàm abs(x).\n"
    "- 'explanation': Giải thích định tính / chính sách / nguyên nhân -> đặt formula = null. "
    "Với câu hỏi 'tại sao / nguyên nhân': chỉ nêu nguyên nhân nếu đoạn [LOẠI: VĂN BẢN THUYẾT MINH] "
    "ghi rõ nguyên nhân kèm source_id trỏ đúng đoạn đó; nếu chỉ thấy số liệu tăng/giảm trên "
    "[LOẠI: BẢNG SỐ LIỆU] mà không có lời giải thích thì reasoning BẮT BUỘC ghi "
    "'Chưa đủ bằng chứng giải thích nguyên nhân'."
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


class PotError(ValueError):
    """Base error for invalid, unsafe, or ungrounded Program-of-Thought payloads."""


class PotEvaluationError(PotError):
    """Raised when a PoT formula fails AST security checks or arithmetic rules."""


class PotVerificationError(PotError):
    """Raised when extracted_facts cannot be grounded against cited evidence."""


def build_pot_messages(question: str, evidence_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": POT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Câu hỏi: {question}\nBằng chứng:\n{evidence_text}"},
    ]


def _normalize_var_name(raw_name: str) -> str:
    cleaned = raw_name.strip()
    if not _IDENT_RE.fullmatch(cleaned):
        # Sanitize common minor LLM formatting (accents/spaces/hyphens) into valid identifier
        folded = re.sub(r"[^a-zA-Z0-9_]+", "_", fold(cleaned)).strip("_")
        if folded and folded[0].isdigit():
            folded = f"v_{folded}"
        cleaned = folded
    if not cleaned or not _IDENT_RE.fullmatch(cleaned):
        raise ValueError(f"Tên biến không hợp lệ trong extracted_facts: {raw_name!r}")
    if keyword.iskeyword(cleaned) or cleaned == "abs":
        cleaned = f"{cleaned}_val"
    return cleaned


class ExtractedPotFact(BaseModel):
    name: str
    value: Decimal
    unit: str = ""
    period: str = ""
    source_id: int = Field(ge=1)

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("extracted_facts.name không được rỗng.")
        return _normalize_var_name(v)

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, v: Any) -> Decimal:
        if isinstance(v, bool) or v is None:
            raise ValueError(f"extracted_facts.value không hợp lệ: {v!r}")
        if isinstance(v, Decimal):
            if not v.is_finite():
                raise ValueError("extracted_facts.value không hữu hạn.")
            return v
        if isinstance(v, int):
            return Decimal(v)
        if isinstance(v, float):
            dec = Decimal(str(v))
            if not dec.is_finite():
                raise ValueError("extracted_facts.value không hữu hạn.")
            return dec
        if isinstance(v, str):
            stripped = v.strip()
            # Strip trailing unit if LLM accidentally wrote "100 tỷ" inside value
            num_match = re.match(r"^(\(?[+-]?\d+(?:[.,]\d+)*\)?)", stripped)
            token = num_match.group(1) if num_match else stripped
            return parse_localized_decimal(token)
        raise ValueError(f"Không parse được extracted_facts.value: {v!r}")

    @field_validator("unit", "period", mode="before")
    @classmethod
    def _coerce_optional_str(cls, v: Any) -> str:
        if v is None:
            return ""
        return str(v).strip()

    @field_validator("source_id", mode="before")
    @classmethod
    def _coerce_source_id(cls, v: Any) -> int:
        if isinstance(v, bool):
            raise TypeError("source_id không được là boolean.")
        if isinstance(v, int):
            return v
        if isinstance(v, str):
            m = re.search(r"\d+", v)
            if m:
                return int(m.group(0))
        raise ValueError(f"source_id không hợp lệ: {v!r}")


class PotProgram(BaseModel):
    intent: PotIntent
    extracted_facts: list[ExtractedPotFact] = Field(default_factory=list)
    formula: str | None = None
    reasoning: str = ""
    result_unit: str | None = None

    @field_validator("formula", mode="before")
    @classmethod
    def _clean_formula(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        if not s or s.lower() in {"null", "none"}:
            return None
        return s

    @field_validator("reasoning", mode="before")
    @classmethod
    def _clean_reasoning(cls, v: Any) -> str:
        return "" if v is None else " ".join(str(v).strip().split())


@dataclass(frozen=True)
class PotCalculationOutput:
    value: Decimal
    unit: str
    dimension: Literal["currency", "percent", "dimensionless"]
    used_facts: list[ExtractedPotFact]
    normalized_formula: str


@dataclass(frozen=True)
class PotExecutionResult:
    answer: str
    program: PotProgram
    calculated_value: Decimal | None
    calculated_unit: str | None
    cited_source_ids: list[int]
    computed_numbers: set[str]


def _pot_currency_scale(unit: str | None) -> Decimal | None:
    if not unit:
        return None
    cleaned = " ".join(unit.strip().casefold().split())
    if cleaned in CURRENCY_SCALES:
        return CURRENCY_SCALES[cleaned]
    folded = " ".join(fold(unit).split())
    return CURRENCY_SCALES.get(folded)


def _ast_multiplies_by_100(node: ast.AST) -> bool:
    inner = node.body if isinstance(node, ast.Expression) else node
    candidates: list[ast.AST] = [inner]
    if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Div):
        candidates.append(inner.left)
    for cand in candidates:
        if isinstance(cand, ast.BinOp) and isinstance(cand.op, ast.Mult):
            for side in (cand.left, cand.right):
                if (
                    isinstance(side, ast.Constant)
                    and not isinstance(side.value, bool)
                    and isinstance(side.value, (int, float))
                    and Decimal(str(side.value)) == Decimal(100)
                ):
                    return True
    return False


def evaluate_pot_formula(
    formula: str,
    extracted_facts: list[ExtractedPotFact],
    *,
    result_unit_hint: str | None = None,
    question: str = "",
) -> PotCalculationOutput:
    """Safely evaluate a PoT arithmetic expression using `ast.parse` (+ - * / () abs only)."""
    expr_text = (formula or "").strip()
    if not expr_text:
        raise PotEvaluationError("Công thức PoT trống.")
    try:
        tree = ast.parse(expr_text, mode="eval")
    except SyntaxError as exc:
        raise PotEvaluationError(f"Cú pháp công thức PoT không hợp lệ: {exc.msg}") from exc

    fact_map: dict[str, ExtractedPotFact] = {}
    for fact in extracted_facts:
        if fact.name in fact_map and fact_map[fact.name].value != fact.value:
            raise PotEvaluationError(
                f"Biến {fact.name!r} bị khai báo trùng lặp với giá trị khác nhau."
            )
        fact_map[fact.name] = fact

    referenced_names: list[str] = []

    def _validate_node(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            _validate_node(node.body)
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _ALLOWED_BINOPS:
                raise PotEvaluationError(
                    f"Phép toán không được phép trong PoT: {type(node.op).__name__}."
                )
            _validate_node(node.left)
            _validate_node(node.right)
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in _ALLOWED_UNARYOPS:
                raise PotEvaluationError(
                    f"Toán tử đơn ngôi không được phép trong PoT: {type(node.op).__name__}."
                )
            _validate_node(node.operand)
        elif isinstance(node, ast.Call):
            if (
                node.keywords
                or not isinstance(node.func, ast.Name)
                or node.func.id != "abs"
                or len(node.args) != 1
            ):
                raise PotEvaluationError(
                    "Bộ tính toán PoT chỉ cho phép duy nhất hàm abs(x) với 1 đối số."
                )
            _validate_node(node.args[0])
        elif isinstance(node, ast.Name):
            if node.id not in fact_map:
                raise PotEvaluationError(
                    f"Biến {node.id!r} trong công thức chưa có trong extracted_facts."
                )
            referenced_names.append(node.id)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise PotEvaluationError("Hằng số trong công thức PoT chỉ chấp nhận số học.")
            if not Decimal(str(node.value)).is_finite():
                raise PotEvaluationError("Hằng số trong công thức PoT không hữu hạn.")
        else:
            raise PotEvaluationError(
                f"Cấu trúc AST không an toàn bị chặn trong PoT: {type(node).__name__}."
            )

    _validate_node(tree)
    if not referenced_names:
        raise PotEvaluationError("Công thức PoT phải sử dụng ít nhất 1 biến từ extracted_facts.")

    ordered_used_facts: list[ExtractedPotFact] = []
    seen_names: set[str] = set()
    for vname in referenced_names:
        if vname not in seen_names:
            seen_names.add(vname)
            ordered_used_facts.append(fact_map[vname])

    def _var_quantity(fact: ExtractedPotFact) -> tuple[Decimal, str]:
        scale = _pot_currency_scale(fact.unit)
        if scale is not None:
            return fact.value * scale, "currency"
        cleaned_u = fact.unit.strip()
        if cleaned_u in {"%", "phần trăm", "phan tram"}:
            return fact.value, "percent"
        return fact.value, "dimensionless"

    def _eval_node(node: ast.AST) -> tuple[Decimal, str]:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            return Decimal(str(node.value)), "dimensionless"
        if isinstance(node, ast.Name):
            return _var_quantity(fact_map[node.id])
        if isinstance(node, ast.UnaryOp):
            val, dim = _eval_node(node.operand)
            return (-val if isinstance(node.op, ast.USub) else val), dim
        if isinstance(node, ast.Call):
            val, dim = _eval_node(node.args[0])
            return abs(val), dim
        if isinstance(node, ast.BinOp):
            lv, ld = _eval_node(node.left)
            rv, rd = _eval_node(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if ld != rd and not ({ld, rd} <= {"dimensionless", "percent"}):
                    raise PotEvaluationError(
                        f"Không thể cộng/trừ hai đại lượng khác bản chất đơn vị ({ld} và {rd})."
                    )
                merged_dim = "percent" if "percent" in {ld, rd} else ld
                res = (lv + rv) if isinstance(node.op, ast.Add) else (lv - rv)
                return res, merged_dim
            if isinstance(node.op, ast.Mult):
                if ld == "dimensionless":
                    out_dim = rd
                elif rd == "dimensionless":
                    out_dim = ld
                elif ld == rd == "currency":
                    out_dim = "currency^2"
                else:
                    out_dim = f"{ld}*{rd}"
                return lv * rv, out_dim
            # Division
            if rv == 0:
                raise PotEvaluationError("Không thể chia cho 0 trong công thức tài chính.")
            if ld == rd:
                out_dim = "dimensionless"
            elif rd == "dimensionless":
                out_dim = ld
            else:
                out_dim = f"{ld}/{rd}"
            return lv / rv, out_dim
        raise PotEvaluationError(f"Nút AST không hỗ trợ: {type(node).__name__}")

    raw_result, raw_dim = _eval_node(tree)
    if not raw_result.is_finite():
        raise PotEvaluationError("Kết quả tính toán PoT không hữu hạn.")

    if raw_dim == "currency":
        primary_currency_fact = next(
            (f for f in ordered_used_facts if _pot_currency_scale(f.unit) is not None),
            None,
        )
        hint_scale = _pot_currency_scale(result_unit_hint)
        if hint_scale is not None and result_unit_hint:
            final_unit = result_unit_hint.strip()
            final_val = raw_result / hint_scale
        elif primary_currency_fact is not None:
            p_scale = _pot_currency_scale(primary_currency_fact.unit) or Decimal(1)
            final_unit = primary_currency_fact.unit.strip() or "VND"
            final_val = raw_result / p_scale
        else:
            final_unit = "VND"
            final_val = raw_result
        return PotCalculationOutput(
            value=final_val,
            unit=final_unit,
            dimension="currency",
            used_facts=ordered_used_facts,
            normalized_formula=expr_text,
        )

    if raw_dim == "percent":
        return PotCalculationOutput(
            value=raw_result,
            unit="%",
            dimension="percent",
            used_facts=ordered_used_facts,
            normalized_formula=expr_text,
        )

    if raw_dim != "dimensionless":
        raise PotEvaluationError(f"Thứ nguyên kết quả công thức không hợp lệ: {raw_dim}.")

    hint_clean = (result_unit_hint or "").strip()
    if _ast_multiplies_by_100(tree) or hint_clean == "%":
        return PotCalculationOutput(
            value=raw_result,
            unit="%",
            dimension="percent",
            used_facts=ordered_used_facts,
            normalized_formula=expr_text,
        )

    folded_q = fold(question)
    if hint_clean.casefold() in {"lần", "lan"} or any(
        kw in folded_q for kw in ("he so", "no/vcsh", "no phai tra tren", "gap bao nhieu lan")
    ):
        final_unit = "lần"
    else:
        final_unit = hint_clean if hint_clean and _pot_currency_scale(hint_clean) is None else ""
    return PotCalculationOutput(
        value=raw_result,
        unit=final_unit,
        dimension="dimensionless",
        used_facts=ordered_used_facts,
        normalized_formula=expr_text,
    )


def try_parse_pot_json(raw: str | dict[str, Any] | None) -> PotProgram | None:
    """Parse a structured PoT JSON object if present; return None for plain-text responses."""
    if raw is None:
        return None
    candidate: dict[str, Any] | None = None
    if isinstance(raw, dict):
        candidate = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        # Strip optional ```json ... ``` markdown fences
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        json_str = fenced.group(1) if fenced else None
        if json_str is None:
            brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if brace_match and '"intent"' in brace_match.group(0):
                json_str = brace_match.group(0)
        if json_str is None:
            return None
        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            candidate = parsed

    if not candidate or "intent" not in candidate or "extracted_facts" not in candidate:
        return None
    return PotProgram.model_validate(candidate)


def format_vi_number(val: Decimal, *, is_integer_currency: bool = False) -> str:
    """Format Decimal in Vietnamese financial notation (`.` thousands, `,` decimals)."""
    if not val.is_finite():
        return str(val)
    neg = val < 0
    abs_val = abs(val)
    if is_integer_currency and abs_val == abs_val.to_integral_value():
        int_str = f"{int(abs_val):,}".replace(",", ".")
        return f"-{int_str}" if neg else int_str

    quantized = abs_val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if is_integer_currency and quantized == quantized.to_integral_value():
        int_str = f"{int(quantized):,}".replace(",", ".")
        return f"-{int_str}" if neg else int_str

    int_part_str, dec_part_str = f"{quantized:.2f}".split(".")
    grouped_int = f"{int(int_part_str):,}".replace(",", ".")
    formatted = f"{grouped_int},{dec_part_str}"
    return f"-{formatted}" if neg else formatted


def _format_fact_value(fact: ExtractedPotFact) -> str:
    scale = _pot_currency_scale(fact.unit)
    is_int_curr = (scale == Decimal(1)) or (fact.value == fact.value.to_integral_value())
    num_txt = format_vi_number(fact.value, is_integer_currency=is_int_curr)
    unit_clean = fact.unit.strip()
    if not unit_clean:
        return num_txt
    if unit_clean == "%":
        return f"{num_txt}%"
    return f"{num_txt} {unit_clean}"


def _format_calc_value(calc: PotCalculationOutput) -> str:
    is_int_curr = (
        calc.dimension == "currency"
        and (_pot_currency_scale(calc.unit) == Decimal(1))
        and calc.value == calc.value.to_integral_value()
    )
    num_txt = format_vi_number(calc.value, is_integer_currency=is_int_curr)
    if not calc.unit:
        return num_txt
    if calc.unit == "%":
        return f"{num_txt}%"
    return f"{num_txt} {calc.unit}"


def _parse_evidence_blocks_from_text(evidence_text: str) -> list[Evidence]:
    """Reconstruct indexed Evidence items from formatted `[i] Trang P: ...` text when needed."""
    pattern = re.compile(r"^\s*\[(\d+)\]\s*(?:Trang\s+(\d+)\s*:\s*)?", flags=re.MULTILINE)
    matches = list(pattern.finditer(evidence_text or ""))
    if not matches:
        if (evidence_text or "").strip():
            return [Evidence(chunk_id="ev-1", source="colab", page=1, text=evidence_text.strip(), score=1.0)]
        return []
    by_idx: dict[int, Evidence] = {}
    max_idx = 0
    for pos, m in enumerate(matches):
        idx = int(m.group(1))
        page = int(m.group(2)) if m.group(2) else 1
        start = m.end()
        end = matches[pos + 1].start() if pos + 1 < len(matches) else len(evidence_text)
        body = evidence_text[start:end].strip()
        by_idx[idx] = Evidence(
            chunk_id=f"ev-{idx}",
            source="colab",
            page=page,
            text=body,
            score=1.0,
        )
        max_idx = max(max_idx, idx)
    return [
        by_idx.get(i, Evidence(chunk_id=f"ev-{i}", source="colab", page=1, text="", score=0.0))
        for i in range(1, max_idx + 1)
    ]


def verify_pot_facts_against_evidence(
    facts: list[ExtractedPotFact],
    evidence: list[Evidence],
    *,
    question: str = "",
) -> None:
    """Verify every extracted PoT fact exists in its cited `evidence[source_id - 1]` chunk."""
    from .colab_client import (
        ExtractedNumber,
        _build_evidence_pool,
        _classify_unit,
        _is_claim_grounded,
    )

    for fact in facts:
        if fact.source_id < 1 or fact.source_id > len(evidence):
            raise PotVerificationError(
                f"Biến {fact.name!r} dẫn nguồn [{fact.source_id}] nằm ngoài phạm vi bằng chứng (1..{len(evidence)})."
            )
        target_ev = evidence[fact.source_id - 1]
        pool = _build_evidence_pool([target_ev], question=question)
        kind, scale = _classify_unit(fact.unit)
        claim = ExtractedNumber(
            raw=f"{fact.name}={fact.value} {fact.unit}".strip(),
            value=fact.value,
            kind=kind,
            scale=scale,
        )
        if not _is_claim_grounded(claim, pool, computed_decimals=[]):
            logger.warning(
                "PoT fact verification failed: unverified fact %s (value=%s, unit=%r) against source [%d] (evidence_vnd=%s, evidence_raw=%s)",
                fact.name,
                fact.value,
                fact.unit,
                fact.source_id,
                [str(v) for v in pool.direct_currency_vnd[:15]],
                [str(v) for v in pool.direct_raw[:15]],
            )
            raise PotVerificationError(
                f"Biến PoT {fact.name!r} ({fact.value} {fact.unit}) không khớp với nguồn [{fact.source_id}]."
            )


def _strip_trailing_punct(text: str) -> str:
    return text.rstrip(" .:;-–—")


def _attach_citations_per_line(text: str, refs_str: str) -> str:
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.search(r"\[\d+(?:\s*,\s*\d+)*\]", line):
            lines.append(line)
        else:
            clean = _strip_trailing_punct(line)
            lines.append(f"{clean} {refs_str}.")
    return "\n".join(lines)


def execute_pot_program(
    program: PotProgram,
    *,
    evidence: list[Evidence] | None = None,
    evidence_text: str = "",
    question: str = "",
) -> PotExecutionResult:
    """Verify PoT facts against evidence, execute AST formula if needed, and synthesize final cited answer."""
    ev_list = evidence if evidence is not None else _parse_evidence_blocks_from_text(evidence_text)
    if ev_list and program.extracted_facts:
        verify_pot_facts_against_evidence(program.extracted_facts, ev_list, question=question)

    if program.intent == "calculation" or program.formula is not None:
        if not program.formula:
            raise PotEvaluationError("Intent 'calculation' bắt buộc phải có biểu thức formula.")
        calc = evaluate_pot_formula(
            program.formula,
            program.extracted_facts,
            result_unit_hint=program.result_unit,
            question=question,
        )
        cited_ids = list(dict.fromkeys(f.source_id for f in calc.used_facts))
        refs_str = " ".join(f"[{sid}]" for sid in cited_ids)
        formatted_res = _format_calc_value(calc)
        lead = _strip_trailing_punct(program.reasoning) if program.reasoning else "Kết quả tính toán"
        lines = [f"{lead}: {formatted_res} {refs_str}."]
        for fact in calc.used_facts:
            period_txt = f" — kỳ {fact.period}" if fact.period else ""
            lines.append(f"- {fact.name}{period_txt}: {_format_fact_value(fact)} [{fact.source_id}].")

        quantized = calc.value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        computed_nums = {str(calc.value), str(quantized)}
        if calc.dimension == "currency":
            scale = _pot_currency_scale(calc.unit)
            if scale is not None:
                computed_nums.add(str(calc.value * scale))
        return PotExecutionResult(
            answer="\n".join(lines),
            program=program,
            calculated_value=calc.value,
            calculated_unit=calc.unit,
            cited_source_ids=cited_ids,
            computed_numbers=computed_nums,
        )

    if program.intent == "lookup":
        if not program.extracted_facts:
            if not program.reasoning:
                raise PotVerificationError("Phản hồi PoT lookup không có dữ kiện và giải thích.")
            fallback_sid = [1] if ev_list else []
            refs_str = " ".join(f"[{sid}]" for sid in fallback_sid) or "[1]"
            return PotExecutionResult(
                answer=_attach_citations_per_line(program.reasoning, refs_str),
                program=program,
                calculated_value=None,
                calculated_unit=None,
                cited_source_ids=fallback_sid or [1],
                computed_numbers=set(),
            )
        cited_ids = list(dict.fromkeys(f.source_id for f in program.extracted_facts))
        refs_str = " ".join(f"[{sid}]" for sid in cited_ids)
        if len(program.extracted_facts) == 1:
            fact = program.extracted_facts[0]
            val_txt = _format_fact_value(fact)
            period_txt = f" — kỳ {fact.period}" if fact.period else ""
            if program.reasoning:
                lead = _strip_trailing_punct(program.reasoning)
                # Avoid duplicating the number if LLM already echoed the exact formatted literal in reasoning
                raw_digits = re.sub(r"\D", "", str(fact.value))
                lead_digits = re.sub(r"\D", "", lead)
                if raw_digits and len(raw_digits) >= 4 and raw_digits in lead_digits:
                    ans = _attach_citations_per_line(lead, f"[{fact.source_id}]")
                else:
                    ans = f"{lead}: {val_txt} [{fact.source_id}]."
            else:
                ans = f"{fact.name}{period_txt}: {val_txt} [{fact.source_id}]."
        else:
            lead = _strip_trailing_punct(program.reasoning) if program.reasoning else "Số liệu tra cứu từ báo cáo"
            lines = [f"{lead} {refs_str}."]
            for fact in program.extracted_facts:
                period_txt = f" — kỳ {fact.period}" if fact.period else ""
                lines.append(f"- {fact.name}{period_txt}: {_format_fact_value(fact)} [{fact.source_id}].")
            ans = "\n".join(lines)

        return PotExecutionResult(
            answer=ans,
            program=program,
            calculated_value=None,
            calculated_unit=None,
            cited_source_ids=cited_ids,
            computed_numbers=set(),
        )

    # intent == "explanation"
    cited_ids = list(dict.fromkeys(f.source_id for f in program.extracted_facts))
    if not cited_ids:
        inline_refs = [
            int(part.strip())
            for grp in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", program.reasoning)
            for part in grp.split(",")
        ]
        cited_ids = list(dict.fromkeys(r for r in inline_refs if not ev_list or 1 <= r <= len(ev_list)))
    if not cited_ids and ev_list:
        cited_ids = [1]
    refs_str = " ".join(f"[{sid}]" for sid in (cited_ids or [1]))
    base_text = (
        _attach_citations_per_line(program.reasoning, refs_str)
        if program.reasoning
        else f"Chưa đủ bằng chứng giải thích trong báo cáo {refs_str}."
    )
    lines = [base_text]
    for fact in program.extracted_facts:
        period_txt = f" — kỳ {fact.period}" if fact.period else ""
        lines.append(f"- {fact.name}{period_txt}: {_format_fact_value(fact)} [{fact.source_id}].")
    return PotExecutionResult(
        answer="\n".join(lines),
        program=program,
        calculated_value=None,
        calculated_unit=None,
        cited_source_ids=cited_ids or [1],
        computed_numbers=set(),
    )
