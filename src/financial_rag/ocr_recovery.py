"""Read missing cash-flow codes from narrow image bands, and targeted VLM recovery for failed checks."""

from collections import defaultdict
from decimal import Decimal
from math import isfinite
from pathlib import Path
from typing import Any

import pymupdf

from .extraction import parse_vietnamese_number
from .financial_tables import METRICS, money, spatial_lines, statement_kind


def recover_codes(page, content, tessdata, statement_hint: str | None = None):
    if content.code_recovery_version == 1:
        return
    kind = statement_kind(content.text) or statement_hint
    if content.extraction_method != "ocr" or kind != "cashflow":
        content.code_recovery_version = 1
        return
    from .financial_tables import _upright_page_view

    up_content, _ = _upright_page_view(content)
    width = up_content.width
    height = up_content.height
    codes = METRICS["cashflow"]
    for y, words in spatial_lines(up_content.words):
        if not height * 0.25 < y < height * 0.88:
            continue
        numeric = [
            w for w in words if w[0] > width * 0.55 and len(w[4]) > 6 and money(w[4]) is not None
        ]
        if len(numeric) != 2:
            continue
        existing = [
            w
            for w in up_content.words + up_content.secondary_words
            if abs((w[1] + w[3]) / 2 - y) <= 4
            and width * 0.43 < (w[0] + w[2]) / 2 < width * 0.5
            and w[4].strip(".") in codes
        ]
        if existing:
            continue
        clip = pymupdf.Rect(width * 0.42, y - 9, width * 0.94, y + 9) & page.rect
        try:
            pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=clip)
            data = pix.pdfocr_tobytes(language="eng", tessdata=tessdata)
            with pymupdf.open(stream=data, filetype="pdf") as cropped:
                candidates = []
                for word in cropped[0].get_text("words"):
                    x = clip.x0 + ((word[0] + word[2]) / 2) / cropped[0].rect.width * clip.width
                    if width * 0.43 < x < width * 0.5 and word[4] in codes:
                        candidates.append(word[4])
                if len(candidates) == 1:
                    content.recovered_codes.append({"y": y, "code": candidates[0]})
        except (RuntimeError, ValueError, OSError):
            content.warnings.append(
                f"Trang {content.page}: không đọc lại được mã dòng tại y={y:.1f}."
            )
    content.code_recovery_version = 1


def _parse_vlm_numeric(raw_value: Any, numeric_value: Any) -> tuple[float, str] | None:
    raw = str(raw_value or "").strip()
    if raw:
        parsed = money(raw)
        if parsed is not None:
            return float(parsed), raw
        try:
            val = parse_vietnamese_number(raw)
            if isfinite(val):
                return float(val), raw
        except ValueError:
            pass
    if numeric_value is not None and not isinstance(numeric_value, bool):
        try:
            val = float(numeric_value)
            if isfinite(val):
                return val, raw or str(numeric_value)
        except (TypeError, ValueError):
            pass
    return None


def suggest_vlm_recovery_for_failed_checks(
    pdf_path: Path,
    facts: list[Any],
    checks: list[dict[str, Any]],
    settings: Any,
    *,
    dpi: int | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Query Colab VLM only for rows belonging to failed accounting checks.

    Never overwrites ``fact.value`` or marks ``fact.quality == 'verified'``.
    Populates ``suggested_value``, ``suggested_raw_value``, and ``suggestion_note``
    only when the VLM reading differs from the current extracted value.
    """
    from . import colab_client

    failed_fact_ids: set[str] = set()
    for check in checks:
        if check.get("status") == "fail":
            failed_fact_ids.update(check.get("fact_ids") or [])

    if not failed_fact_ids:
        return {}, []
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        return {}, ["Chỉ hỗ trợ VLM recovery trên tài liệu PDF gốc."]

    by_page: dict[int, list[Any]] = defaultdict(list)
    for fact in facts:
        if (
            fact.id in failed_fact_ids
            and fact.quality != "verified"
            and fact.metric_code
            and fact.page >= 1
            and fact.bbox
            and len(fact.bbox) == 4
        ):
            by_page[fact.page].append(fact)

    if not by_page:
        return {}, []

    render_dpi = int(dpi or getattr(settings, "colab_ocr_dpi", 200) or 200)
    suggestions: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    with pymupdf.open(pdf_path) as pdf:
        for page_num, page_facts in sorted(by_page.items()):
            if not 1 <= page_num <= len(pdf):
                continue
            page = pdf[page_num - 1]
            unrot_bounds = page.rect * page.derotation_matrix
            rot_mat = page.rotation_matrix
            derot_mat = page.derotation_matrix
            vis_rects = [pymupdf.Rect(f.bbox) * rot_mat for f in page_facts]
            vx0 = min(r.x0 for r in vis_rects)
            vy0 = min(r.y0 for r in vis_rects)
            vx1 = max(r.x1 for r in vis_rects)
            vy1 = max(r.y1 for r in vis_rects)
            vis_clip = (
                pymupdf.Rect(
                    max(page.rect.x0, vx0 - 20.0),
                    max(page.rect.y0, vy0 - 24.0),
                    min(page.rect.x1, vx1 + 20.0),
                    min(page.rect.y1, vy1 + 24.0),
                )
                & page.rect
            )
            if (
                vis_clip.is_empty
                or vis_clip.width < 10
                or vis_clip.height < 10
                or ((vis_clip * derot_mat) & unrot_bounds).is_empty
            ):
                continue
            from .ocr_backends import compute_adaptive_render_scale

            crop_scale = compute_adaptive_render_scale(
                vis_clip.width, vis_clip.height, dpi=max(render_dpi, 150), max_side=2400
            )
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(crop_scale, crop_scale),
                clip=vis_clip,
                colorspace=pymupdf.csRGB,
                alpha=False,
            )
            img_bytes = pix.tobytes("jpg", jpg_quality=92)

            row_specs = [
                {
                    "metric_code": str(f.metric_code),
                    "metric": f.metric,
                    "period_label": f.period_label,
                    "current_raw_value": f.raw_value,
                }
                for f in page_facts
            ]
            statements = {f.statement for f in page_facts if f.statement}
            stmt_hint = next(iter(statements)) if len(statements) == 1 else None
            try:
                payload = colab_client.verify_table_rows_remote(
                    settings,
                    img_bytes,
                    rows=row_specs,
                    statement=stmt_hint,
                )
            except colab_client.ColabGPUError as exc:
                warnings.append(f"Trang {page_num}: Colab VLM recovery thất bại ({exc}).")
                continue

            items = payload.get("items") or []
            if not isinstance(items, list):
                continue

            by_code_period: dict[tuple[str, str | None], dict[str, Any]] = {}
            by_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for item in items:
                if not isinstance(item, dict):
                    continue
                code = str(item.get("metric_code") or "").strip()
                if not code:
                    continue
                p_lbl = str(item.get("period_label") or "").strip() or None
                by_code_period[(code, p_lbl)] = item
                by_code[code].append(item)

            for fact in page_facts:
                code = str(fact.metric_code)
                matched = by_code_period.get((code, fact.period_label))
                if matched is None and len(by_code.get(code, [])) == 1:
                    c_item = by_code[code][0]
                    c_period = str(c_item.get("period_label") or "").strip() or None
                    if c_period is None or c_period == fact.period_label:
                        matched = c_item
                if not matched:
                    continue
                parsed = _parse_vlm_numeric(matched.get("raw_value"), matched.get("value"))
                if parsed is None:
                    continue
                sug_val, sug_raw = parsed
                if Decimal(str(sug_val)) == Decimal(str(fact.value)):
                    continue
                note = "Đề xuất từ Colab VLM do lệch đẳng thức kế toán; cần đối chiếu PDF gốc."
                extra_note = str(matched.get("confidence_note") or "").strip()
                if extra_note:
                    note = f"{note} ({extra_note})"
                fact.suggested_value = sug_val
                fact.suggested_raw_value = sug_raw
                fact.suggestion_note = note
                suggestions[fact.id] = {
                    "suggested_value": sug_val,
                    "suggested_raw_value": sug_raw,
                    "suggestion_note": note,
                }

    return suggestions, warnings
