"""Conservative spatial extraction of Vietnamese coded financial statements.

No issuer-specific values. Every accepted value retains its row and PDF coordinates.
"""

import re
import unicodedata
from calendar import monthrange
from datetime import date

from .ingestion import _stable_id
from .models import Chunk, Document, PageContent


def fold(text: str) -> str:
    return "".join(
        c
        for c in unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
        if unicodedata.category(c) != "Mn"
    )


METRICS = {
    "income": {
        "01": "Doanh thu bán hàng và cung cấp dịch vụ",
        "02": "Các khoản giảm trừ doanh thu",
        "10": "Doanh thu thuần",
        "11": "Giá vốn hàng bán",
        "20": "Lợi nhuận gộp",
        "22": "Doanh thu hoạt động tài chính",
        "23": "Chi phí tài chính",
        "24": "Chi phí lãi vay",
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


def statement_kind(text):
    header = fold(text[:550]).replace(" ", "")
    if "banthuyetminh" in header or "thuyetminhbaocao" in header:
        return None
    if "baocaoketqua" in header and "kinhdoanh" in header:
        return "income"
    if "baocaotinhhinh" in header or "bangcandoiketoan" in header:
        return "balance"
    if "baocaoluu" in header:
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


def money(raw: str):
    value = raw.replace(" ", "").replace("\u00a0", "")
    if value in {"-", "—", "–"}:
        return None  # A dash is not automatically equated with zero.
    # VND statement columns are integers with groups of exactly 3 digits.
    digits = r"(?:\d{1,3}(?:[.,]\d{3})+|\d+)"
    if not re.fullmatch(rf"(?:-?{digits}|\({digits}\))", value):
        return None
    number = int(value.strip("()").replace(".", "").replace(",", ""))
    return -number if value.startswith("(") else number


def _period_span(header_text: str) -> str | None:
    folded = fold(header_text)
    compact = folded.replace(" ", "")
    if "bathang" in compact or re.search(r"(?<!\d)0?3\s*thang", folded):
        return "quarter"
    if "sauthang" in compact or "bannien" in compact or re.search(r"(?<!\d)0?6\s*thang", folded):
        return "half_year"
    if "chinthang" in compact or re.search(r"(?<!\d)0?9\s*thang", folded):
        return "nine_months"
    if (
        any(token in compact for token in ("canam", "namtaichinh", "chokynam", "namketthuc"))
        or re.search(r"(?<!\d)12\s*thang", folded)
    ):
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


def _extract_reference_date(text: str) -> date | None:
    folded = fold(text)
    for pattern in (
        r"(?:tai|ket\s+thuc|den)\s+ngay\s+(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s+(20\d{2})",
        r"(?:tai|ket\s+thuc|den)\s+ngay\s+(\d{1,2})/(\d{1,2})/(20\d{2})",
    ):
        if m := re.search(pattern, folded):
            day, month, year = map(int, m.groups())
            if dt := _parse_dmy(day, month, year):
                return dt

    circular_markers = ("thong tu", "ban hanh", "bo truong", "bo tai chinh")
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
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    for _, dt, is_circular in candidates:
        if not is_circular:
            return dt
    return candidates[-1][1]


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
        if label in {"ma", "ma so", "maso"} and code_cx is None:
            code_cx = cx
        elif any(token in label for token in ("thuyet", "minh")):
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
            (("so cuoi ky", "cuoi ky"), ref_dt),
            (("so dau ky", "dau ky"), prev_dt),
        ]
    else:
        prev_year = ref_dt.year - 1
        prev_day = min(ref_dt.day, monthrange(prev_year, ref_dt.month)[1])
        prev_dt = date(prev_year, ref_dt.month, prev_day)
        targets = [
            (("ky nay",), ref_dt),
            (("ky truoc",), prev_dt),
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


def extract_statement(page: PageContent, document: Document, context: dict | None = None):
    kind = statement_kind(page.text)
    if not page.words or not page.width:
        if context:
            context.clear()
        return [], []
    warnings = []
    headers = []

    # Check for date headers on the current page
    for w in page.words:
        match = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(20\d{2})", w[4])
        if match and w[0] > page.width * 0.55 and w[1] < page.height * 0.3:
            day, month, year = map(int, match.groups())
            try:
                dt = date(year, month, day)
            except ValueError:
                continue
            headers.append((w, dt))
    headers.sort(key=lambda item: item[0][0])
    if len(headers) != 2 and kind:
        rel_headers = _detect_relative_headers(page, kind)
        if len(rel_headers) == 2:
            headers = rel_headers

    span = _period_span(page.text[:650])
    code_lo, code_hi = page.width * 0.43, page.width * 0.50
    is_continuation = False
    # Check if page is continuing an active statement from the preceding page
    if context and context.get("kind") and page.page == context.get("page_num", -1) + 1:
        cand_kind = context["kind"]
        if kind is None or kind == cand_kind:
            cand_lo, cand_hi = context.get("code_bounds", (page.width * 0.43, page.width * 0.50))
            all_words = page.words + page.secondary_words
            has_codes = any(
                w[4].strip(".") in METRICS[cand_kind]
                for w in all_words
                if cand_lo < (w[0] + w[2]) / 2 < cand_hi
            ) or bool(page.recovered_codes)
            needs_stitch = len(headers) != 2 or kind is None or (cand_kind != "balance" and span is None)
            if has_codes and needs_stitch:
                kind = cand_kind
                span = context.get("span")
                if len(headers) == 2:
                    centers = [(w[0] + w[2]) / 2 for w, _ in headers]
                    boundary = sum(centers) / 2
                    starts = centers[0] - (centers[1] - centers[0]) * 0.58
                    ends = centers[1] + (centers[1] - centers[0]) * 0.6
                    header_y = max(w[3] for w, _ in headers)
                    code_lo, code_hi = _code_x_bounds(page, header_y, starts) or (cand_lo, cand_hi)
                else:
                    headers = context["headers"]
                    boundary = context["boundary"]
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
        if len(headers) != 2:
            if context:
                context.clear()
            return [], [f"Trang {page.page}: chưa xác định chắc chắn hai cột kỳ báo cáo."]
        centers = [(w[0] + w[2]) / 2 for w, _ in headers]
        boundary = sum(centers) / 2
        starts = centers[0] - (centers[1] - centers[0]) * 0.58
        ends = centers[1] + (centers[1] - centers[0]) * 0.6
        header_y = max(w[3] for w, _ in headers)
        code_lo, code_hi = _code_x_bounds(page, header_y, starts) or (
            page.width * 0.43,
            page.width * 0.50,
        )
        if kind != "balance" and span is None:
            if context:
                context.clear()
            return [], [
                f"Trang {page.page}: chưa hỗ trợ tự gán kỳ cho bảng không rõ giai đoạn ba tháng."
            ]
        units = ["VND" if re.search(r"\bVND\b", page.text[:1000]) else None] * 2
        if not all(units):
            if context:
                context.clear()
            return [], [f"Trang {page.page}: thiếu đơn vị tiền tệ rõ ràng."]
    lines = spatial_lines(page.words)
    chunks = []
    for row_index, (y, words) in enumerate(lines):
        if y <= header_y + 10 or y > page.height * 0.88:
            continue
        code_words = [
            w
            for w in words
            if code_lo < (w[0] + w[2]) / 2 < code_hi
            and w[4].strip(".") in METRICS[kind]
        ]
        if not code_words:
            code_words = [
                w
                for w in page.secondary_words
                if abs((w[1] + w[3]) / 2 - y) <= 4
                and code_lo < (w[0] + w[2]) / 2 < code_hi
                and w[4].strip(".") in METRICS[kind]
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
        values = []
        bbox = [
            max(0, min(w[0] for w in words) - 2),
            min(w[1] for w in words) - 3,
            min(page.width, max(w[2] for w in words) + 2),
            max(w[3] for w in words) + 3,
        ]
        for col, (_, dt) in enumerate(headers):
            col_words = [
                w
                for w in words
                if starts <= (w[0] + w[2]) / 2 <= ends
                and (((w[0] + w[2]) / 2 < boundary) == (col == 0))
            ]
            if page.ocr_engine == "colab_gpu" and any(
                (col == 0 and w[2] > boundary + 4)
                or (col == 1 and w[0] < boundary - 4)
                or (
                    len(str(w[4]).split()) > 1
                    and len(re.findall(r"\d[\d.,]*", str(w[4]))) > 1
                )
                for w in col_words
            ):
                col_words = []
            tokens = [w[4] for w in col_words]
            raw = "".join(tokens)
            value = money(raw)
            recognition_note = code_note
            if value is None and page.secondary_words:
                alternative = "".join(
                    w[4]
                    for w in sorted(page.secondary_words, key=lambda w: w[0])
                    if abs((w[1] + w[3]) / 2 - y) <= 4
                    and starts <= (w[0] + w[2]) / 2 <= ends
                    and (((w[0] + w[2]) / 2 < boundary) == (col == 0))
                )
                if money(alternative) is not None:
                    recognition_note = (code_note or "") + (
                        f" OCR bổ sung: {raw} → {alternative}; chưa xác minh thủ công."
                    )
                    raw, value = alternative, money(alternative)
                    warnings.append(f"Trang {page.page}, mã {code}, cột {dt}: {recognition_note}")
            if value is None:
                warnings.append(
                    f"Trang {page.page}, mã {code}, cột {dt}: số OCR không chắc chắn ({raw}); bỏ khỏi phép tính."
                )
                continue
            period, period_kind = _format_period(dt, kind, span)
            values.append(
                {
                    "metric": METRICS[kind][code],
                    "metric_code": code,
                    "value": value,
                    "raw_value": raw,
                    "period": dt.year,
                    "period_label": period,
                    "period_kind": period_kind,
                    "unit": "VND",
                    "statement": kind,
                    "recognition_note": recognition_note,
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
        chunks.append(
            Chunk(
                id=_stable_id(document.id, page.page, kind, code, row_index),
                document_id=document.id,
                source=document.source,
                page=page.page,
                ticker=document.ticker,
                year=document.year,
                scope=document.scope,
                text=f"{METRICS[kind][code]} (mã {code}; {document.scope}): {body}",
                bbox=bbox,
                extraction_method=page.extraction_method,
                financial_rows=values,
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
                    "boundary": boundary,
                    "starts": starts,
                    "ends": ends,
                    "code_bounds": (code_lo, code_hi),
                    "page_num": page.page,
                }
            )
    return chunks, warnings
