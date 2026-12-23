import hashlib
import json
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import Any

import pymupdf
from bs4 import BeautifulSoup

from .models import Chunk, Document, OCRSpan, PageContent, StructuredTable
from .text_utils import fold

PAGE_MARKER = re.compile(r"^=====\s*PAGE\s+(\d+)\s*=====\s*$", re.MULTILINE | re.IGNORECASE)

_CONSOLIDATED_TITLE_RE = re.compile(
    r"\b(?:"
    r"(?:bao cao tai chinh|bctc)(?: (?:tom tat|giua nien do|ban nien|quy [ivx1-4]+|nam 20\d{2}|da duoc kiem toan|da duoc soat xet)){0,5} hop nhat"
    r"|(?:bang can doi ke toan|bao cao tinh hinh tai chinh|bao cao ket qua(?: hoat dong)? kinh doanh|bao cao luu chuyen tien te|(?:ban )?thuyet minh bao cao tai chinh)(?: (?:tom tat|giua nien do|ban nien|quy [ivx1-4]+)){0,4} hop nhat"
    r"|consolidated (?:interim |condensed |audited |reviewed )*(?:financial statements|balance sheet|statement of financial position|income statement|statement of income|statement of profit or loss|cash flow statement|statement of cash flows)"
    r")\b"
)
_SEPARATE_TITLE_RE = re.compile(
    r"\b(?:"
    r"(?:bao cao tai chinh|bctc)(?: (?:tom tat|giua nien do|ban nien|quy [ivx1-4]+|nam 20\d{2}|da duoc kiem toan|da duoc soat xet)){0,5} rieng(?!\s+(?:cua cong ty me|biet|re\b|le\s+cua))"
    r"|(?:bang can doi ke toan|bao cao tinh hinh tai chinh|bao cao ket qua(?: hoat dong)? kinh doanh|bao cao luu chuyen tien te|(?:ban )?thuyet minh bao cao tai chinh)(?: (?:tom tat|giua nien do|ban nien|quy [ivx1-4]+)){0,4} rieng(?!\s+(?:cua cong ty me|biet|re\b))"
    r"|(?:separate|standalone) (?:interim |condensed |audited |reviewed )*(?:financial statements|balance sheet|statement of financial position|income statement|statement of income|statement of profit or loss|cash flow statement|statement of cash flows)"
    r")\b"
)
_SEPARATE_CROSS_REF_RE = re.compile(
    r"\b(?:ket hop voi|doc cung|doc kem|cung lap|dong thoi lap|ngoai ra.*lap|phat hanh)\s+"
    r"(?:bao cao tai chinh|bctc)(?: [a-z0-9]+){0,4} rieng\b"
)


def detect_report_scope(pages: list[PageContent]) -> str:
    """Determine report scope ('consolidated' | 'separate' | 'unknown') from cover & statement titles."""
    from .financial_tables import statement_kind

    def _clean_header(raw: str, limit: int = 550) -> str:
        folded_head = re.sub(r"\s+", " ", fold(raw[:limit])).strip()
        return _SEPARATE_CROSS_REF_RE.sub(" ", folded_head)

    # 1. Statement page headers carry the most authoritative scope titles.
    stmt_consolidated = 0
    stmt_separate = 0
    for page in pages[:25]:
        if statement_kind(page.text) in {"balance", "income", "cashflow"}:
            head = _clean_header(page.text, 550)
            if _CONSOLIDATED_TITLE_RE.search(head):
                stmt_consolidated += 1
            if _SEPARATE_TITLE_RE.search(head):
                stmt_separate += 1
    if stmt_consolidated > stmt_separate:
        return "consolidated"
    if stmt_separate > stmt_consolidated:
        return "separate"

    # 2. Cover pages (first 3 pages): check formal report titles, prioritizing consolidated over incidental mentions.
    cover_consolidated = 0
    cover_separate = 0
    cover_parent_only = False
    for page in pages[:3]:
        head = _clean_header(page.text, 600)
        if _CONSOLIDATED_TITLE_RE.search(head):
            cover_consolidated += 1
        if _SEPARATE_TITLE_RE.search(head):
            cover_separate += 1
        elif re.search(r"\b(?:bao cao tai chinh|bctc) rieng cua cong ty me\b", head):
            cover_parent_only = True
    if cover_consolidated > 0 and cover_consolidated >= cover_separate:
        return "consolidated"
    if cover_separate > 0 or (cover_parent_only and cover_consolidated == 0):
        return "separate"

    # 3. Remaining early pages (up to page 12): match only formal report/statement title patterns.
    early_consolidated = 0
    early_separate = 0
    for page in pages[3:12]:
        head = _clean_header(page.text, 450)
        if _CONSOLIDATED_TITLE_RE.search(head):
            early_consolidated += 1
        if _SEPARATE_TITLE_RE.search(head):
            early_separate += 1
    if early_consolidated > early_separate:
        return "consolidated"
    if early_separate > early_consolidated:
        return "separate"
    return "unknown"


def _stable_id(*parts: object) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:16]


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class DocumentLoader:
    def __init__(
        self,
        ocr_enabled=False,
        ocr_language="vie+eng",
        tessdata=None,
        cache_dir=None,
        best_tessdata=None,
        *,
        ocr_backend="tesseract",
        fallback_to_tesseract=True,
        vietocr_weights=None,
        detector_path=None,
        table_backend="none",
        table_model_path=None,
        table_cell_ocr_fallback=True,
        layout_backend="none",
        layout_model_path=None,
        layout_format="auto",
        chart_extraction_enabled=True,
        colab_table_pipeline_enabled=False,
        colab_settings=None,
    ):
        self.ocr_enabled = ocr_enabled
        self.ocr_language = ocr_language
        self.tessdata = tessdata
        self.cache_dir = cache_dir
        self.best_tessdata = best_tessdata
        if ocr_backend not in {"tesseract", "vietocr", "colab_gpu"}:
            raise ValueError("Unsupported OCR backend")
        if table_backend not in {"none", "slanet_plus", "colab_gpu"}:
            raise ValueError("Unsupported table backend")
        if layout_backend not in {"none", "heuristic", "yolo", "colab_gpu"}:
            raise ValueError("Unsupported layout backend")
        self.ocr_backend = ocr_backend
        self.fallback_to_tesseract = fallback_to_tesseract
        self.vietocr_weights = vietocr_weights
        self.detector_path = detector_path
        self.table_backend = table_backend
        self.table_model_path = table_model_path
        self.table_cell_ocr_fallback = table_cell_ocr_fallback
        self.layout_backend = layout_backend
        self.layout_model_path = layout_model_path
        self.layout_format = layout_format
        self.chart_extraction_enabled = chart_extraction_enabled
        self.colab_table_pipeline_enabled = colab_table_pipeline_enabled
        self.colab_settings = colab_settings
        self._vietocr = None
        self._table_model = None
        self._layout_model = None

    def _cache_signature(self):
        def identity(path):
            if not path:
                return None
            p = Path(path).resolve()
            if not p.exists():
                return [str(p), "missing"]
            stat = p.stat()
            return [str(p), stat.st_size, stat.st_mtime_ns]

        config = [
            "v9-upright-ocr-adaptive-scale",
            self.ocr_enabled,
            self.ocr_language,
            self.ocr_backend,
            self.fallback_to_tesseract,
            identity(self.tessdata),
            identity(self.best_tessdata),
            identity(self.vietocr_weights),
            identity(self.detector_path),
            self.table_backend,
            identity(self.table_model_path),
            self.table_cell_ocr_fallback,
            self.layout_backend,
            identity(self.layout_model_path),
            self.layout_format,
            self.chart_extraction_enabled,
            self.colab_table_pipeline_enabled,
            bool(self.colab_settings and getattr(self.colab_settings, "colab_ocr_enabled", False)),
            int(getattr(self.colab_settings, "colab_ocr_dpi", 200) or 200)
            if self.colab_settings
            else 200,
            getattr(self.colab_settings, "colab_table_engine", None)
            if self.colab_settings
            else None,
            bool(self.colab_settings and getattr(self.colab_settings, "colab_chart_enabled", True)),
            getattr(self.colab_settings, "colab_cache_tag", None)
            if self.colab_settings
            else None,
        ]
        return hashlib.sha256(json.dumps(config).encode()).hexdigest()[:20]

    @staticmethod
    def _upright_text_from_words(page, words: list[list[Any]]) -> str:
        """Assemble reading-order text using upright display coordinates on rotated pages."""
        if not words:
            return ""
        rot_mat = page.rotation_matrix
        projected: list[tuple[float, float, float, str]] = []
        for w in words:
            if len(w) < 5:
                continue
            token = str(w[4]).strip()
            if not token:
                continue
            rect = pymupdf.Rect(float(w[0]), float(w[1]), float(w[2]), float(w[3])) * rot_mat
            projected.append(((rect.y0 + rect.y1) / 2.0, rect.x0, max(rect.height, 4.0), token))
        if not projected:
            return ""
        projected.sort(key=lambda item: (item[0], item[1]))
        lines: list[list[tuple[float, str]]] = []
        line_ys: list[float] = []
        line_tols: list[float] = []
        for cy, x0, h, token in projected:
            if lines and abs(cy - line_ys[-1]) <= max(4.0, min(line_tols[-1], h) * 0.55):
                lines[-1].append((x0, token))
                n = len(lines[-1])
                line_ys[-1] = (line_ys[-1] * (n - 1) + cy) / n
            else:
                lines.append([(x0, token)])
                line_ys.append(cy)
                line_tols.append(h)
        return "\n".join(
            " ".join(tok for _, tok in sorted(line, key=lambda item: item[0])) for line in lines
        )

    def _ocr_page_via_tesseract(self, page, tessdata: str | None) -> tuple[str, list[list[Any]]]:
        from .ocr_backends import compute_adaptive_render_scale, pixel_box_to_pdf

        rotation = int(page.rotation) % 360
        scale = compute_adaptive_render_scale(
            page.rect.width, page.rect.height, dpi=300, max_side=3600
        )
        effective_dpi = max(72, min(300, round(scale * 72.0)))
        if rotation == 0:
            tp = page.get_textpage_ocr(
                language=self.ocr_language, dpi=effective_dpi, full=True, tessdata=tessdata
            )
            return (
                page.get_text("text", textpage=tp, sort=True),
                page.get_text("words", textpage=tp),
            )

        # MuPDF's get_textpage_ocr clips rotated (90/270) pages against page.rect.width
        # along the unrotated axis, truncating ~30% of the page. Render upright pixmap first,
        # run pdfocr_tobytes, and back-project word boxes via pixel_box_to_pdf.
        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False
        )
        rendered_size = (int(pix.width), int(pix.height))
        origin = (int(pix.x), int(pix.y))
        ocr_pdf_bytes = pix.pdfocr_tobytes(language=self.ocr_language, tessdata=tessdata)
        mapped_words: list[list[Any]] = []
        with pymupdf.open(stream=ocr_pdf_bytes, filetype="pdf") as ocr_doc:
            ocr_page = ocr_doc[0]
            sx = float(pix.width) / max(float(ocr_page.rect.width), 1.0)
            sy = float(pix.height) / max(float(ocr_page.rect.height), 1.0)
            text = ocr_page.get_text("text", sort=True)
            for w in ocr_page.get_text("words"):
                px_box = [float(w[0]) * sx, float(w[1]) * sy, float(w[2]) * sx, float(w[3]) * sy]
                try:
                    pdf_box = pixel_box_to_pdf(
                        px_box,
                        page,
                        scale,
                        origin,
                        rotation=rotation,
                        rendered_size=rendered_size,
                    )
                except ValueError:
                    continue
                mapped_words.append([*pdf_box, w[4], *w[5:]])
        return text, mapped_words

    def _tesseract(self, page):
        return self._ocr_page_via_tesseract(page, self.tessdata)

    def _colab_runtime_flags(self) -> tuple[bool, bool, int]:
        use_colab_ocr = (
            self.ocr_backend == "colab_gpu"
            or (self.colab_settings and getattr(self.colab_settings, "colab_ocr_enabled", False))
        )
        attempted_colab = bool(
            use_colab_ocr and self.colab_settings and getattr(self.colab_settings, "colab_gpu_url", None)
        )
        use_colab_page_pipeline = bool(
            attempted_colab
            and (
                self.colab_table_pipeline_enabled
                or self.table_backend == "colab_gpu"
                or self.layout_backend == "colab_gpu"
            )
        )
        dpi = int(getattr(self.colab_settings, "colab_ocr_dpi", 200) or 200) if self.colab_settings else 200
        return attempted_colab, use_colab_page_pipeline, dpi

    @staticmethod
    def _image_union_area(page) -> float:
        unrot_rect = page.rect * page.derotation_matrix
        rects = []
        for item in page.get_image_info():
            rect = pymupdf.Rect(item["bbox"]) & unrot_rect
            if not rect.is_empty and rect.get_area() > 0:
                rects.append(rect)
        if not rects:
            return 0.0
        xs = sorted({r.x0 for r in rects} | {r.x1 for r in rects})
        total = 0.0
        for x0, x1 in pairwise(xs):
            dx = x1 - x0
            if dx <= 0:
                continue
            ys = sorted((r.y0, r.y1) for r in rects if r.x0 <= x0 and r.x1 >= x1)
            if not ys:
                continue
            cur0, cur1 = ys[0]
            for y0, y1 in ys[1:]:
                if y0 <= cur1:
                    cur1 = max(cur1, y1)
                else:
                    total += dx * (cur1 - cur0)
                    cur0, cur1 = y0, y1
            total += dx * (cur1 - cur0)
        return total

    @staticmethod
    def _page_needs_ocr(page, native_text: str) -> bool:
        image_area = DocumentLoader._image_union_area(page)
        stripped = native_text.strip()
        return len(stripped) < 30 or (
            len(stripped) < 500 and image_area > page.rect.get_area() * 0.65
        )

    DEFAULT_COLAB_MAX_SIDE = 2400

    @classmethod
    def _render_colab_bytes(
        cls,
        page,
        dpi: int = 200,
        max_side: int | None = DEFAULT_COLAB_MAX_SIDE,
    ):
        """Render an upright RGB JPEG for Colab OCR with adaptive max-side downscaling.

        Preserves ``page.rotation`` so rotated scans (e.g. ``rotation=270``) render
        upright instead of sideways, while capping oversized pages (e.g. ``HOT``) so
        the longest edge never exceeds ``max_side`` pixels.
        """
        from .ocr_backends import PageRenderMeta, compute_adaptive_render_scale

        rotation = int(page.rotation) % 360
        upright_rect = page.rect
        scale = compute_adaptive_render_scale(
            upright_rect.width,
            upright_rect.height,
            dpi=dpi,
            max_side=max_side,
        )
        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False
        )
        if max_side is not None and max(pix.width, pix.height) > max_side:
            scale = scale * (float(max_side) / float(max(pix.width, pix.height)))
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False
            )
        meta = PageRenderMeta(
            rotation=rotation,
            scale=scale,
            origin=(int(pix.x), int(pix.y)),
            rendered_size=(int(pix.width), int(pix.height)),
        )
        return pix.tobytes("jpg", jpg_quality=90), meta

    @staticmethod
    def _fetch_colab_payload(
        colab_settings,
        img_bytes: bytes,
        *,
        dpi: int,
        use_page_pipeline: bool,
        page_num: int,
    ) -> tuple[str, dict, list[str]]:
        from .colab_client import ColabGPUError, ocr_page_remote, parse_page_remote

        extra_warnings: list[str] = []
        if use_page_pipeline:
            try:
                return "page_parse", parse_page_remote(colab_settings, img_bytes, dpi=dpi), extra_warnings
            except ColabGPUError as pipe_exc:
                extra_warnings.append(
                    f"Trang {page_num}: Colab page/parse fallback sang /v1/ocr ({pipe_exc})."
                )
        return "ocr", ocr_page_remote(colab_settings, img_bytes, dpi=dpi), extra_warnings

    @staticmethod
    def _safe_pixel_box_to_pdf(
        raw_box: Any,
        page,
        scale: float,
        origin: tuple[int, int] = (0, 0),
        *,
        rotation: int | None = None,
        rendered_size: tuple[int, int] | None = None,
    ) -> list[float] | None:
        from .ocr_backends import pixel_box_to_pdf

        try:
            return pixel_box_to_pdf(
                raw_box,
                page,
                scale,
                origin,
                rotation=rotation,
                rendered_size=rendered_size,
            )
        except ValueError:
            return None

    @classmethod
    def _decode_colab_ocr_spans(
        cls,
        page,
        payload: dict,
        scale: float,
        origin: tuple[int, int] = (0, 0),
        warnings: list[str] | None = None,
        *,
        rotation: int | None = None,
        rendered_size: tuple[int, int] | None = None,
    ) -> list[OCRSpan]:
        spans = []
        skipped = 0
        for item in payload.get("lines", []):
            text = str(item.get("text") or "").strip()
            raw_box = item.get("bbox")
            if not text or not raw_box:
                continue
            pdf_box = cls._safe_pixel_box_to_pdf(
                raw_box,
                page,
                scale,
                origin,
                rotation=rotation,
                rendered_size=rendered_size,
            )
            if pdf_box is None:
                skipped += 1
                continue
            conf = item.get("confidence")
            spans.append(
                OCRSpan(text=text, bbox=pdf_box, confidence=float(conf) if conf is not None else None)
            )
        if skipped > 0 and warnings is not None:
            warnings.append(f"Bỏ qua {skipped} vùng chữ OCR có tọa độ ngoài trang hoặc không hợp lệ.")
        return spans

    @staticmethod
    def _dedupe_boxes(
        boxes: list[list[float]],
        *,
        iou_threshold: float = 0.70,
        containment_threshold: float = 0.85,
    ) -> list[list[float]]:
        valid: list[tuple[float, list[float]]] = []
        for box in boxes:
            if len(box) != 4:
                continue
            x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
            if area <= 0.0:
                continue
            valid.append((area, [x0, y0, x1, y1]))
        valid.sort(key=lambda item: item[0], reverse=True)
        kept: list[tuple[float, list[float]]] = []
        for area, box in valid:
            duplicate = False
            for k_area, k_box in kept:
                ix0 = max(box[0], k_box[0])
                iy0 = max(box[1], k_box[1])
                ix1 = min(box[2], k_box[2])
                iy1 = min(box[3], k_box[3])
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                inter = (ix1 - ix0) * (iy1 - iy0)
                union = area + k_area - inter
                iou = inter / union if union > 0.0 else 0.0
                containment = inter / min(area, k_area)
                if iou >= iou_threshold or containment >= containment_threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append((area, box))
        return [box for _, box in kept]

    @classmethod
    def _decode_colab_page_payload(
        cls,
        page,
        payload: dict,
        scale: float,
        origin: tuple[int, int] = (0, 0),
        *,
        rotation: int | None = None,
        rendered_size: tuple[int, int] | None = None,
    ) -> tuple[list[OCRSpan], list[list[float]], list[list[float]], list[StructuredTable], list[str]]:
        extra_warnings: list[str] = list(payload.get("warnings", []))
        spans = cls._decode_colab_ocr_spans(
            page,
            payload,
            scale,
            origin,
            extra_warnings,
            rotation=rotation,
            rendered_size=rendered_size,
        )
        skipped_regions = 0

        table_bboxes = []
        for box in payload.get("tables", []):
            if not box:
                continue
            pdf_box = cls._safe_pixel_box_to_pdf(
                box, page, scale, origin, rotation=rotation, rendered_size=rendered_size
            )
            if pdf_box is None:
                skipped_regions += 1
                continue
            table_bboxes.append(pdf_box)
        table_bboxes = cls._dedupe_boxes(table_bboxes)

        chart_bboxes = []
        for box in payload.get("charts", []):
            if not box:
                continue
            pdf_box = cls._safe_pixel_box_to_pdf(
                box, page, scale, origin, rotation=rotation, rendered_size=rendered_size
            )
            if pdf_box is None:
                skipped_regions += 1
                continue
            chart_bboxes.append(pdf_box)
        chart_bboxes = cls._dedupe_boxes(chart_bboxes)

        structured_tables = []
        for tbl in payload.get("structured_tables", []):
            raw_tbl_box = tbl.get("bbox")
            if not raw_tbl_box:
                continue
            tbl_box = cls._safe_pixel_box_to_pdf(
                raw_tbl_box, page, scale, origin, rotation=rotation, rendered_size=rendered_size
            )
            if tbl_box is None:
                skipped_regions += 1
                continue
            mapped_cells = []
            for cell in tbl.get("cells", []):
                raw_cell_box = cell.get("bbox")
                if raw_cell_box is not None:
                    cell_box = cls._safe_pixel_box_to_pdf(
                        raw_cell_box,
                        page,
                        scale,
                        origin,
                        rotation=rotation,
                        rendered_size=rendered_size,
                    )
                    if cell_box is None:
                        skipped_regions += 1
                else:
                    cell_box = None
                mapped_cells.append(
                    {
                        "row": int(cell["row"]),
                        "col": int(cell["col"]),
                        "row_span": int(cell.get("row_span", 1)),
                        "col_span": int(cell.get("col_span", 1)),
                        "text": str(cell.get("text") or ""),
                        "bbox": cell_box,
                        "confidence": cell.get("confidence"),
                    }
                )
            structured_tables.append(
                StructuredTable.model_validate(
                    {
                        "bbox": tbl_box,
                        "cells": mapped_cells,
                        "engine": str(tbl.get("engine") or "slanet_plus"),
                        "region_source": str(tbl.get("region_source") or "doclayout_yolo"),
                        "warnings": list(tbl.get("warnings", [])),
                    }
                )
            )
        if skipped_regions > 0:
            extra_warnings.append(
                f"Bỏ qua {skipped_regions} vùng bảng/biểu đồ/ô có tọa độ ngoài trang hoặc không hợp lệ."
            )
        return spans, table_bboxes, chart_bboxes, structured_tables, extra_warnings

    def _colab_gpu_ocr(self, page, dpi: int = 200):
        from .colab_client import ocr_page_remote

        if not self.colab_settings:
            raise RuntimeError("Thiếu cấu hình Colab GPU API.")
        img_bytes, meta = self._render_colab_bytes(page, dpi=dpi)
        payload = ocr_page_remote(self.colab_settings, img_bytes, dpi=meta.effective_dpi)
        warnings: list[str] = list(payload.get("warnings", []))
        spans = self._decode_colab_ocr_spans(
            page,
            payload,
            meta.scale,
            meta.origin,
            warnings,
            rotation=meta.rotation,
            rendered_size=meta.rendered_size,
        )
        return spans, warnings

    def _colab_page_parse(self, page, dpi: int = 200):
        from .colab_client import parse_page_remote

        if not self.colab_settings:
            raise RuntimeError("Thiếu cấu hình Colab GPU API.")
        img_bytes, meta = self._render_colab_bytes(page, dpi=dpi)
        payload = parse_page_remote(self.colab_settings, img_bytes, dpi=meta.effective_dpi)
        return self._decode_colab_page_payload(
            page,
            payload,
            meta.scale,
            meta.origin,
            rotation=meta.rotation,
            rendered_size=meta.rendered_size,
        )

    @staticmethod
    def _safe_fetch_colab_payload(
        colab_settings,
        img_bytes: bytes,
        *,
        dpi: int,
        use_page_pipeline: bool,
        page_num: int,
    ) -> tuple[str, dict | Exception, list[str]]:
        try:
            return DocumentLoader._fetch_colab_payload(
                colab_settings,
                img_bytes,
                dpi=dpi,
                use_page_pipeline=use_page_pipeline,
                page_num=page_num,
            )
        except (ImportError, RuntimeError, ValueError, OSError) as exc:
            return "error", exc, []

    def _extract_page(
        self,
        page,
        *,
        statement_hint: str | None = None,
        document_stub: Document | None = None,
        prefetched_colab: tuple[str, dict | Exception, list[str], Any] | None = None,
    ) -> tuple[PageContent, bool]:
        """Return content and whether it is safe to cache (no transient fallback)."""
        words = page.get_text("words")
        if int(page.rotation) % 360 != 0 and words:
            native_text = self._upright_text_from_words(page, words)
        else:
            native_text = page.get_text("text", sort=True)
        text = native_text
        method, engine = "text", None
        spans, warnings = [], []
        cacheable = True
        needs_ocr = self._page_needs_ocr(page, native_text)
        attempted_colab, use_colab_page_pipeline, colab_dpi = self._colab_runtime_flags()
        active_backend = "colab_gpu" if attempted_colab else self.ocr_backend
        remote_table_bboxes, remote_chart_bboxes, remote_structured_tables = [], [], []
        if needs_ocr and self.ocr_enabled:
            try:
                if attempted_colab:
                    if prefetched_colab is not None:
                        kind, payload_or_exc, extra_warnings, meta = prefetched_colab
                        if isinstance(payload_or_exc, Exception):
                            raise payload_or_exc
                        warnings.extend(extra_warnings)
                        if kind == "page_parse":
                            (
                                spans,
                                remote_table_bboxes,
                                remote_chart_bboxes,
                                remote_structured_tables,
                                remote_warnings,
                            ) = self._decode_colab_page_payload(
                                page,
                                payload_or_exc,
                                meta.scale,
                                meta.origin,
                                rotation=meta.rotation,
                                rendered_size=meta.rendered_size,
                            )
                        else:
                            remote_warnings = list(payload_or_exc.get("warnings", []))
                            spans = self._decode_colab_ocr_spans(
                                page,
                                payload_or_exc,
                                meta.scale,
                                meta.origin,
                                remote_warnings,
                                rotation=meta.rotation,
                                rendered_size=meta.rendered_size,
                            )
                    elif use_colab_page_pipeline:
                        from .colab_client import ColabGPUError

                        try:
                            (
                                spans,
                                remote_table_bboxes,
                                remote_chart_bboxes,
                                remote_structured_tables,
                                remote_warnings,
                            ) = self._colab_page_parse(page, dpi=colab_dpi)
                        except ColabGPUError as pipe_exc:
                            warnings.append(
                                f"Trang {page.number + 1}: Colab page/parse fallback sang /v1/ocr ({pipe_exc})."
                            )
                            spans, remote_warnings = self._colab_gpu_ocr(page, dpi=colab_dpi)
                    else:
                        spans, remote_warnings = self._colab_gpu_ocr(page, dpi=colab_dpi)
                    if not any(s.text.strip() for s in spans):
                        raise RuntimeError("Colab GPU OCR không nhận được dòng chữ nào")
                    text = "\n".join(s.text for s in spans)
                    words = [[*s.bbox, s.text, 0, n, 0] for n, s in enumerate(spans)]
                    warnings.extend(remote_warnings)
                    engine = "colab_gpu"
                elif self.ocr_backend == "vietocr":
                    from .ocr_backends import VietOCRBackend

                    if self._vietocr is None:
                        self._vietocr = VietOCRBackend(
                            weights_path=self.vietocr_weights,
                            detector_path=self.detector_path,
                            device="cpu",
                        )
                    result = self._vietocr.extract(page, dpi=300)
                    spans = [
                        OCRSpan(text=s.text, bbox=list(s.bbox), confidence=s.confidence)
                        for s in result.lines
                    ]
                    if not any(s.text.strip() for s in spans):
                        raise RuntimeError("VietOCR không nhận được dòng chữ nào")
                    text = "\n".join(s.text for s in spans)
                    # Preserve whole-line boxes; never invent positions of individual words.
                    words = [[*s.bbox, s.text, 0, n, 0] for n, s in enumerate(spans)]
                    warnings.extend(result.warnings)
                    engine = "vietocr"
                elif self.ocr_backend == "colab_gpu":
                    raise RuntimeError("Chưa cấu hình COLAB_GPU_URL cho OCR backend colab_gpu.")
                else:
                    text, words = self._tesseract(page)
                    engine = "tesseract"
                method = "ocr"
            except (ImportError, RuntimeError, ValueError, OSError) as exc:
                cacheable = False
                warnings.append(f"Trang {page.number + 1}: {active_backend} thất bại: {exc}")
                if active_backend in {"vietocr", "colab_gpu"} and not self.fallback_to_tesseract:
                    raise RuntimeError(warnings[-1]) from exc
                if active_backend in {"vietocr", "colab_gpu"} and self.fallback_to_tesseract:
                    try:
                        text, words = self._tesseract(page)
                        method, engine = "ocr", "tesseract"
                        spans = []
                        warnings.append(f"Trang {page.number + 1}: đã dùng Tesseract dự phòng.")
                    except (RuntimeError, ValueError, OSError) as fallback_exc:
                        warnings.append(f"Tesseract dự phòng thất bại: {fallback_exc}")
        elif needs_ocr:
            warnings.append(
                f"Trang {page.number + 1}: ít văn bản; cần bật OCR nếu đây là trang scan."
            )
        tables, table_bboxes, chart_bboxes = [], [], []
        # Skip PyMuPDF native vector table finder on pure image-only scanned pages.
        if method != "ocr" or native_text.strip():
            try:
                for table in page.find_tables().tables:
                    tables.append(table.extract())
                    table_bboxes.append(list(table.bbox))
            except (RuntimeError, ValueError, TypeError):
                warnings.append(f"Trang {page.number + 1}: không trích xuất được bảng gốc.")

        if remote_table_bboxes and not table_bboxes:
            table_bboxes = remote_table_bboxes
        if remote_chart_bboxes:
            chart_bboxes = remote_chart_bboxes

        if self.layout_backend == "heuristic" or (
            self.layout_backend == "colab_gpu" and not needs_ocr
        ):
            from .layout_detector import detect_heuristic_layout

            layout = detect_heuristic_layout(page)
            if not table_bboxes:
                table_bboxes = layout["tables"]
            if not chart_bboxes:
                chart_bboxes = layout["charts"]
        elif self.layout_backend == "yolo":
            try:
                from .layout_detector import LayoutDetectionError, YOLOLayoutDetector

                if self._layout_model is None:
                    self._layout_model = YOLOLayoutDetector(
                        self.layout_model_path, layout_format=self.layout_format
                    )
                layout = self._layout_model.detect(page)
                if layout["tables"]:
                    table_bboxes = layout["tables"]
                chart_bboxes = layout["charts"]
            except (ImportError, LayoutDetectionError, RuntimeError, ValueError, OSError) as exc:
                cacheable = False
                warnings.append(f"Trang {page.number + 1}: nhận diện layout YOLO thất bại: {exc}")

        chart_results = []
        if self.chart_extraction_enabled and chart_bboxes:
            from .chart_reader import ChartReader

            stub = document_stub or Document(id="pending", source="pending", pages=[])
            reader = ChartReader(colab_settings=self.colab_settings)
            for item in reader.extract_from_page(page, page.number + 1, chart_bboxes, stub):
                if item.data_points or item.chunk:
                    chart_results.append(item.model_dump())

        content = PageContent(
            page=page.number + 1,
            text=re.sub(r"[^\S\n]{2,}", " ", text),
            tables=tables,
            table_bboxes=table_bboxes,
            chart_bboxes=chart_bboxes,
            chart_results=chart_results,
            warnings=warnings,
            words=words,
            width=page.cropbox.width,
            height=page.cropbox.height,
            rotation=int(page.rotation) % 360,
            extraction_method=method,
            ocr_engine=engine,
            ocr_lines=spans,
            structured_tables=remote_structured_tables,
        )
        from .financial_tables import statement_kind

        active_kind = statement_kind(text) or statement_hint
        if engine == "tesseract" and self.best_tessdata and active_kind:
            try:
                _, sec_words = self._ocr_page_via_tesseract(page, self.best_tessdata)
                content.secondary_words = [list(word) for word in sec_words]
            except (RuntimeError, ValueError, OSError):
                cacheable = False
                content.warnings.append(f"Trang {content.page}: OCR bổ sung không thành công.")
        if engine == "tesseract":
            from .ocr_recovery import recover_codes

            recover_codes(page, content, self.tessdata, statement_hint=statement_hint)
        if self.table_backend == "slanet_plus" and not content.structured_tables:
            try:
                from .table_structure import SLANetTableBackend

                if self._table_model is None:
                    self._table_model = SLANetTableBackend(model_path=self.table_model_path)
                lines = spans or [OCRSpan(text=w[4], bbox=list(w[:4])) for w in words]
                cell_recognizer = None
                if (
                    self.table_cell_ocr_fallback
                    and engine == "vietocr"
                    and self._vietocr is not None
                    and hasattr(self._vietocr, "recognize_images")
                ):
                    cell_recognizer = self._vietocr
                found = self._table_model.extract_tables(
                    page,
                    lines,
                    regions=table_bboxes or None,
                    cell_recognizer=cell_recognizer,
                )
                content.structured_tables = [StructuredTable.model_validate(t) for t in found]
                for table in content.structured_tables:
                    content.warnings.extend(table.warnings)
            except (ImportError, RuntimeError, ValueError, OSError) as exc:
                cacheable = False
                content.warnings.append(f"Trang {content.page}: nhận cấu trúc bảng thất bại: {exc}")
        return content, cacheable

    def load(
        self, path: Path, ticker: str | None = None, year: int | None = None, progress=None
    ) -> Document:
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        file_digest = _sha256_file(path)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            pages = self._load_pdf(path, progress, file_digest=file_digest)
        elif suffix in {".html", ".htm"}:
            pages = [
                PageContent(
                    page=1,
                    text=BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser").get_text(
                        " ", strip=True
                    ),
                )
            ]
        elif suffix in {".txt", ".md"}:
            pages = self._load_text(path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
        from .financial_tables import detect_accounting_standard

        scope = detect_report_scope(pages)
        accounting_standard = detect_accounting_standard(pages, year=year)
        return Document(
            id=_stable_id("v4", file_digest, ticker, year),
            source=str(path),
            ticker=ticker,
            year=year,
            pages=pages,
            name=path.name,
            scope=scope,
            accounting_standard=accounting_standard,
        )

    def _load_pdf(self, path: Path, progress=None, *, file_digest: str | None = None) -> list[PageContent]:
        from .financial_tables import statement_kind

        cache_root = None
        if self.cache_dir:
            digest = file_digest or _sha256_file(path)
            cache_root = Path(self.cache_dir) / f"{digest}-{self._cache_signature()}"
            cache_root.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise ValueError("PDF có mật khẩu. Hãy cung cấp bản đã mở khóa.")
            total = len(pdf)
            pages: list[PageContent] = []
            statement_hint = None

            def _record_page(content: PageContent, cache_file: Path | None, cacheable: bool) -> None:
                nonlocal statement_hint
                pages.append(content)
                detected = statement_kind(content.text)
                statement_hint = detected or (statement_hint if content.words else None)
                if cache_file and cacheable:
                    cache_file.write_text(content.model_dump_json(), encoding="utf-8")
                if progress:
                    progress(len(pages), total)

            attempted_colab, use_colab_page_pipeline, colab_dpi = self._colab_runtime_flags()
            workers = (
                max(1, int(getattr(self.colab_settings, "colab_ocr_workers", 2) or 1))
                if self.colab_settings
                else 1
            )
            can_pipeline = (
                attempted_colab
                and self.ocr_enabled
                and workers > 1
                and "_colab_gpu_ocr" not in self.__dict__
                and "_colab_page_parse" not in self.__dict__
            )
            if not can_pipeline:
                for i, page in enumerate(pdf):
                    cache_file = cache_root / f"{i + 1}.json" if cache_root else None
                    if cache_file and cache_file.exists():
                        content = PageContent.model_validate_json(
                            cache_file.read_text(encoding="utf-8")
                        )
                        _record_page(content, None, False)
                        continue
                    content, cacheable = self._extract_page(page, statement_hint=statement_hint)
                    _record_page(content, cache_file, cacheable)
                return pages

            pending: deque[tuple] = deque()
            in_flight_limit = workers + 1

            def _drain_one() -> None:
                kind, page_obj, cache_file, item, meta = pending.popleft()
                if kind == "cached":
                    _record_page(item, None, False)
                    return
                if kind == "sync":
                    content, cacheable = self._extract_page(page_obj, statement_hint=statement_hint)
                    _record_page(content, cache_file, cacheable)
                    return
                fetch_kind, payload_or_exc, extra_warnings = item.result()
                content, cacheable = self._extract_page(
                    page_obj,
                    statement_hint=statement_hint,
                    prefetched_colab=(fetch_kind, payload_or_exc, extra_warnings, meta),
                )
                _record_page(content, cache_file, cacheable)

            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="colab-ocr") as pool:
                try:
                    for i, page in enumerate(pdf):
                        cache_file = cache_root / f"{i + 1}.json" if cache_root else None
                        if cache_file and cache_file.exists():
                            cached = PageContent.model_validate_json(
                                cache_file.read_text(encoding="utf-8")
                            )
                            pending.append(("cached", page, None, cached, None))
                        else:
                            words = page.get_text("words")
                            if int(page.rotation) % 360 != 0 and words:
                                native_text = self._upright_text_from_words(page, words)
                            else:
                                native_text = page.get_text("text", sort=True)
                            if not self._page_needs_ocr(page, native_text):
                                pending.append(("sync", page, cache_file, None, None))
                            else:
                                img_bytes, meta = self._render_colab_bytes(page, dpi=colab_dpi)
                                future = pool.submit(
                                    self._safe_fetch_colab_payload,
                                    self.colab_settings,
                                    img_bytes,
                                    dpi=meta.effective_dpi,
                                    use_page_pipeline=use_colab_page_pipeline,
                                    page_num=i + 1,
                                )
                                pending.append(("colab", page, cache_file, future, meta))
                        while sum(1 for entry in pending if entry[0] == "colab") >= in_flight_limit:
                            _drain_one()
                    while pending:
                        _drain_one()
                except Exception:
                    for entry in pending:
                        if entry[0] == "colab":
                            entry[3].cancel()
                    raise
            return pages

    @staticmethod
    def _load_text(path: Path) -> list[PageContent]:
        raw = path.read_text(encoding="utf-8", errors="replace")
        matches = list(PAGE_MARKER.finditer(raw))
        if not matches:
            return [PageContent(page=1, text=re.sub(r"\s+", " ", raw).strip())]
        pages: list[PageContent] = []
        for index, match in enumerate(matches):
            start = match.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
            text = re.sub(r"\s+", " ", raw[start:end]).strip()
            pages.append(PageContent(page=int(match.group(1)), text=text))
        return pages


class Chunker:
    def __init__(self, size: int = 900, overlap: int = 120):
        if overlap >= size:
            raise ValueError("overlap must be smaller than size")
        self.size = size
        self.overlap = overlap

    def split(self, document: Document) -> list[Chunk]:
        from .financial_tables import detect_accounting_standard, extract_statement, fold
        from .graph import _NOTE_HEADING_RE, _normalize_note_ref

        doc_std = (
            document.accounting_standard
            if document.accounting_standard in {"tt99", "tt200"}
            else detect_accounting_standard(document)
        )
        effective_doc = (
            document
            if doc_std == document.accounting_standard
            else document.model_copy(update={"accounting_standard": doc_std})
        )

        chunks: list[Chunk] = []
        stitch_context: dict = {"accounting_standard": doc_std} if doc_std in {"tt99", "tt200"} else {}
        in_note_section = False
        active_note_ref: str | None = None
        for page in document.pages:
            clean = re.sub(r"\s+", " ", page.text).strip()
            folded_page = fold(clean).replace(" ", "")
            if any(
                marker in folded_page
                for marker in (
                    "banthuyetminh",
                    "thuyetminhbaocaotaichinh",
                    "notestothefinancialstatements",
                    "notestofinancialstatements",
                )
            ):
                in_note_section = True
            page_initial_note_ref = active_note_ref
            note_refs = {}
            if in_note_section:
                for match in _NOTE_HEADING_RE.finditer(clean):
                    ref = _normalize_note_ref(match.group("ref"))
                    if ref:
                        note_refs[match.start()] = ref
                if note_refs:
                    active_note_ref = note_refs[max(note_refs)]
            note_heading_positions = sorted(note_refs)

            def note_ref_at(
                position: int,
                end_position: int | None = None,
                refs: dict[int, str] = note_refs,
                positions: list[int] = note_heading_positions,
                initial_ref: str | None = page_initial_note_ref,
            ) -> str | None:
                candidates = [p for p in positions if p <= position]
                if candidates:
                    return refs[candidates[-1]]
                if positions and end_position is not None and positions[0] < end_position:
                    return refs[positions[0]]
                return initial_ref

            if page.ocr_engine == "vietocr":
                # Whole-line OCR recognizers can span multiple numeric columns; keep as evidence only.
                rows, warnings = [], [
                    f"{page.ocr_engine}: chỉ truy xuất bằng chứng; chưa tạo dữ kiện để tính toán."
                ]
            else:
                rows, warnings = extract_statement(page, effective_doc, context=stitch_context)
            for row in rows:
                row.ocr_engine = page.ocr_engine
                if row.accounting_standard == "unknown" and doc_std in {"tt99", "tt200"}:
                    row.accounting_standard = doc_std
            chunks.extend(rows)
            page.warnings.extend(warnings)
            units = set(
                re.findall(
                    r"(?:đơn vị tính|đơn vị|unit)\s*:\s*(nghìn tỷ|tỷ|triệu|nghìn|VND|đồng)",
                    page.text,
                    re.IGNORECASE,
                )
            )
            table_unit = next(iter(units)).casefold() if len(units) == 1 else None
            for index, table in enumerate(page.tables):
                chunks.append(
                    Chunk(
                        id=_stable_id(document.id, page.page, "table", index),
                        document_id=document.id,
                        source=document.source,
                        page=page.page,
                        text="\n".join(" | ".join(cell or "" for cell in row) for row in table),
                        ticker=document.ticker,
                        year=document.year,
                        table=table,
                        table_unit=table_unit,
                        bbox=page.table_bboxes[index] if index < len(page.table_bboxes) else None,
                        scope=document.scope,
                        note_ref=note_ref_at(0, len(clean)),
                        extraction_method=page.extraction_method,
                        ocr_engine=page.ocr_engine,
                        accounting_standard=doc_std,
                    )
                )
            for index, table in enumerate(page.structured_tables):
                from .table_facts import detect_table_unit, grid_to_markdown, table_cells_to_grid

                grid = table_cells_to_grid(table.cells)
                md_text = grid_to_markdown(grid)
                cell_text = "\n".join(
                    f"[hàng {c.row + 1}, cột {c.col + 1}; ô gộp {c.row_span}x{c.col_span}] {c.text}"
                    for c in table.cells
                    if c.text.strip()
                )
                text = md_text or cell_text
                if text:
                    chunks.append(
                        Chunk(
                            id=_stable_id(document.id, page.page, "structure", index),
                            document_id=document.id,
                            source=document.source,
                            page=page.page,
                            text=text,
                            ticker=document.ticker,
                            year=document.year,
                            table=grid or None,
                            table_unit=table_unit or detect_table_unit(page.text),
                            scope=document.scope,
                            note_ref=note_ref_at(0, len(clean)),
                            bbox=table.bbox,
                            extraction_method=page.extraction_method,
                            ocr_engine=page.ocr_engine,
                            table_structure_engine=table.engine,
                            table_cells=table.cells,
                            accounting_standard=doc_std,
                        )
                    )
            for index, chart in enumerate(page.chart_results):
                raw_chunk = chart.get("chunk")
                if raw_chunk:
                    chunk_id = _stable_id(document.id, page.page, "chart", index)
                    chunks.append(
                        Chunk(
                            id=chunk_id,
                            document_id=document.id,
                            source=document.source,
                            page=page.page,
                            text=raw_chunk.get("text", ""),
                            ticker=document.ticker,
                            year=document.year,
                            scope=document.scope,
                            note_ref=note_ref_at(0, len(clean)),
                            bbox=raw_chunk.get("bbox"),
                            extraction_method="chart",
                            chart_points=chart.get("data_points", []),
                            accounting_standard=doc_std,
                        )
                    )
            start = 0
            while start < len(clean):
                end = min(start + self.size, len(clean))
                if end < len(clean):
                    boundary = clean.rfind(" ", start, end)
                    if boundary > start + self.size // 2:
                        end = boundary
                text = clean[start:end].strip()
                if text:
                    chunk_id = _stable_id(document.id, page.page, start, text)
                    chunks.append(
                        Chunk(
                            id=chunk_id,
                            document_id=document.id,
                            source=document.source,
                            page=page.page,
                            text=text,
                            ticker=document.ticker,
                            year=document.year,
                            scope=document.scope,
                            note_ref=note_ref_at(start, end),
                            extraction_method=page.extraction_method,
                            ocr_engine=page.ocr_engine,
                            accounting_standard=doc_std,
                        )
                    )
                if end >= len(clean):
                    break
                start = max(end - self.overlap, start + 1)
        return chunks
