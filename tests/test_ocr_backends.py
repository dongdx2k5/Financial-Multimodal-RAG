from pathlib import Path

import numpy as np
import pymupdf
import pytest

from financial_rag.ocr_backends import (
    OCREngineUnavailable,
    OCRLine,
    OCRResult,
    PageRenderMeta,
    VietOCRBackend,
    compute_adaptive_render_scale,
    pdf_box_to_pixel,
    pixel_box_to_pdf,
    vietocr_inference_config,
)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_pixel_boxes_are_unrotated_pdf_coordinates(rotation):
    with pymupdf.open() as doc:
        page = doc.new_page(width=200, height=300)
        page.set_rotation(rotation)
        expected = pymupdf.Rect(20, 30, 80, 50)
        rendered = expected * page.rotation_matrix
        scale = 300 / 72
        pixels = [value * scale for value in rendered]
        assert pixel_box_to_pdf(pixels, page, scale) == pytest.approx(list(expected))
        assert page.rotation == rotation


def test_cropped_pixmap_origin_is_included():
    with pymupdf.open() as doc:
        page = doc.new_page(width=200, height=300)
        result = pixel_box_to_pdf([0, 0, 40, 20], page, 2, origin=(100, 120))
        assert result == pytest.approx([50, 60, 70, 70])


def test_cropbox_coordinates_are_relative_to_visible_page():
    with pymupdf.open() as doc:
        page = doc.new_page(width=200, height=300)
        page.set_cropbox(pymupdf.Rect(20, 30, 180, 260))
        assert pixel_box_to_pdf([0, 0, 20, 20], page, 2) == pytest.approx([0, 0, 10, 10])


def test_boxes_are_clipped_to_page():
    with pymupdf.open() as doc:
        page = doc.new_page(width=200, height=300)
        assert pixel_box_to_pdf([-10, -20, 450, 650], page, 2) == [0, 0, 200, 300]


@pytest.mark.parametrize("box", [[1, 2, 3], [float("nan"), 0, 4, 5], [0, 0, 0, 0]])
def test_invalid_boxes_are_rejected(box):
    with pymupdf.open() as doc, pytest.raises(ValueError):
        pixel_box_to_pdf(box, doc.new_page(), 2)


def test_compatibility_words_do_not_invent_token_boxes():
    result = OCRResult([OCRLine("Doanh thu 1.250.000", [1, 2, 90, 12], 0.9)])
    assert result.text == "Doanh thu 1.250.000"
    assert result.words == [[1, 2, 90, 12, "Doanh thu 1.250.000", 0, 0, 0]]


def test_vietocr_config_has_vietnamese_and_no_download():
    cfg = vietocr_inference_config(Path("local.pth"))
    assert set("ếạợỸ0123456789().,-") <= set(cfg["vocab"])
    assert cfg["cnn"]["pretrained"] is False
    assert cfg["weights"] == "local.pth"
    assert cfg["device"] == "cpu"
    assert cfg["seq_modeling"] == "seq2seq"


def test_missing_models_fail_before_optional_imports(tmp_path):
    backend = VietOCRBackend(weights_path=tmp_path / "missing.pth")
    with pytest.raises(OCREngineUnavailable, match="VIETOCR_WEIGHTS"):
        backend._load_predictor()
    with pytest.raises(OCREngineUnavailable, match="OCR_DETECTOR_PATH"):
        backend._load_detector()


def test_empty_crop_list_does_not_initialize_models():
    assert VietOCRBackend().recognize_images([]) == []


def test_batch_recognition_preserves_numbers_order_and_missing_confidence():
    class Predictor:
        def predict_batch(self, images, return_prob):
            assert return_prob is True
            return images, [float("nan") if value == "?" else 0.95 for value in images]

    backend = VietOCRBackend(batch_size=2)
    backend._predictor = Predictor()
    assert backend.recognize_images(["(1.250)", "0", "?"]) == [
        ("(1.250)", 0.95),
        ("0", 0.95),
        ("?", None),
    ]


def test_batch_output_length_mismatch_fails_loudly():
    class Predictor:
        def predict_batch(self, images, return_prob):
            return ["only one"], [0.9]

    backend = VietOCRBackend()
    backend._predictor = Predictor()
    with pytest.raises(RuntimeError, match="không khớp"):
        backend.recognize_images(["one", "two"])


def test_invalid_settings():
    with pytest.raises(ValueError):
        VietOCRBackend(min_confidence=2)
    with pytest.raises(ValueError):
        VietOCRBackend(batch_size=0)


def test_extract_rejects_oversized_page_before_loading_optional_dependencies():
    with pymupdf.open() as doc:
        page = doc.new_page(width=10000, height=10000)
        with pytest.raises(RuntimeError, match="quá lớn"):
            VietOCRBackend().extract(page)


def test_quad_coordinates():
    with pymupdf.open() as doc:
        page = doc.new_page(width=100, height=100)
        box = np.array([[10, 10], [40, 12], [38, 30], [8, 28]])
        assert pixel_box_to_pdf(box, page, 2) == [4, 5, 20, 15]


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_render_colab_bytes_preserves_upright_orientation_and_roundtrips_bbox(rotation):
    from financial_rag.ingestion import DocumentLoader

    with pymupdf.open() as doc:
        # For 90/270, raw stored page is landscape 842x595 so upright display is portrait 595x842.
        raw_w, raw_h = (842.0, 595.0) if rotation in {90, 270} else (595.0, 842.0)
        page = doc.new_page(width=raw_w, height=raw_h)
        page.set_rotation(rotation)

        img_bytes, meta = DocumentLoader._render_colab_bytes(page, dpi=200)
        assert isinstance(meta, PageRenderMeta)
        assert meta.rotation == rotation
        assert page.rotation == rotation
        assert meta.scale == pytest.approx(200.0 / 72.0)
        assert meta.orientation == "portrait"
        assert meta.height_px > meta.width_px

        decoded_pix = pymupdf.Pixmap(img_bytes)
        assert (decoded_pix.width, decoded_pix.height) == meta.rendered_size

        # Round-trip a cell box on the upright rendered image -> unrotated PDF -> back to pixels.
        upright_px_box = [120.0, 340.0, 980.0, 410.0]
        pdf_box = pixel_box_to_pdf(
            upright_px_box,
            page,
            meta.scale,
            meta.origin,
            rotation=meta.rotation,
            rendered_size=meta.rendered_size,
        )
        roundtrip_px = pdf_box_to_pixel(
            pdf_box,
            page,
            meta.scale,
            meta.origin,
            rotation=meta.rotation,
            rendered_size=meta.rendered_size,
        )
        assert roundtrip_px == pytest.approx(upright_px_box, abs=1e-3)

        # Verify that drawing pdf_box on the PDF page highlights the exact upright region!
        page.draw_rect(pymupdf.Rect(pdf_box), color=(1, 0, 0), fill=(1, 0, 0))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(meta.scale, meta.scale), alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        red_ys, red_xs = np.where((arr[:, :, 0] > 200) & (arr[:, :, 1] < 50))
        assert red_xs.min() == pytest.approx(upright_px_box[0], abs=2.0)
        assert red_ys.min() == pytest.approx(upright_px_box[1], abs=2.0)
        assert red_xs.max() == pytest.approx(upright_px_box[2], abs=2.0)
        assert red_ys.max() == pytest.approx(upright_px_box[3], abs=2.0)


def test_render_colab_bytes_downscales_oversized_pages_within_max_side():
    from financial_rag.ingestion import DocumentLoader

    with pymupdf.open() as doc:
        # Standard A4 stays at exact 200 DPI.
        a4 = doc.new_page(width=595.44, height=842.04)
        _, a4_meta = DocumentLoader._render_colab_bytes(a4, dpi=200, max_side=2400)
        assert a4_meta.scale == pytest.approx(200.0 / 72.0)
        assert max(a4_meta.rendered_size) <= 2400

        # Oversized HOT-like page (1872 x 2792 pt) must be capped to <= 2400 px longest side.
        oversized = doc.new_page(width=1872.0, height=2792.0)
        _, hot_meta = DocumentLoader._render_colab_bytes(oversized, dpi=200, max_side=2400)
        assert hot_meta.scale < (200.0 / 72.0)
        assert max(hot_meta.rendered_size) <= 2400
        assert hot_meta.orientation == "portrait"

        px_box = [200.0, 400.0, 1400.0, 1800.0]
        pdf_box = pixel_box_to_pdf(
            px_box,
            oversized,
            hot_meta.scale,
            hot_meta.origin,
            rotation=hot_meta.rotation,
            rendered_size=hot_meta.rendered_size,
        )
        assert pdf_box_to_pixel(
            pdf_box,
            oversized,
            hot_meta.scale,
            hot_meta.origin,
            rotation=hot_meta.rotation,
            rendered_size=hot_meta.rendered_size,
        ) == pytest.approx(px_box, abs=1e-3)
        assert compute_adaptive_render_scale(595.0, 842.0, dpi=200, max_side=2400) == pytest.approx(
            200.0 / 72.0
        )


def test_rotated_270_statement_extraction_keeps_unrotated_chunk_bboxes():
    from financial_rag.financial_tables import extract_statement
    from financial_rag.ingestion import DocumentLoader
    from financial_rag.models import Document, PageContent

    with pymupdf.open() as doc:
        page = doc.new_page(width=842.0, height=595.0)
        page.set_rotation(270)
        _, meta = DocumentLoader._render_colab_bytes(page, dpi=200)

        def to_px(vx0, vy0, vx1, vy1):
            return [vx0 * meta.scale, vy0 * meta.scale, vx1 * meta.scale, vy1 * meta.scale]

        payload = {
            "lines": [
                {"text": "BÁO CÁO TÌNH HÌNH TÀI CHÍNH RIÊNG", "bbox": to_px(80, 40, 500, 60)},
                {"text": "Đơn vị tính: VND", "bbox": to_px(420, 75, 550, 90)},
                {"text": "TÀI SẢN", "bbox": to_px(40, 110, 140, 126)},
                {"text": "Mã số", "bbox": to_px(255, 110, 290, 126)},
                {"text": "30/06/2026", "bbox": to_px(370, 110, 445, 126)},
                {"text": "01/01/2026", "bbox": to_px(475, 110, 550, 126)},
                {"text": "TÀI SẢN NGẮN HẠN", "bbox": to_px(40, 160, 210, 176)},
                {"text": "100", "bbox": to_px(262, 160, 284, 176)},
                {"text": "150.000.000", "bbox": to_px(375, 160, 445, 176)},
                {"text": "120.000.000", "bbox": to_px(480, 160, 550, 176)},
            ],
            "tables": [to_px(35, 105, 560, 200)],
            "charts": [],
            "structured_tables": [],
            "warnings": [],
        }
        spans, tables, _, _, warnings = DocumentLoader._decode_colab_page_payload(
            page,
            payload,
            meta.scale,
            meta.origin,
            rotation=meta.rotation,
            rendered_size=meta.rendered_size,
        )
        assert not warnings
        assert len(tables) == 1

        content = PageContent(
            page=1,
            text="\n".join(s.text for s in spans),
            words=[[*s.bbox, s.text, 0, idx, 0] for idx, s in enumerate(spans)],
            width=page.cropbox.width,
            height=page.cropbox.height,
            rotation=page.rotation,
            extraction_method="ocr",
            ocr_engine="colab_gpu",
            ocr_lines=spans,
        )
        doc_model = Document(id="vph-rot270", source="vph.pdf", pages=[content], scope="separate")
        rows, row_warnings = extract_statement(content, doc_model)
        assert not row_warnings
        assert len(rows) == 1
        assert rows[0].financial_rows[0]["metric_code"] == "100"
        assert rows[0].financial_rows[0]["value"] == 150_000_000
        # Chunk bbox must be in unrotated PDF space so projecting to pixels matches upright row y=160..176!
        px_highlight = pdf_box_to_pixel(
            rows[0].bbox,
            page,
            meta.scale,
            meta.origin,
            rotation=meta.rotation,
            rendered_size=meta.rendered_size,
        )
        assert px_highlight[1] == pytest.approx(157.0 * meta.scale, abs=4.0 * meta.scale)
        assert px_highlight[3] == pytest.approx(179.0 * meta.scale, abs=4.0 * meta.scale)
