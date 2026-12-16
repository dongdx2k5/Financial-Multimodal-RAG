from types import SimpleNamespace

import pymupdf
import pytest

from financial_rag.table_structure import (
    SLANetTableBackend,
    TableStructureError,
    _statement_region,
    assign_text_to_cells,
    cells_from_prediction,
)


def cell(box, row=0, col=0):
    return {
        "row": row,
        "col": col,
        "row_span": 1,
        "col_span": 1,
        "bbox": box,
        "text": "",
        "confidence": None,
    }


def test_cells_scale_origin_and_merged_span():
    cells = cells_from_prediction(
        [[0, 0, 80, 40], [80, 0, 120, 40]],
        [[0, 1, 0, 0], [0, 0, 1, 1]],
        scale=2,
        pixel_origin=(20, 40),
        region=[10, 20, 70, 40],
    )
    assert cells[0]["bbox"] == [10, 20, 50, 40]
    assert cells[0]["row_span"] == 2
    assert cells[1]["col"] == 1


@pytest.mark.parametrize(
    "logic",
    [
        [[0, 0, 0, 0], [0, 0, 0, 0]],
        [[-1, 0, 0, 0], [0, 0, 1, 1]],
        [[0, 0, 0, 100000], [0, 0, 1, 1]],
        [[0.5, 1, 0, 0], [0, 0, 1, 1]],
    ],
)
def test_rejects_invalid_logic(logic):
    with pytest.raises(TableStructureError):
        cells_from_prediction(
            [[0, 0, 20, 20], [20, 0, 40, 20]],
            logic,
            scale=1,
            pixel_origin=(0, 0),
            region=[0, 0, 40, 20],
        )


def test_ocr_keeps_raw_numbers_and_does_not_duplicate_across_cells():
    cells, warnings = assign_text_to_cells(
        [cell([0, 0, 100, 20]), cell([100, 0, 200, 20], col=1)],
        [
            SimpleNamespace(text="(1.250.000)", bbox=[10, 2, 90, 18], confidence=0.91),
            {"text": "5.000 6.000", "bbox": [90, 2, 160, 18], "confidence": 0.9},
        ],
    )
    assert cells[0]["text"] == "(1.250.000)"
    # The second region has >60% in cell 2 but its >20% overlap check below
    # uses a deliberately symmetric crossing region instead.
    assert cells[0]["confidence"] == 0.91
    symmetric, warnings = assign_text_to_cells(
        [cell([0, 0, 100, 20]), cell([100, 0, 200, 20], col=1)],
        [{"text": "5.000 6.000", "bbox": [50, 2, 150, 18]}],
    )
    assert all(not c["text"] for c in symmetric)
    assert warnings


def test_reject_ambiguous_despite_majority_overlap():
    cells, warnings = assign_text_to_cells(
        [cell([0, 0, 100, 20]), cell([100, 0, 200, 20], col=1)],
        [{"text": "1.000 2.000", "bbox": [70, 2, 170, 18]}],
    )
    assert all(not c["text"] for c in cells)
    assert any("giao nhiều ô" in warning for warning in warnings)


def test_no_region_does_not_load_optional_model():
    backend = SLANetTableBackend()
    doc = pymupdf.open()
    page = doc.new_page()
    backend._load_engine = lambda: pytest.fail("Must not load model without a table region")
    assert backend.extract_tables(page, []) == []
    doc.close()


def test_explicit_region_render_mapping_and_rotation_restore():
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.set_rotation(90)
    backend = SLANetTableBackend(dpi=144)
    backend._engine = lambda image: SimpleNamespace(
        cell_bboxes=[[[0, 0, image.shape[1], image.shape[0]]]],
        logic_points=[[[0, 0, 0, 0]]],
    )
    tables = backend.extract_tables(
        page, [[30, 40, 90, 50, "Doanh thu", 0, 0, 0]], regions=[[20, 30, 120, 60]]
    )
    assert page.rotation == 90
    assert tables[0]["cells"][0]["bbox"] == [20, 30, 120, 60]
    assert tables[0]["cells"][0]["text"] == "Doanh thu"
    assert tables[0]["region_source"] == "explicit"
    doc.close()


def test_rotation_restored_on_failure():
    doc = pymupdf.open()
    page = doc.new_page()
    page.set_rotation(270)
    backend = SLANetTableBackend()

    def fail():
        raise TableStructureError("missing weights")

    backend._load_engine = fail
    with pytest.raises(TableStructureError):
        backend.extract_tables(page, [], regions=[[10, 10, 100, 100]])
    assert page.rotation == 270
    doc.close()


def test_statement_heuristic_requires_title_and_repeated_numeric_columns():
    rows = [{"text": "BÁO CÁO TÌNH HÌNH TÀI CHÍNH", "bbox": [10, 10, 200, 30]}]
    for y in (120, 140, 160, 180):
        rows.extend(
            [
                {"text": "Tiền", "bbox": [30, y, 80, y + 10]},
                {"text": "1.250.000", "bbox": [300, y, 380, y + 10]},
                {"text": "1.000.000", "bbox": [450, y, 530, y + 10]},
            ]
        )
    region = _statement_region(rows, pymupdf.Rect(0, 0, 600, 800))
    assert region is not None
    assert region[1] > 30
    assert _statement_region(rows[1:], pymupdf.Rect(0, 0, 600, 800)) is None


def test_local_model_required_without_download(tmp_path):
    backend = SLANetTableBackend(model_path=tmp_path / "absent.onnx")
    # Missing optional package OR local weights both fail with a clear domain error.
    with pytest.raises(TableStructureError):
        backend._load_engine()


def test_ambiguous_merged_columns_cell_level_ocr_fallback():
    cells_spec = [cell([0, 0, 100, 20]), cell([100, 0, 200, 20], col=1)]
    assigned, warnings, amb_lines, amb_indices = assign_text_to_cells(
        cells_spec,
        [{"text": "1.000 2.000", "bbox": [70, 2, 170, 18]}],
        return_ambiguous=True,
    )
    assert all(not c["text"] for c in assigned)
    assert len(amb_lines) == 1 and amb_lines[0]["text"] == "1.000 2.000"
    assert amb_indices == [0, 1]
    assert any("giao nhiều ô" in w for w in warnings)

    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=200)
        page.insert_text((15, 35), "Tiền")
        page.insert_text((130, 35), "1.000")
        page.insert_text((230, 35), "2.000")

        dpi = 144
        scale = dpi / 72.0
        backend = SLANetTableBackend(dpi=dpi)
        # Table region [10, 20, 310, 50] -> pixel size 600 x 60
        backend._engine = lambda _image: SimpleNamespace(
            cell_bboxes=[
                [
                    [0, 0, int(100 * scale), int(30 * scale)],
                    [int(100 * scale), 0, int(200 * scale), int(30 * scale)],
                    [int(200 * scale), 0, int(300 * scale), int(30 * scale)],
                ]
            ],
            logic_points=[[[0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 2, 2]]],
        )
        ocr_lines = [
            {"text": "Tiền", "bbox": [12, 24, 60, 42], "confidence": 0.96},
            {"text": "1.000 2.000", "bbox": [140, 24, 280, 42], "confidence": 0.9},
        ]

        # Without cell_recognizer: both crossed numeric cells stay empty.
        without_rec = backend.extract_tables(page, ocr_lines, regions=[[10, 20, 310, 50]])
        assert [c["text"] for c in without_rec[0]["cells"]] == ["Tiền", "", ""]

        # With cell_recognizer: crops only the 2 empty ambiguous cells and fills them cleanly.
        captured_crops = []

        class FakeRecognizer:
            def recognize_images(self, crops):
                captured_crops.extend(crops)
                return [("1.000", 0.94), ("2.000", 0.91)]

        with_rec = backend.extract_tables(
            page,
            ocr_lines,
            regions=[[10, 20, 310, 50]],
            cell_recognizer=FakeRecognizer(),
        )
        assert len(captured_crops) == 2
        for crop in captured_crops:
            if hasattr(crop, "mode"):
                assert crop.mode == "RGB" and crop.width > 0 and crop.height > 0
            else:
                assert crop.ndim == 3 and crop.shape[2] == 3 and crop.shape[0] > 0 and crop.shape[1] > 0
        assert [(c["text"], c["confidence"]) for c in with_rec[0]["cells"]] == [
            ("Tiền", 0.96),
            ("1.000", 0.94),
            ("2.000", 0.91),
        ]
        assert any("2 ô trống giao nhiều cột bằng cell-level OCR" in w for w in with_rec[0]["warnings"])
