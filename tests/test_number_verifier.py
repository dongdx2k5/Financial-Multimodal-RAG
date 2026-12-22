"""Unit tests for the upgraded Number Verifier / Grounding Check in colab_client.py."""

from __future__ import annotations

import logging
from decimal import Decimal

import pytest

from financial_rag.colab_client import extract_financial_numbers, validate_output
from financial_rag.models import Evidence
from financial_rag.text_utils import parse_localized_decimal


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("36.259.250.864", Decimal(36259250864)),
        ("36,259,250,864", Decimal(36259250864)),
        ("36,26", Decimal("36.26")),
        ("36.26", Decimal("36.26")),
        ("(17.420.213.524)", Decimal(-17420213524)),
        ("(17,420,213,524)", Decimal(-17420213524)),
        ("-17.420.213.524", Decimal(-17420213524)),
        ("1.234.567,89", Decimal("1234567.89")),
        ("1,234,567.89", Decimal("1234567.89")),
    ],
)
def test_numeric_normalization_decimal_vi_and_en(raw: str, expected: Decimal):
    assert parse_localized_decimal(raw) == expected


def test_dot_comma_format_equivalence_and_parentheses_negative():
    ev = [
        Evidence(
            chunk_id="c-bctc",
            source="bctc.pdf",
            page=8,
            text=(
                "Đầu tư tài chính dài hạn | 36.259.250.864\n"
                "Lưu chuyển tiền thuần từ HĐĐT | (17.420.213.524)"
            ),
            score=0.95,
        )
    ]
    # Different thousand/decimal separators & minus vs parentheses are equivalent.
    assert (
        validate_output(
            "Đầu tư tài chính dài hạn là 36,259,250,864 VND và dòng tiền đầu tư âm -17.420.213.524 VND [1].",
            ev,
        )
        is None
    )
    assert (
        validate_output(
            "Lưu chuyển tiền thuần từ HĐĐT là (17.420.213.524) đồng [1].",
            ev,
        )
        is None
    )
    # Sign flip on negative parenthesized evidence must fail.
    err = validate_output("Lưu chuyển tiền thuần từ HĐĐT dương 17.420.213.524 đồng [1].", ev)
    assert err is not None and "17.420.213.524" in err


def test_ignores_non_financial_numbers_pages_codes_notes_dates_and_citations():
    ev = [
        Evidence(
            chunk_id="c-260",
            source="bctc.pdf",
            page=8,
            text="Đầu tư tài chính dài hạn: 36.259.250.864 VND",
            score=0.92,
        )
    ]
    answer = (
        "Theo Trang 8 (Thuyết minh 14 và Thuyết minh V.2), tại ngày 30/06/2026 so với 2025-12-31 "
        "(BCTC Quý 2/2026 theo Thông tư 200/2014/TT-BTC), nhóm mã 260, 200, 210 "
        "ghi nhận Đầu tư tài chính dài hạn (260): đạt 36,26 tỷ VND [1]."
    )
    extracted = extract_financial_numbers(answer)
    assert len(extracted) == 1
    assert extracted[0].value == Decimal("36.26")
    assert extracted[0].scale == Decimal(1_000_000_000)
    assert validate_output(answer, ev) is None

    # Guard: "Chi tiêu 999 tỷ" (spending, NOT "chỉ tiêu" metric code) must NOT be ignored!
    bad = validate_output("Chi tiêu 999 tỷ VND trong kỳ [1].", ev)
    assert bad is not None and "999" in bad


def test_unit_conversion_and_one_percent_rounding_tolerance():
    ev_vnd = [
        Evidence(
            chunk_id="c-unit",
            source="bctc.pdf",
            page=8,
            text="Đầu tư tài chính dài hạn: 36.259.250.864 VND",
            score=0.9,
        )
    ]
    # Exact rounded conversions within <= 1% tolerance:
    assert validate_output("Đầu tư tài chính dài hạn đạt 36,26 tỷ VND [1].", ev_vnd) is None
    assert validate_output("Đầu tư tài chính dài hạn đạt 36,3 tỷ đồng [1].", ev_vnd) is None
    assert validate_output("Đầu tư tài chính dài hạn đạt 36.259,25 triệu đồng [1].", ev_vnd) is None
    assert validate_output("Đầu tư tài chính dài hạn đạt 36.259.251 nghìn đồng [1].", ev_vnd) is None

    # Beyond 1% relative rounding tolerance (37.00 tỷ vs 36.259 tỷ -> ~2.04% error) must fail:
    err_tol = validate_output("Đầu tư tài chính dài hạn đạt 37,00 tỷ VND [1].", ev_vnd)
    assert err_tol is not None and "37,00 tỷ VND" in err_tol

    # Wrong unit scale (triệu VND instead of tỷ VND -> off by 1000x) must fail:
    err_scale = validate_output("Đầu tư tài chính dài hạn đạt 36,26 triệu VND [1].", ev_vnd)
    assert err_scale is not None and "36,26 triệu VND" in err_scale

    # Table chunk with header unit "Đơn vị tính: triệu đồng" converts to "tỷ đồng" cleanly:
    ev_million_header = [
        Evidence(
            chunk_id="c-mil",
            source="bctc.pdf",
            page=9,
            text="Đơn vị tính: triệu đồng\nĐầu tư tài chính dài hạn | 36.259",
            score=0.9,
        )
    ]
    assert validate_output("Đầu tư tài chính dài hạn đạt 36,26 tỷ đồng [1].", ev_million_header) is None


def test_derived_numbers_difference_growth_percent_and_ratio_between_two_periods():
    ev = [
        Evidence(
            chunk_id="c-cmp",
            source="bctc.pdf",
            page=8,
            text=(
                "Trang 8 | Đầu tư tài chính dài hạn (mã 260) | Thuyết minh 14 | "
                "30/06/2026: 36.259.250.864 VND | 31/12/2025: 18.839.037.340 VND"
            ),
            score=0.95,
        )
    ]
    # A = 36,259,250,864 ; B = 18,839,037,340
    # A - B = 17,420,213,524 (~17,42 tỷ VND)
    # (A - B) / |B| * 100% = +92.4687% (~92,47%)
    # A / B = 1.924687 (~1,92 lần)
    rich_answer = (
        "Tại ngày 30/06/2026, Đầu tư tài chính dài hạn (mã 260, Thuyết minh 14, Trang 8) "
        "đạt 36,26 tỷ VND, tăng thêm 17,42 tỷ VND (tức tăng 92,47%, gấp 1,92 lần) "
        "so với mức 18,84 tỷ VND tại ngày 31/12/2025 [1]."
    )
    assert validate_output(rich_answer, ev) is None

    # Exact integer difference in VND also accepted:
    assert (
        validate_output(
            "Chênh lệch giữa hai kỳ là 17.420.213.524 VND (giảm -48,04% nếu quy chiếu chiều ngược lại) [1].",
            ev,
        )
        is None
    )

    # Fabricated difference or growth (> 1% away from any derived pair) is rejected:
    bad_diff = validate_output(
        "Đầu tư tài chính dài hạn đạt 36,26 tỷ VND, tăng 22,50 tỷ VND so với đầu năm [1].",
        ev,
    )
    assert bad_diff is not None and "22,50 tỷ VND" in bad_diff

    bad_pct = validate_output(
        "Đầu tư tài chính dài hạn tăng trưởng 135,5% so với ngày 31/12/2025 [1].",
        ev,
    )
    assert bad_pct is not None and "135,5%" in bad_pct


def test_unverified_numbers_are_logged_clearly_for_debugging(caplog):
    ev = [
        Evidence(
            chunk_id="c-log",
            source="bctc.pdf",
            page=5,
            text="Doanh thu thuần Quý 2/2026: 50.000.000.000 VND",
            score=0.9,
        )
    ]
    with caplog.at_level(logging.WARNING, logger="financial_rag.colab_client"):
        err = validate_output(
            "Doanh thu thuần Quý 2/2026 đạt 50,00 tỷ VND nhưng lợi nhuận ròng đạt 12,34 tỷ VND [1].",
            ev,
        )
    assert err is not None
    assert "12,34 tỷ VND" in err
    assert any(
        "12,34 tỷ VND" in rec.getMessage() and "unverified numbers" in rec.getMessage()
        for rec in caplog.records
    )
