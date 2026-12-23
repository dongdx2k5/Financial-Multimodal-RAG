"""Shared Vietnamese/English text folding and localized numeric parsing utilities."""

from __future__ import annotations

import math
import re
import unicodedata
from decimal import Decimal, InvalidOperation

_DOT_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+$")
_COMMA_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_UNSIGNED_NUM_RE = re.compile(r"^\d+(?:[.,]\d+)*$")


def fold(text: str) -> str:
    """Lowercase Vietnamese/Latin text, map đ -> d, and strip combining diacritics."""
    norm = unicodedata.normalize("NFD", (text or "").lower().replace("đ", "d"))
    return "".join(c for c in norm if unicodedata.category(c) != "Mn")


def parse_localized_decimal(raw: str) -> Decimal:
    """Parse Vietnamese ('36.259.250.864', '36,26', '(17.420.213.524)') and English ('1,234,567', '1,234.56') numbers into exact Decimal."""
    if not isinstance(raw, str):
        raw = str(raw)
    text = raw.strip().replace(" ", "").replace("\u00a0", "")
    if not text:
        raise ValueError("Empty numeric string.")

    negative = False
    if text.startswith("(") and text.endswith(")"):
        inner = text[1:-1]
        if not inner or inner[0] in "+-":
            raise ValueError(f"Invalid parenthesized number: {raw!r}")
        negative = True
    else:
        if "(" in text or ")" in text:
            raise ValueError(f"Unbalanced parentheses in number: {raw!r}")
        if text[0] in "+-":
            if text[0] == "-":
                negative = True
            inner = text[1:]
        else:
            inner = text

    if not inner or not _UNSIGNED_NUM_RE.fullmatch(inner):
        raise ValueError(f"Invalid numeric format: {raw!r}")

    has_dot = "." in inner
    has_comma = "," in inner

    if has_dot and has_comma:
        if inner.rfind(",") > inner.rfind("."):
            # Vietnamese mixed format: 1.234.567,89
            if inner.count(",") != 1:
                raise ValueError(f"Ambiguous comma separators: {raw!r}")
            int_part, frac_part = inner.split(",", 1)
            if "." in frac_part or not _DOT_THOUSANDS_RE.fullmatch(int_part):
                raise ValueError(f"Malformed Vietnamese thousands grouping: {raw!r}")
            normalized = f"{int_part.replace('.', '')}.{frac_part}"
        else:
            # English mixed format: 1,234,567.89
            if inner.count(".") != 1:
                raise ValueError(f"Ambiguous dot separators: {raw!r}")
            int_part, frac_part = inner.split(".", 1)
            if "," in frac_part or not _COMMA_THOUSANDS_RE.fullmatch(int_part):
                raise ValueError(f"Malformed English thousands grouping: {raw!r}")
            normalized = f"{int_part.replace(',', '')}.{frac_part}"
    elif has_dot:
        if inner.count(".") > 1:
            if not _DOT_THOUSANDS_RE.fullmatch(inner):
                raise ValueError(f"Malformed dot thousands grouping: {raw!r}")
            normalized = inner.replace(".", "")
        else:
            head, tail = inner.split(".", 1)
            if len(tail) == 3 and 1 <= len(head) <= 3 and not head.startswith("0"):
                normalized = head + tail
            else:
                normalized = inner
    elif has_comma:
        if inner.count(",") > 1:
            if not _COMMA_THOUSANDS_RE.fullmatch(inner):
                raise ValueError(f"Malformed comma thousands grouping: {raw!r}")
            normalized = inner.replace(",", "")
        else:
            head, tail = inner.split(",", 1)
            if len(tail) == 3 and 1 <= len(head) <= 3 and not head.startswith("0"):
                normalized = head + tail
            else:
                normalized = f"{head}.{tail}"
    else:
        normalized = inner

    try:
        dec = Decimal(normalized)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid Decimal value: {raw!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite numeric value: {raw!r}")
    if dec == 0:
        return Decimal(0)
    return -dec if negative else dec


def parse_localized_number(raw: str) -> float:
    """Parse Vietnamese ('1.234.567', '1.234,56', '45,2') and English ('1,234,567', '1,234.56', '1,250') numbers."""
    dec = parse_localized_decimal(raw)
    value = float(dec)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value: {raw!r}")
    return 0.0 if value == 0.0 else value
