"""Compact, faithful number formatting for listings and reports."""
from __future__ import annotations

import numpy as np

# column widths that fit any value of a type (longer values still print, unaligned)
TYPE_WIDTH = {"i32": 11, "i64": 11, "f32": 12, "f64": 14}


def number_width(type_: str, digits: int | None = None) -> int:
    """Column width that fits any value of an attribute type.

    With digits, floats need at most sign, digits, point and a 3-digit
    exponent: '-1.2346e-100' is digits + 7 characters.
    """
    if digits is not None and type_ in ("f32", "f64"):
        return digits + 7
    return TYPE_WIDTH[type_]


def format_number(v, digits: int | None = None) -> str:
    """Compact text for a number.

    Integers print as integers. By default floats print the shortest text that
    round-trips at the value's own precision: trailing zeros dropped ('600',
    '617.75'), float32 values as float32 ('0.1', not '0.10000000149'), very
    large or small magnitudes in exponent notation. With digits, floats use the
    general format with that many significant digits ('0.0023439', '1.0673',
    '5.2346e+05' for digits=5).
    """
    if isinstance(v, (bool, np.bool_)):
        return str(int(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if not isinstance(v, np.floating):
        v = np.float64(v)
    if not np.isfinite(v):
        return "nan" if np.isnan(v) else ("inf" if v > 0 else "-inf")
    if v == 0:
        return "0"
    if digits is not None:
        return f"{float(v):.{digits}g}"
    if 1e-4 <= abs(v) < 1e15:
        return np.format_float_positional(v, trim="-")
    return np.format_float_scientific(v, trim="-")
