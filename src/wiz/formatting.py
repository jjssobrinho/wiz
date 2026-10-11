"""Compact, faithful number formatting for listings and reports."""
from __future__ import annotations

import numpy as np

# column widths that fit any value of a type (longer values still print, unaligned)
TYPE_WIDTH = {"i32": 11, "i64": 11, "f32": 12, "f64": 14}


def format_number(v) -> str:
    """Shortest text that round-trips at the value's own precision.

    Integers print as integers; floats drop trailing zeros ('600', '617.75'),
    float32 values print as float32 ('0.1', not '0.10000000149'), and very
    large or small magnitudes use exponent notation.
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
    if 1e-4 <= abs(v) < 1e15:
        return np.format_float_positional(v, trim="-")
    return np.format_float_scientific(v, trim="-")
