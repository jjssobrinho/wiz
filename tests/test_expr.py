import time

import numpy as np
import pytest

from wiz.expr import FUNCTIONS, Expr, ExprError

N = 6
H = {
    "offset": np.array([-250.0, 0.0, 100.0, 300.0, 1250.0, 2000.0]),
    "fldr": np.arange(1, N + 1, dtype=np.int32),
    "tracf": np.array([1, 2, 3, 4, 5, 6], dtype=np.int64),
    "wb_twt": np.linspace(600, 1100, N).astype(np.float32),
}


def ev(src, headers=H):
    return Expr(src).evaluate(headers, N)


# ----------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("src, expected", [
    ("offset + 1", H["offset"] + 1),
    ("offset - fldr", H["offset"] - H["fldr"]),
    ("offset * 2", H["offset"] * 2),
    ("offset / 4", H["offset"] / 4),
    ("offset ** 2", H["offset"] ** 2),
    ("offset % 7", H["offset"] % 7),
    ("-offset", -H["offset"]),
    ("+offset", H["offset"]),
    ("2 + 3 * 4 ** 2", np.full(N, 50.0)),
    ("(2 + 3) * 4", np.full(N, 20.0)),
    ("-2 ** 2", np.full(N, -4.0)),
    ("1e3 * 0.5", np.full(N, 500.0)),
    ("1000*sqrt((2*450)**2 + offset**2)/1500",
     1000 * np.sqrt(900.0 ** 2 + H["offset"] ** 2) / 1500),
    ("wb_twt + 400", H["wb_twt"].astype(np.float64) + 400),
])
def test_arithmetic(src, expected):
    out = ev(src)
    assert out.dtype == np.float64 and out.shape == (N,)
    np.testing.assert_allclose(out, expected)


@pytest.mark.parametrize("fn", ["sqrt", "abs", "exp", "log", "sin", "cos", "tan",
                                "floor", "ceil", "round"])
def test_unary_functions(fn):
    x = H["offset"] / 1000
    with np.errstate(all="ignore"):
        ref = getattr(np, fn)(x)
    np.testing.assert_allclose(ev(f"{fn}(offset / 1000)"), ref, equal_nan=True)


def test_multi_argument_functions():
    o, f = H["offset"], H["fldr"].astype(float)
    np.testing.assert_allclose(ev("arctan2(offset, fldr)"), np.arctan2(o, f))
    np.testing.assert_allclose(ev("minimum(offset, 500)"), np.minimum(o, 500))
    np.testing.assert_allclose(ev("maximum(offset, fldr*100)"), np.maximum(o, f * 100))
    np.testing.assert_allclose(ev("where(offset > 0, offset, -1)"), np.where(o > 0, o, -1))
    np.testing.assert_allclose(ev("round(offset / 3, 2)"), np.round(o / 3, 2))
    np.testing.assert_allclose(ev("round(offset * 3, -2)"), np.round(o * 3, -2))


def test_comparisons_are_numeric():
    o = H["offset"]
    for op, ref in [("<", o < 100), ("<=", o <= 100), (">", o > 100), (">=", o >= 100),
                    ("==", o == 100), ("!=", o != 100)]:
        np.testing.assert_array_equal(ev(f"offset {op} 100"), ref.astype(float))
    # comparison results add up (no boolean OR), and chains mean "and"
    np.testing.assert_array_equal(ev("(offset > 0) + (offset > 200)"),
                                  (o > 0).astype(float) + (o > 200))
    np.testing.assert_array_equal(ev("0 < offset <= 1250"), ((o > 0) & (o <= 1250)).astype(float))


def test_integer_attributes_promoted():
    np.testing.assert_allclose(ev("fldr ** -1"), 1.0 / H["fldr"])
    np.testing.assert_allclose(ev("tracf / 2"), H["tracf"] / 2)
    big = {"x": np.array([2**40] * N, dtype=np.int64)}
    np.testing.assert_allclose(Expr("x * x").evaluate(big, N), float(2**40) ** 2)


def test_constants_broadcast_and_result_is_fresh_array():
    np.testing.assert_array_equal(ev("5"), np.full(N, 5.0))
    out = ev("offset")
    out[:] = 0
    assert H["offset"][0] == -250.0


def test_division_by_zero_gives_zero_other_domain_errors_nan():
    np.testing.assert_array_equal(ev("1 / (offset * 0)"), np.zeros(N))
    np.testing.assert_array_equal(ev("offset % 0"), np.zeros(N))
    assert np.all(np.isnan(ev("log(-1) + 0 * offset")))
    out, n = Expr("100 / offset").evaluate_counted(H, N)
    assert n == 1 and out[1] == 0 and out[0] == pytest.approx(-0.4)   # offset[1] == 0


def test_huge_power_is_fast():
    t = time.monotonic()
    out = ev("9 ** 9 ** 9")
    assert time.monotonic() - t < 1.0
    assert np.all(np.isinf(out))


def test_names_in_order_of_first_use():
    e = Expr("where(offset > wb_twt, sqrt(offset), fldr + offset * wb_twt)")
    assert e.names == ("offset", "wb_twt", "fldr")
    assert Expr("3 * 4").names == ()
    assert Expr("round(x, 2)").names == ("x",)


def test_function_name_can_not_shadow_attribute_but_attributes_are_free():
    assert Expr("cdp + sx").names == ("cdp", "sx")


def test_missing_attribute_at_evaluation():
    with pytest.raises(ExprError, match="unknown attribute\\(s\\) gelev"):
        Expr("offset + gelev").evaluate(H, N)


def test_str_repr_eq():
    e = Expr(" offset+1")
    assert str(e) == " offset+1" and repr(e) == "Expr(' offset+1')"
    assert e == Expr(" offset+1") and len({e, Expr(" offset+1")}) == 1


def test_every_function_is_tested():
    assert set(FUNCTIONS) == {"sqrt", "abs", "exp", "log", "sin", "cos", "tan", "floor",
                              "ceil", "round", "arctan2", "minimum", "maximum", "where"}


# ----------------------------------------------------------------------------
# rejection
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("src, msg", [
    # code execution / sandbox escapes
    ("__import__('os')", "not allowed"),
    ("__import__('os').system('ls')", "only plain function calls"),
    ("().__class__.__bases__[0].__subclasses__()", "only plain function calls"),
    ("offset.__class__", "attribute access"),
    ("offset.real", "attribute access"),
    ("__builtins__", "name '__builtins__' is not allowed"),
    ("eval('1')", "unknown function 'eval'"),
    ("exec('import os')", "unknown function 'exec'"),
    ("open('/etc/passwd')", "unknown function 'open'"),
    ("globals()", "unknown function 'globals'"),
    ("getattr(offset, 'real')", "unknown function 'getattr'"),
    ("sqrt.__call__(1)", "only plain function calls"),
    ("np.sqrt(offset)", "only plain function calls"),
    ("(lambda: 1)()", "only plain function calls"),
    ("lambda: 1", "lambda"),
    # unsupported syntax
    ("offset[0]", "indexing"),
    ("[x for x in offset]", "comprehensions"),
    ("(x for x in offset)", "comprehensions"),
    ("'abc'", "strings"),
    ("f'{offset}'", "strings"),
    ("b'x'", "strings"),
    ("sqrt(x=1)", "keyword arguments"),
    ("sqrt(*offset)", "'\\*' arguments"),
    ("(a := 1)", "assignment"),
    ("a if b else c", "where\\(cond, a, b\\)"),
    ("a and b", "'and'/'or'"),
    ("not a", "'not'"),
    ("~a", "'~'"),
    ("a // 2", "FloorDiv"),
    ("a << 2", "LShift"),
    ("a & b", "BitAnd"),
    ("a in b", "comparison In"),
    ("a is b", "comparison Is"),
    ("[1, 2]", "lists"),
    ("(1, 2)", "tuples"),
    ("{1: 2}", "dicts"),
    ("True", "True not allowed"),
    ("None", "None not allowed"),
    ("1j", "1j not allowed"),
    ("...", "Ellipsis not allowed"),
    # wrong use of whitelisted functions
    ("sqrt", "'sqrt' is a function"),
    ("sqrt + 1", "'sqrt' is a function"),
    ("sqrt(1, 2)", "sqrt\\(\\) takes 1 argument, got 2"),
    ("where(a, b)", "where\\(\\) takes 3 arguments, got 2"),
    ("round(a, b)", "decimals must be an integer constant"),
    ("round(a, 1.5)", "decimals must be an integer constant"),
    # malformed
    ("_X + 1", "neither a vector"),
    ("", "empty"),
    ("   ", "empty"),
    ("offset +", "invalid syntax"),
    ("import os", "invalid syntax"),
    ("x = 1", "invalid syntax"),
    ("1; 2", "invalid syntax"),
])
def test_rejected(src, msg):
    with pytest.raises(ExprError, match=msg):
        Expr(src)


def test_rejects_non_string():
    with pytest.raises(ExprError, match="must be a string"):
        Expr(42)


def test_deep_nesting_rejected_cleanly():
    with pytest.raises(ExprError):
        Expr("(" * 5000 + "1" + ")" * 5000)
    with pytest.raises(ExprError, match="nested deeper"):
        Expr("-" * 150 + "1")
    with pytest.raises(ExprError, match="longer than"):
        Expr("1+" * 6000 + "1")


@pytest.mark.parametrize("src, offset", [
    ("offset + open(1)", 9),
    ("  offset.real", 2),
    ("1 + (2 * 'x')", 9),
    ("a b", 2),
    ("sqrt(1, 2)", 0),
    ("offset +", 8),
    ("é + x.y", 4),
])
def test_error_offsets(src, offset):
    with pytest.raises(ExprError) as ei:
        Expr(src)
    assert ei.value.offset == offset


# ----------------------------------------------------------------------------
# vectors
# ----------------------------------------------------------------------------
NT = 5
V = {"TRACE": np.arange(N * NT, dtype=np.float32).reshape(N, NT) - 7,
     "MODEL": np.full((N, NT), 2.0, np.float32)}


def test_vector_and_attribute_names():
    e = Expr("(TRACE - MODEL) * scale + PICK_2 / offset")
    assert e.vectors == ("TRACE", "MODEL", "PICK_2")
    assert e.attributes == ("scale", "offset")
    assert e.names == ("TRACE", "MODEL", "scale", "PICK_2", "offset")
    assert e.divides and not Expr("TRACE * 2").divides and Expr("TRACE % 3").divides
    assert Expr("wiz_id + sX").attributes == ("wiz_id", "sX")


def test_vectors_broadcast_with_attributes():
    out = Expr("TRACE * fldr + MODEL").evaluate(H, N, vectors=V)
    assert out.shape == (N, NT) and out.dtype == np.float64
    np.testing.assert_allclose(out, V["TRACE"] * H["fldr"][:, None] + 2.0)
    # attribute-only expressions stay one value per trace, unless nt is asked for
    assert Expr("fldr * 2").evaluate(H, N).shape == (N,)
    full = Expr("fldr * 2").evaluate(H, N, nt=NT)
    assert full.shape == (N, NT) and np.all(full[:, 3] == H["fldr"] * 2)
    assert Expr("0").evaluate({}, N, nt=NT).shape == (N, NT)


def test_zero_denominators_counted_per_sample():
    m = V["MODEL"].copy()
    m[0, :3] = 0
    out, n = Expr("TRACE / MODEL").evaluate_counted(H, N, vectors={**V, "MODEL": m})
    assert n == 3 and np.all(out[0, :3] == 0)
    np.testing.assert_allclose(out[1:], V["TRACE"][1:] / 2)
    # a zero attribute denominator affects every sample of that trace
    out, n = Expr("TRACE / offset").evaluate_counted(H, N, vectors=V)
    assert n == NT and np.all(out[1] == 0)                      # offset[1] == 0
    # two zero divisions on the same samples count each sample once
    _, n = Expr("TRACE / offset + MODEL / offset").evaluate_counted(H, N, vectors=V)
    assert n == NT
    _, n = Expr("TRACE / 0").evaluate_counted(H, N, vectors=V)
    assert n == N * NT
    _, n = Expr("TRACE / 2").evaluate_counted(H, N, vectors=V)
    assert n == 0


def test_where_guard_does_not_count():
    out, n = Expr("where(offset == 0, 0, 1000 / offset)").evaluate_counted(H, N)
    assert n == 0 and out[1] == 0
    out, n = Expr("where(offset == 0, 1 / offset, 1)").evaluate_counted(H, N)
    assert n == 1                                               # the chosen branch divides


def test_unknown_vector_at_evaluation():
    with pytest.raises(ExprError, match="unknown vector\\(s\\) NOPE"):
        Expr("TRACE + NOPE").evaluate(H, N, vectors=V)
