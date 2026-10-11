import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import wiz
from wiz.su import SU_FIELDS, header_dtype, trace_dtype, open_su


# ----------------------------------------------------------------------------
# synthetic SU data
# ----------------------------------------------------------------------------
def make_su(path: Path, ntr=500, ns=251, dt_us=4000, endian="<", seed=0, delrt=0):
    rng = np.random.default_rng(seed)
    tr = np.zeros(ntr, dtype=trace_dtype(ns, endian))
    h = tr["hdr"]
    h["tracl"] = np.arange(1, ntr + 1)
    h["tracr"] = np.arange(1, ntr + 1)
    h["fldr"] = np.repeat(np.arange(1, ntr // 50 + 1), 50)[:ntr]
    h["tracf"] = np.tile(np.arange(1, 51), ntr // 50 + 1)[:ntr]
    h["trid"] = 1
    h["scalco"] = -100
    h["scalel"] = -10
    h["sx"] = h["fldr"] * 2500 + 123          # 25.00 m spacing, centimetres
    h["gx"] = h["sx"] + h["tracf"] * 1250
    h["offset"] = (h["gx"] - h["sx"]) // 100
    h["selev"] = -75                          # -7.5 m
    h["swdep"] = rng.integers(10000, 30000, ntr)
    h["delrt"] = delrt
    h["muts"] = rng.integers(0, 500, ntr)
    h["gain"] = 3
    h["d1"] = rng.standard_normal(ntr).astype("f4")
    h["unass3"] = 7
    h["ns"] = ns
    h["dt"] = dt_us
    tr["data"] = rng.standard_normal((ntr, ns)).astype("f4")
    tr.tofile(path)
    return tr


@pytest.fixture
def su_file(tmp_path):
    p = tmp_path / "shots.su"
    make_su(p)
    return p


# ----------------------------------------------------------------------------
# format basics
# ----------------------------------------------------------------------------
def test_su_header_is_240_bytes():
    assert header_dtype().itemsize == 240
    assert len({n for n, _ in SU_FIELDS}) == len(SU_FIELDS)
    # spot-check SEG-Y byte positions (0-based)
    d = header_dtype()
    assert d.fields["delrt"][1] == 108
    assert d.fields["ns"][1] == 114
    assert d.fields["dt"][1] == 116
    assert d.fields["d1"][1] == 180


@pytest.mark.parametrize("endian", ["<", ">"])
def test_roundtrip_byte_identical(tmp_path, endian):
    src = tmp_path / "in.su"
    make_su(src, endian=endian)
    wiz.su2wiz(src, tmp_path / "d.wiz")
    out = tmp_path / "out.su"
    wiz.wiz2su(tmp_path / "d.wiz", out, endian=endian)
    assert src.read_bytes() == out.read_bytes()


def test_endian_conversion_preserves_values(tmp_path):
    src = tmp_path / "big.su"
    make_su(src, endian=">")
    wiz.su2wiz(src, tmp_path / "d.wiz")
    wiz.wiz2su(tmp_path / "d.wiz", tmp_path / "little.su", endian="<")
    a, _, _ = open_su(src)
    b, e, _ = open_su(tmp_path / "little.su")
    assert e == "<"
    for n, _ in SU_FIELDS:
        assert np.array_equal(a["hdr"][n], b["hdr"][n]), n
    assert np.array_equal(a["data"], b["data"])


def test_units_and_scalars(su_file, tmp_path):
    raw, _, _ = open_su(su_file)
    ds = wiz.su2wiz(su_file, tmp_path / "d.wiz")
    assert ds.dt == 4.0 and ds.nt == 251 and ds.ntr == 500 and ds.t0 == 0.0
    assert np.allclose(ds.header("sx"), raw["hdr"]["sx"] / 100.0)
    assert np.allclose(ds.header("selev"), -7.5)
    assert ds.attributes()["muts"] == {"type": "f32", "units": "ms"}
    assert ds.attributes()["sx"]["type"] == "f64"
    assert np.array_equal(ds.traces, raw["data"])


def test_all_zero_fields_dropped_but_core_kept(su_file, tmp_path):
    ds = wiz.su2wiz(su_file, tmp_path / "d.wiz")
    attrs = ds.attributes()
    assert "cdp" in attrs            # core, though all zero
    assert "gain" in attrs and "unass3" in attrs   # non-zero, kept
    assert "lcf" not in attrs        # all zero, dropped
    assert "ns" not in attrs and "dt" not in attrs  # live in meta
    full = wiz.su2wiz(su_file, tmp_path / "f.wiz", keep_all=True)
    assert "lcf" in full.attributes()


def test_varying_delrt_gives_t0_none(tmp_path):
    p = tmp_path / "v.su"
    tr = make_su(p)
    tr["hdr"]["delrt"][::2] = 100
    tr.tofile(p)
    ds = wiz.su2wiz(p, tmp_path / "d.wiz")
    assert ds.t0 is None


def test_nonuniform_dt_rejected(tmp_path):
    p = tmp_path / "bad.su"
    tr = make_su(p)
    tr["hdr"]["dt"][10] = 2000
    tr.tofile(p)
    with pytest.raises(wiz.WizError, match="dt varies"):
        wiz.su2wiz(p, tmp_path / "d.wiz")
    assert not (tmp_path / "d.wiz").exists()


# ----------------------------------------------------------------------------
# attributes
# ----------------------------------------------------------------------------
def test_add_and_delete_attribute(su_file, tmp_path):
    wiz.su2wiz(su_file, tmp_path / "d.wiz")
    ds = wiz.open(tmp_path / "d.wiz", "r+")
    off = ds.header("offset")
    wb = (2 * 1500.0 / 1500.0 + 0.0 * off).astype("f4") * 1000  # dummy ms values
    ds.add_attribute("wb_twt", wb, type="f32", units="ms", created_by="test")

    ds2 = wiz.open(tmp_path / "d.wiz")
    assert ds2.attributes()["wb_twt"] == {"type": "f32", "units": "ms", "created_by": "test"}
    assert np.array_equal(ds2.header("wb_twt"), wb)

    with pytest.raises(wiz.WizError, match="already exists"):
        ds.add_attribute("wb_twt", wb)
    ds.add_attribute("wb_twt", wb * 2, type="f64", overwrite=True)
    assert wiz.open(tmp_path / "d.wiz").attributes()["wb_twt"]["type"] == "f64"
    assert not (tmp_path / "d.wiz/headers/wb_twt.f32").exists()

    ds.delete_attribute("wb_twt")
    assert not wiz.open(tmp_path / "d.wiz").has("wb_twt")
    assert not (tmp_path / "d.wiz/headers/wb_twt.f64").exists()


def test_custom_attribute_does_not_break_su_roundtrip(su_file, tmp_path):
    wiz.su2wiz(su_file, tmp_path / "d.wiz")
    ds = wiz.open(tmp_path / "d.wiz", "r+")
    ds.add_attribute("mult_twt", np.zeros(ds.ntr), type="f32", units="ms")
    with pytest.warns(UserWarning, match="mult_twt"):
        wiz.wiz2su(tmp_path / "d.wiz", tmp_path / "out.su")
    assert su_file.read_bytes() == (tmp_path / "out.su").read_bytes()


def test_wiz_id_hidden_and_protected(su_file, tmp_path):
    ds = wiz.su2wiz(su_file, tmp_path / "d.wiz")
    assert "wiz_id" not in ds.attributes()
    assert np.array_equal(ds.header("wiz_id"), np.arange(ds.ntr))
    ds = wiz.open(tmp_path / "d.wiz", "r+")
    with pytest.raises(wiz.WizError):
        ds.delete_attribute("wiz_id")
    with pytest.raises(wiz.WizError):
        ds.add_attribute("wiz_id", np.zeros(ds.ntr), overwrite=True)


def test_read_only_mode_enforced(su_file, tmp_path):
    ds = wiz.su2wiz(su_file, tmp_path / "d.wiz")
    with pytest.raises(wiz.WizError, match="read-only"):
        ds.add_attribute("x", np.zeros(ds.ntr))


def test_integer_overflow_refused(su_file, tmp_path):
    wiz.su2wiz(su_file, tmp_path / "d.wiz")
    ds = wiz.open(tmp_path / "d.wiz", "r+")
    with pytest.raises(wiz.WizError, match="out of range"):
        ds.add_attribute("big", np.full(ds.ntr, 2**40), type="i32")
    with pytest.raises(wiz.WizError, match="non-integer"):
        ds.add_attribute("frac", np.full(ds.ntr, 1.5), type="i32")


def test_fractional_coordinates_warn_on_export(su_file, tmp_path):
    wiz.su2wiz(su_file, tmp_path / "d.wiz")
    ds = wiz.open(tmp_path / "d.wiz", "r+")
    ds.add_attribute("scalco", np.full(ds.ntr, 1), type="i32", overwrite=True)
    with pytest.warns(UserWarning, match="rounded"):
        wiz.wiz2su(tmp_path / "d.wiz", tmp_path / "out.su")


# ----------------------------------------------------------------------------
# sorted_by, writer, atomicity
# ----------------------------------------------------------------------------
def test_sorted_by_persists_and_validates(su_file, tmp_path):
    wiz.su2wiz(su_file, tmp_path / "d.wiz")
    ds = wiz.open(tmp_path / "d.wiz", "r+")
    assert ds.sorted_by is None
    ds.sorted_by = ["fldr", "-offset"]
    assert wiz.open(tmp_path / "d.wiz").sorted_by == ["fldr", "-offset"]
    with pytest.raises(wiz.WizError, match="unknown attribute"):
        ds.sorted_by = ["nope"]
    ds.delete_attribute("offset")             # deleting a sort key clears sorted_by
    assert wiz.open(tmp_path / "d.wiz").sorted_by is None


def test_read_subset_by_index(su_file, tmp_path):
    ds = wiz.su2wiz(su_file, tmp_path / "d.wiz")
    order = np.lexsort((ds.header("offset"), -ds.header("fldr")))
    vecs, hdr = ds.read(order[:10], names=["fldr", "offset"])
    assert vecs["TRACE"].shape == (10, ds.nt)
    assert np.all(hdr["fldr"] == ds.header("fldr").max())


def test_failed_write_leaves_nothing(tmp_path):
    with pytest.raises(RuntimeError):
        with wiz.DatasetWriter(tmp_path / "x.wiz", nt=10, dt=2.0) as w:
            w.append(np.zeros((3, 10)), {"a": np.arange(3)})
            raise RuntimeError("boom")
    assert list(tmp_path.iterdir()) == []


def test_overwrite_replaces_atomically(tmp_path):
    for k in (1, 2):
        with wiz.DatasetWriter(tmp_path / "x.wiz", nt=4, dt=1.0, overwrite=True) as w:
            w.append(np.full((k, 4), k), {"a": np.arange(k)})
    ds = wiz.open(tmp_path / "x.wiz")
    assert ds.ntr == 2 and np.all(ds.traces == 2)
    assert [p.name for p in tmp_path.iterdir()] == ["x.wiz"]


def test_writer_schema_must_stay_fixed(tmp_path):
    w = wiz.DatasetWriter(tmp_path / "x.wiz", nt=4, dt=1.0)
    w.append(np.zeros((2, 4)), {"a": [1, 2]})
    with pytest.raises(wiz.WizError, match="header keys changed"):
        w.append(np.zeros((2, 4)), {"b": [1, 2]})
    w.abort()


def test_empty_dataset(tmp_path):
    with wiz.DatasetWriter(tmp_path / "e.wiz", nt=4, dt=1.0) as w:
        w.define("sx", "f64")
    ds = wiz.open(tmp_path / "e.wiz")
    assert ds.ntr == 0 and ds.traces.shape == (0, 4) and ds.header("sx").size == 0


def test_cli(su_file, tmp_path, capsys):
    from wiz.cli import main
    assert main(["su2wiz", str(su_file), str(tmp_path / "d.wiz")]) == 0
    assert main(["info", str(tmp_path / "d.wiz")]) == 0
    out = capsys.readouterr().out
    assert "dt 4 ms" in out and "sx" in out and "wiz_id" not in out
    assert main(["wiz2su", str(tmp_path / "d.wiz"), str(tmp_path / "o.su")]) == 0
    assert main(["wiz2su", str(tmp_path / "d.wiz"), str(tmp_path / "o.su")]) == 1


# ----------------------------------------------------------------------------
# real data: WIZ_TEST_SU=/path/to/marmousi_shots.su pytest
# ----------------------------------------------------------------------------
@pytest.mark.skipif(not os.environ.get("WIZ_TEST_SU"), reason="set WIZ_TEST_SU to a real SU file")
def test_real_file_roundtrip(tmp_path):
    src = Path(os.environ["WIZ_TEST_SU"])
    _, endian, _ = open_su(src)
    wiz.su2wiz(src, tmp_path / "real.wiz")
    wiz.wiz2su(tmp_path / "real.wiz", tmp_path / "real.su", endian=endian)
    assert src.read_bytes() == (tmp_path / "real.su").read_bytes()


def test_package_version_is_consistent():
    """pyproject.toml, wiz.__version__ and CHANGELOG.md agree; the format is separate."""
    import re
    root = Path(__file__).resolve().parent.parent
    pyproject = re.search(r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(), re.M)[1]
    assert wiz.__version__ == pyproject
    assert f"\n## {pyproject}\n" in (root / "docs" / "CHANGELOG.md").read_text()
    assert wiz.WIZ_VERSION == "0.2"          # format version: changes only with the layout
