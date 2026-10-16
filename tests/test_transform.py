"""The transform trace behavior: sfradon forward (offsets -> q) and inverse.

The sfradon tests skip without Madagascar; the runtime checks (attachments, the
transform checks of the flow, fresh ids) use small test modules."""
import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.adapters import load_adapters
from wiz.cli import main
from wiz.job import load_job
from wiz.lsp import analysis
from wiz.modules.io import In, Out
from wiz.runtime import Flow, Gather, Module, get_module, load_modules

from test_io import Capture
from test_radon import DT, NT, NX, SFRADON, offsets, parts

needs_sfradon = pytest.mark.skipif(SFRADON is None, reason="Madagascar's sfradon not found")

FWD = "sfradon adj=y parab=y x0=3000 np=126 p0=-0.1 dp=0.004 inv=y spk=n"
INV = "sfradon adj=n parab=y x0=3000"


@pytest.fixture(autouse=True)
def adapters():
    load_modules()
    load_adapters()


def make_cmps(path, ncdp=2, line=True):
    """ncdp CMPs (cdp 1..) of a flat primary and a parabolic multiple; vector EXTRA
    = 2 x TRACE; attribute line (constant) and sx (varying) per gather."""
    xs = [offsets(25.0, seed) for seed in range(ncdp)]
    data = np.concatenate([sum(parts(x)) for x in xs]).astype(np.float32)
    n = ncdp * NX
    hdr = {"cdp": np.repeat(np.arange(1, ncdp + 1), NX).astype(np.int32),
           "offset": np.concatenate(xs).astype(np.float32),
           "sx": np.arange(n, dtype=np.float64) * 12.5,
           "wiz_id": np.arange(n, dtype=np.int64) * 3 + 500}
    if line:
        hdr["line"] = np.full(n, 7, np.int32)
    with wiz.DatasetWriter(path, nt=NT, dt=DT, t0=0.0, sorted_by=["cdp"]) as w:
        w.define("offset", "f32", units="m")
        w.append({"TRACE": data, "EXTRA": data * 2}, hdr)
    return wiz.open(path)


def job(tmp_path, body, name="t.job"):
    p = tmp_path / name
    p.write_text(body)
    return p


def run_job(path, log=None):
    flow = load_job(path)
    stats = flow.run(progress_interval=1e9, log_path=log)
    return flow, stats


def rel(a, b):
    return float(np.linalg.norm(a.astype(float) - b.astype(float)) /
                 np.linalg.norm(b.astype(float)))


# ----------------------------------------------------------------------------
# forward then inverse
# ----------------------------------------------------------------------------
@needs_sfradon
def test_forward_inverse_in_one_flow(tmp_path):
    src = make_cmps(tmp_path / "a.wiz")
    run_job(job(tmp_path, f"in file=a.wiz\n{FWD}\n{INV}\nout file=o.wiz\n"))
    o = wiz.open(tmp_path / "o.wiz")
    assert o.attributes(hidden=True) == src.attributes(hidden=True)
    for n in src.attributes(hidden=True):
        np.testing.assert_array_equal(o.header(n), src.header(n), err_msg=n)
    assert rel(o.vector("TRACE"), src.vector("TRACE")) < 0.02
    assert rel(o.vector("EXTRA"), src.vector("EXTRA")) < 0.02      # every vector, aligned
    np.testing.assert_allclose(o.vector("EXTRA"), 2 * o.vector("TRACE"), rtol=1e-4, atol=1e-6)
    assert o.sorted_by == ["cdp"]


@needs_sfradon
def test_forward_out_in_inverse_with_geometry(tmp_path):
    src = make_cmps(tmp_path / "a.wiz")
    run_job(job(tmp_path, f"in file=a.wiz\n{FWD}\n{INV}\nout file=one.wiz\n", "one.job"))
    run_job(job(tmp_path, f"in file=a.wiz\n{FWD}\nout file=q.wiz\n", "fwd.job"))
    q = wiz.open(tmp_path / "q.wiz")
    assert q.sorted_by == ["cdp", "q"] and q.attributes()["q"]["units"] == "ms"
    assert "offset" not in q.attributes() and q.ntr == 2 * 126
    run_job(job(tmp_path, f"in file=q.wiz\n{INV} geometry=a.wiz\nout file=back.wiz\n",
                "inv.job"))
    back, one = wiz.open(tmp_path / "back.wiz"), wiz.open(tmp_path / "one.wiz")
    for n in src.attributes(hidden=True):
        np.testing.assert_array_equal(back.header(n), src.header(n), err_msg=n)
    np.testing.assert_allclose(back.vector("TRACE"), one.vector("TRACE"), rtol=0, atol=1e-6)

    with pytest.raises(WizError, match="no geometry for the sfradon inverse: the q-domain "
                                       r"stream was read from disk .* give geometry="):
        load_job(job(tmp_path, f"in file=q.wiz\n{INV}\n", "nogeo.job")).validate()
    make_cmps(tmp_path / "one_cdp.wiz", ncdp=1)
    with pytest.raises(WizError, match=r"gather \(2,\) is not in geometry dataset"):
        run_job(job(tmp_path, f"in file=q.wiz\n{INV} geometry=one_cdp.wiz\nout file=x.wiz\n",
                    "miss.job"))


@needs_sfradon
def test_geometry_written_earlier_in_the_same_flow(tmp_path):
    """out writes the geometry before the forward: it exists only when the flow
    ends, so validation (the editor too) uses what out writes, and the run the stash."""
    src = make_cmps(tmp_path / "a.wiz")
    text = (f"in file=a.wiz\nout file=orig.wiz\n{FWD}\nout file=q.wiz\n"
            f"{INV} geometry=./orig.wiz\nout file=back.wiz\n")
    j = job(tmp_path, text)
    infos = load_job(j).validate(static=True)
    assert "offset" in infos[-1].attributes and "q" not in infos[-1].attributes
    assert not (tmp_path / "orig.wiz").exists()
    run_job(j)
    back = wiz.open(tmp_path / "back.wiz")
    for n in src.attributes(hidden=True):
        np.testing.assert_array_equal(back.header(n), src.header(n), err_msg=n)
    assert rel(back.vector("TRACE"), src.vector("TRACE")) < 0.02

    # no forward in this flow: there is no stash, and orig2.wiz is not there yet
    with pytest.raises(WizError, match=r"parameter 'geometry': .*orig2.wiz is written by "
                                       r".*\(out\) in this flow .* run the inverse in a "
                                       r"later job"):
        load_job(job(tmp_path, f"in file=q.wiz\nout file=orig2.wiz\n{INV} "
                               f"geometry=orig2.wiz\n", "n.job")).validate(static=True)


@needs_sfradon
def test_count_mismatch_between_stash_and_geometry(tmp_path):
    make_cmps(tmp_path / "a.wiz")
    other = tmp_path / "short.wiz"                      # cdp 1 with 47 traces, not 48
    full = wiz.open(make_cmps(tmp_path / "full.wiz").path)
    with wiz.DatasetWriter(other, nt=NT, dt=DT, t0=0.0, sorted_by=["cdp"]) as w:
        w.define("offset", "f32", units="m")
        keep = np.flatnonzero(full.header("cdp") == 1)[:-1]
        w.append({"TRACE": full.vector("TRACE")[keep], "EXTRA": full.vector("EXTRA")[keep]},
                 {n: full.header(n)[keep] for n in ("cdp", "offset", "sx", "line")})
    with pytest.raises(WizError, match=r"gather \(1,\): the forward transform had 48 traces, "
                                       r"geometry .*short.wiz has 47"):
        run_job(job(tmp_path, f"in file=a.wiz\n{FWD}\n{INV} geometry=short.wiz\n"
                              f"out file=x.wiz\n"))


# ----------------------------------------------------------------------------
# what the forward keeps, logs and declares
# ----------------------------------------------------------------------------
@needs_sfradon
def test_dropped_attributes_logged_once_and_keep(tmp_path):
    make_cmps(tmp_path / "a.wiz")
    run_job(job(tmp_path, f"in file=a.wiz\n{FWD} keep=line\nout file=q.wiz\n"),
            log=tmp_path / "f.log")
    log = (tmp_path / "f.log").read_text()
    assert log.count("dropped trace attributes") == 1
    assert "sfradon: forward to q: dropped trace attributes offset, sx (kept: cdp, line" in log
    q = wiz.open(tmp_path / "q.wiz")
    assert set(q.attributes()) == {"cdp", "line", "q", "tracf"}
    np.testing.assert_array_equal(q.header("tracf")[:3], [1, 2, 3])
    np.testing.assert_allclose(q.header("q")[:3], [-100, -96, -92])
    with pytest.raises(WizError, match=r"attribute sx is not constant in gather \(1,\) .*; "
                                       r"keep= only takes attributes constant per gather"):
        run_job(job(tmp_path, f"in file=a.wiz\n{FWD} keep=sx\nout file=x.wiz\n", "bad.job"))


@needs_sfradon
def test_stream_info_dry_run_and_editor(tmp_path, capsys):
    make_cmps(tmp_path / "a.wiz")
    j = job(tmp_path, f"in file=a.wiz\n{FWD}\n{INV}\nout file=o.wiz\n")
    infos = load_job(j).validate(static=True)
    fwd, inv = infos[1], infos[2]
    assert "q" in fwd.attributes and fwd.attributes["q"] == {"type": "f32", "units": "ms"}
    assert "offset" not in fwd.attributes and "tracf" in fwd.attributes
    assert fwd.sort_keys == ["cdp", "q"] and fwd.grouped and len(fwd.domains) == 1
    assert "offset" in inv.attributes and "q" not in inv.attributes and not inv.domains
    assert main(["run", str(j), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "transform (forward)" in out and "transform (inverse)" in out
    assert "+q(f32)" in out and "-offset" in out
    text = f"in file=a.wiz\n{FWD}\nlist keys="
    labels = [i.label for i in analysis.complete(text, str(j), 3, len("list keys="), {})]
    assert "q" in labels and "offset" not in labels


@needs_sfradon
def test_linear_p_in_s_per_km_whatever_x0(tmp_path):
    """sfradon's linear p is in seconds per x0 metres: the attribute p (s/km) is
    1000 * p / x0, whatever x0 the job uses."""
    src = make_cmps(tmp_path / "a.wiz")
    lin = "sfradon adj=y np=11 dp=0.1 inv=y spk=n"
    run_job(job(tmp_path, f"in file=a.wiz\n{lin} x0=3000 p0=-0.6\n"
                          "sfradon adj=n x0=3000\nout file=o.wiz\n"))
    o = wiz.open(tmp_path / "o.wiz")
    np.testing.assert_array_equal(o.header("wiz_id"), src.header("wiz_id"))
    run_job(job(tmp_path, f"in file=a.wiz\n{lin} x0=3000 p0=-0.6\nout file=p.wiz\n", "p.job"))
    p = wiz.open(tmp_path / "p.wiz")
    np.testing.assert_allclose(p.header("p")[:11], 1000 * (-0.6 + 0.1 * np.arange(11)) / 3000,
                               rtol=1e-6)              # -0.2 .. 0.133 s/km
    assert p.attributes()["p"]["units"] == "s/km"
    run_job(job(tmp_path, "in file=p.wiz\nsfradon adj=n x0=3000 geometry=a.wiz\n"
                          "out file=back.wiz\n", "back.job"))
    np.testing.assert_allclose(wiz.open(tmp_path / "back.wiz").vector("TRACE"),
                               o.vector("TRACE"), rtol=0, atol=1e-6)


# ----------------------------------------------------------------------------
# tpad: zero time on top, kept in the transformed domain
# ----------------------------------------------------------------------------
LIN = "sfradon adj=y x0=1000 p0=0 dp=0.01 np=76 inv=y spk=n"


def make_shot(path):
    """A shot (shot 1): a direct wave of intercept 20 ms from the nearest offset
    (150 m) and a reflection, 500 ms at zero offset. Its linear tau-p model reaches
    negative tau (tau = t - p x), which sfradon drops unless the input is padded."""
    from test_radon import ricker
    x = 150.0 + 25.0 * np.arange(NX)
    data = np.array([ricker(20 + xi / 1.5) + ricker(np.hypot(500, xi / 1.6)) for xi in x])
    with wiz.DatasetWriter(path, nt=NT, dt=DT, t0=0.0, sorted_by=["shot"]) as w:
        w.define("offset", "f32", units="m")
        w.append({"TRACE": data.astype(np.float32)},
                 {"shot": np.ones(NX, np.int32), "offset": x.astype(np.float32)})
    return wiz.open(path)


@needs_sfradon
def test_tpad_keeps_negative_tau(tmp_path):
    src = make_shot(tmp_path / "s.wiz")
    run_job(job(tmp_path, f"in file=s.wiz\n{LIN}\nsfradon adj=n x0=1000\nout file=o.wiz\n"))
    run_job(job(tmp_path, f"in file=s.wiz\n{LIN} tpad=200\nout file=p.wiz\n"
                          f"sfradon adj=n x0=1000\nout file=o2.wiz\n", "pad.job"))
    p = wiz.open(tmp_path / "p.wiz")
    assert (p.nt, p.t0) == (NT + 50, -200.0)
    o, o2 = wiz.open(tmp_path / "o.wiz"), wiz.open(tmp_path / "o2.wiz")
    assert (o2.nt, o2.t0) == (NT, 0.0)
    assert rel(o.vector("TRACE"), src.vector("TRACE")) > 0.05        # the fan
    assert rel(o2.vector("TRACE"), src.vector("TRACE")) < 0.03
    for n in src.attributes(hidden=True):
        np.testing.assert_array_equal(o2.header(n), src.header(n), err_msg=n)

    # read back from disk: the pad is found from geometry='s time axis
    run_job(job(tmp_path, "in file=p.wiz\nsfradon adj=n x0=1000 geometry=s.wiz\n"
                          "out file=back.wiz\n", "back.job"))
    back = wiz.open(tmp_path / "back.wiz")
    assert (back.nt, back.t0) == (NT, 0.0)
    np.testing.assert_allclose(back.vector("TRACE"), o2.vector("TRACE"), rtol=0, atol=1e-6)


@needs_sfradon
def test_tpad_same_with_workers(tmp_path):
    make_cmps(tmp_path / "a.wiz", ncdp=4)
    for name, w in (("one", ""), ("w", " workers=3")):
        run_job(job(tmp_path, f"in file=a.wiz\n{FWD} tpad=100{w}\n{INV}{w}\n"
                              f"out file={name}.wiz\n", f"{name}.job"))
    a, b = wiz.open(tmp_path / "one.wiz"), wiz.open(tmp_path / "w.wiz")
    assert (a.nt, a.t0) == (NT, 0.0)
    np.testing.assert_array_equal(a.vector("TRACE"), b.vector("TRACE"))


@needs_sfradon
def test_tpad_checks(tmp_path):
    make_shot(tmp_path / "s.wiz")

    def check(body, match, name):
        with pytest.raises(WizError, match=match):
            load_job(job(tmp_path, body, name)).validate(static=True)

    check(f"in file=s.wiz\n{LIN} tpad=10\n", r"parameter 'tpad': must be a multiple of "
                                             r"dt=4 ms, got 10", "a.job")
    check(f"in file=s.wiz\n{LIN} tpad=-8\n", r"parameter 'tpad': must be >= 0", "b.job")
    check(f"in file=s.wiz\n{LIN}\nsfradon adj=n x0=1000 tpad=8\n",
          r"parameter 'tpad': only used by the forward transform", "c.job")
    # a padded p domain against a geometry that does not fit it
    run_job(job(tmp_path, f"in file=s.wiz\n{LIN} tpad=200\nout file=p.wiz\n", "p.job"))
    with wiz.DatasetWriter(tmp_path / "late.wiz", nt=NT, dt=DT, t0=100.0,
                           sorted_by=["shot"]) as w:
        w.define("offset", "f32", units="m")
        w.append({"TRACE": np.zeros((NX, NT), np.float32)},
                 {"shot": np.ones(NX, np.int32), "offset": np.zeros(NX, np.float32)})
    check("in file=p.wiz\nsfradon adj=n x0=1000 geometry=late.wiz\n",
          r"parameter 'geometry': sfradon inverse: the stream \(nt=350 t0=-200\) is not "
          r"geometry .*late.wiz \(nt=300 t0=100\) with a pad on top", "d.job")


@needs_sfradon
def test_inverse_must_match_the_forward_axis_settings(tmp_path):
    make_cmps(tmp_path / "a.wiz")
    with pytest.raises(WizError, match="parameter 'x0': the forward transform used x0=3000.0; "
                                       "the inverse must use the same value, got x0=1.0"):
        load_job(job(tmp_path, f"in file=a.wiz\n{FWD}\nsfradon adj=n parab=y\n")
                 ).validate(static=True)
    with pytest.raises(WizError, match="expects the p domain"):   # parab differs: no p
        load_job(job(tmp_path, f"in file=a.wiz\n{FWD}\nsfradon adj=n x0=3000\n",
                     "b.job")).validate(static=True)


@needs_sfradon
def test_inverse_needs_the_q_domain(tmp_path):
    make_cmps(tmp_path / "a.wiz")
    with pytest.raises(WizError, match=r"sfradon adj=n \(inverse\) expects the q domain "
                                       r"\(attribute q\), e.g. after sfradon adj=y parab=y"):
        load_job(job(tmp_path, f"in file=a.wiz\n{INV}\n")).validate(static=True)
    with pytest.raises(WizError, match="adj=y \\(forward\\) needs np=, p0=, dp="):
        load_job(job(tmp_path, "in file=a.wiz\nsfradon adj=y parab=y x0=3000\n",
                     "n.job")).validate(static=True)


# ----------------------------------------------------------------------------
# ids, attachments, workers
# ----------------------------------------------------------------------------
@needs_sfradon
def test_fresh_ids_unique_within_the_flow(tmp_path):
    src = make_cmps(tmp_path / "a.wiz")
    caps = [Capture(), Capture()]
    flow = load_job(job(tmp_path, f"in file=a.wiz\n{FWD}\n"))
    fwd = flow.modules[1]
    flow.add(caps[0])
    for m in load_job(job(tmp_path, f"in file=a.wiz\n{INV}\n{FWD}\n", "b.job")).modules[1:]:
        flow.add(m)
    flow.add(caps[1])
    flow.run(progress_interval=1e9)
    first = np.concatenate([g.headers["wiz_id"] for g in caps[0].gathers])
    second = np.concatenate([g.headers["wiz_id"] for g in caps[1].gathers])
    assert len(set(first)) == first.size and len(set(second)) == second.size
    assert not set(first) & set(second)
    assert first.min() > src.header("wiz_id").max()
    assert fwd.behavior_label() == "transform (forward)"


@needs_sfradon
def test_stash_survives_modules_that_rebuild_gathers(tmp_path):
    make_cmps(tmp_path / "a.wiz")
    plain = f"in file=a.wiz\n{FWD}\n{INV}\nout file=one.wiz\n"
    via = (f"in file=a.wiz\n{FWD}\nsfbandpass fhi=100\nsort keys=cdp,q scope=gather\n"
           f"traces compute name=Y expr=TRACE\ntraces delete names=Y\n{INV}\n"
           f"out file=via.wiz\n")
    run_job(job(tmp_path, plain, "p.job"))
    run_job(job(tmp_path, via, "v.job"))
    a, b = wiz.open(tmp_path / "one.wiz"), wiz.open(tmp_path / "via.wiz")
    for n in a.attributes(hidden=True):
        np.testing.assert_array_equal(b.header(n), a.header(n), err_msg=n)


@needs_sfradon
def test_workers_same_result(tmp_path):
    make_cmps(tmp_path / "a.wiz", ncdp=5)
    run_job(job(tmp_path, f"in file=a.wiz\n{FWD}\n{INV}\nout file=one.wiz\n", "1.job"))
    run_job(job(tmp_path, f"in file=a.wiz\n{FWD} workers=3\n{INV} workers=3\nout file=w.wiz\n",
                "3.job"))
    a, b = wiz.open(tmp_path / "one.wiz"), wiz.open(tmp_path / "w.wiz")
    np.testing.assert_array_equal(a.vector("TRACE"), b.vector("TRACE"))
    np.testing.assert_array_equal(a.header("wiz_id"), b.header("wiz_id"))


class _Twice(Module):
    """Test transform: each gather's traces repeated twice (or nt/key changed)."""
    name = "twice"
    trace_behavior = "transform"

    def __init__(self, *a, nt_plus=0, key_plus=0, **kw):
        super().__init__(*a, **kw)
        self.nt_plus, self.key_plus = nt_plus, key_plus

    def validate(self, info):
        return info.replace()

    def process(self, g):
        vectors = {n: np.pad(np.concatenate([a, a]), ((0, 0), (0, self.nt_plus)))
                   for n, a in g.vectors.items()}
        key = (g.key[0] + self.key_plus,) if self.key_plus else g.key
        yield Gather(key, {k: np.concatenate([c, c]) for k, c in g.headers.items()}, vectors)


def test_transform_must_keep_nt_and_key(tmp_path):
    make_cmps(tmp_path / "a.wiz")
    Flow([In(file=tmp_path / "a.wiz"), _Twice(), Capture()]).run(progress_interval=1e9)
    with pytest.raises(WizError, match="transform changed nt from 300 to 302 in gather "
                                       r"\(1,\); a transform keeps the trace length"):
        Flow([In(file=tmp_path / "a.wiz"), _Twice(nt_plus=2)]).run(progress_interval=1e9)
    with pytest.raises(WizError, match=r"transform turned gather \(1,\) into gather \(11,\); "
                                       r"a transform keeps the gather key"):
        Flow([In(file=tmp_path / "a.wiz"), _Twice(key_plus=10)]).run(progress_interval=1e9)


def test_attachments_carried_by_the_flow_not_written(tmp_path):
    class Tag(Module):
        name = "tag"

        def process(self, g):
            g.attachments["seen"] = g.key
            yield g

    class Rebuild(Module):                  # a module that makes new gathers
        name = "rebuild"

        def process(self, g):
            yield Gather(g.key, dict(g.headers), dict(g.vectors))

    make_cmps(tmp_path / "a.wiz")
    cap = Capture()
    Flow([In(file=tmp_path / "a.wiz"), Tag(), Rebuild(), cap,
          Out(file=tmp_path / "o.wiz")]).run(progress_interval=1e9)
    assert [g.attachments["seen"] for g in cap.gathers] == [(1,), (2,)]
    assert "seen" not in wiz.open(tmp_path / "o.wiz").attributes(hidden=True)


# ----------------------------------------------------------------------------
# descriptor, SeisVis
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("change, msg", [
    ({"trace_behavior": "1:1"}, "transform: is for trace_behavior: transform"),
    ({"package": "su"}, "is for Madagascar programs"),
    ({"transform": {"direction": {"param": "adj", "forward": True}}},
     "needs direction, positions, count and axis"),
    ({"transform": "x"}, "needs direction, positions, count and axis"),
])
def test_transform_descriptor_checks(change, msg):
    import yaml
    from wiz.adapters import BUILTIN_DIRS
    from wiz.adapters.descriptor import parse_descriptor
    data = yaml.safe_load((BUILTIN_DIRS[1] / "sfradon.yaml").read_text())
    data.update(change)
    if data["package"] == "su":
        data.pop("axis2", None)
    with pytest.raises(WizError, match=msg):
        parse_descriptor(data)


def test_sfradon_descriptor_is_a_transform():
    from wiz.adapters import BUILTIN_DIRS
    from wiz.adapters.descriptor import load_descriptor
    d = load_descriptor(BUILTIN_DIRS[1] / "sfradon.yaml")
    t = d.transform
    assert d.trace_behavior == "transform" and t.direction == "adj" and t.forward is True
    assert (t.positions_param, t.positions_attribute, t.count) == ("offset", "offset", "nx")
    assert [(a.attribute, a.units, a.scale) for a in t.axes] == [("q", "ms", 1000.0),
                                                                  ("p", "s/km", 1000.0)]


@needs_sfradon
def test_q_domain_dataset_opens_in_seisvis_grouped_by_cdp(tmp_path):
    wl = pytest.importorskip("seisvis.io.wiz_loader")
    from seisvis.models.sort_config import stored_order_sort_config
    make_cmps(tmp_path / "a.wiz", ncdp=3)
    run_job(job(tmp_path, f"in file=a.wiz\n{FWD}\nout file=q.wiz\n"))
    ds = wl.load_wiz(tmp_path / "q.wiz")
    assert tuple(ds.stored_order) == ("cdp", "q")
    ds.populate_surange()                    # the header scan SeisVis runs on open
    gi = ds.group_index
    cfg = stored_order_sort_config(ds.stored_order, ds.header_fields_available,
                                   gi.non_integral_fields, values=gi.field_array("cdp"))
    assert cfg is not None and cfg.primary.field == "cdp" and cfg.committed
    assert np.unique(gi.field_array("cdp")).tolist() == [1, 2, 3]
