"""Semantic tokens (wiz.lsp.semantic), checked through the server's LSP encoding."""
import json
import time
from pathlib import Path

import pytest

pytest.importorskip("pygls")

from lsprotocol import types as T                       # noqa: E402

from wiz.lsp import analysis, semantic                  # noqa: E402
from wiz.lsp.server import LEGEND, encode               # noqa: E402
from wiz.runtime import Flow                            # noqa: E402

from test_io import make_wiz       # 6 shots x 20 traces (fldr, tracf, offset, wb_twt), TRACE

PACKAGE_JSON = Path(__file__).resolve().parents[1] / "editors" / "vscode" / "package.json"


@pytest.fixture
def ws(tmp_path):
    make_wiz(tmp_path / "a.wiz")
    make_wiz(tmp_path / "b.wiz", seed=2)
    return tmp_path


def decode(data):
    """LSP relative encoding -> [(line, col, length, type, {modifiers})], 0-based."""
    out, line, col = [], 0, 0
    for i in range(0, len(data), 5):
        dl, dc, length, typ, bits = data[i:i + 5]
        line += dl
        col = col + dc if dl == 0 else dc
        mods = {m for j, m in enumerate(LEGEND.token_modifiers) if bits & (1 << j)}
        out.append((line, col, length, LEGEND.token_types[typ], mods))
    return out


def toks(ws, text, env=None, within=None):
    """{(line, text): [(type, modifiers), ...]} with 1-based lines, plus the raw list."""
    lines = text.splitlines()
    data = encode(semantic.tokens(text, str(ws / "t.job"), {} if env is None else env),
                  lines, within)
    raw = decode(data)
    found: dict = {}
    for line, col, length, typ, mods in raw:
        found.setdefault((line + 1, lines[line][col:col + length]), []).append((typ, mods))
    return found, raw


def test_vector_created_referenced_dropped(ws):
    text = ("in file=a.wiz\n"
            "traces compute name=ENV expr=\"abs(TRACE)\"\n"
            "qcamp vector=ENV from=0 to=100 out=rms\n"
            "sort keys=fldr drop=ENV\n"
            "traces compute name=X expr=ENV*2\n")
    t, _ = toks(ws, text)
    assert t[(2, "ENV")] == [("vector", {"declaration"})]
    assert t[(3, "ENV")] == [("vector", set())]
    assert t[(4, "ENV")] == [("vector", {"dropped"})]
    assert t[(5, "ENV")] == [("vector", {"dropped"})]       # validation flags it too
    assert any("ENV" in d.message for d in analysis.diagnostics(text, str(ws / "t.job"), {}))
    assert (5, "X") not in t                                 # validation never got there


def test_same_module_reads_what_it_drops(ws):
    t, _ = toks(ws, "in file=a.wiz\n"
                    "traces compute name=ENV expr=TRACE*2\n"
                    "qcamp vector=ENV from=0 to=100 out=rms drop=ENV\n")
    assert t[(3, "ENV")] == [("vector", set()), ("vector", {"dropped"})]


def test_attributes_from_input_and_created(ws):
    text = ("in file=a.wiz select=range(tracf, 1, 10)\n"
            "attributes add name=a2 expr=\"offset*2\" units=m\n"
            "attributes add name=a2 value=1 overwrite=true\n"
            "sort keys=fldr,-a2\n"
            "qcamp from=wb_twt-50 to=wb_twt+50 out=rms\n"
            "list keys=fldr,a2,rms,nosuch\n")
    t, _ = toks(ws, text)
    assert t[(1, "in")] == [("module", {"defaultLibrary"})]
    assert t[(1, "range")] == [("function", set())]
    assert t[(1, "tracf")] == [("attribute", set())]          # the input file's
    assert t[(2, "attributes")] == [("module", {"defaultLibrary"})]
    assert t[(2, "add")] == [("action", set())]
    assert t[(2, "a2")] == [("attribute", {"declaration"})]
    assert t[(2, "offset")] == [("attribute", set())]
    assert t[(3, "a2")] == [("attribute", {"modification"})]
    assert t[(4, "a2")] == [("attribute", set())]
    assert t[(5, "wb_twt")] == [("attribute", set())] * 2
    assert t[(5, "rms")] == [("attribute", {"declaration"})]
    assert t[(6, "rms")] == [("attribute", set())]
    assert (6, "nosuch") not in t                              # unknown: the diagnostic covers it
    assert t[(6, "keys")] == [("parameter", set())]


def test_names_inside_quoted_expression(ws):
    text = ("in file=a.wiz\n"
            "attributes add name=scale value=2\n"
            "traces copy from=TRACE to=MODEL\n"
            "traces compute name=RES expr=\"TRACE - MODEL*scale + 1e3*sqrt(offset)\"\n")
    t, raw = toks(ws, text)
    assert t[(3, "MODEL")] == [("vector", {"declaration"})]
    assert t[(4, "TRACE")] == [("vector", set())]
    assert t[(4, "MODEL")] == [("vector", set())]
    assert t[(4, "scale")] == [("attribute", set())]
    assert t[(4, "sqrt")] == [("function", set())]
    assert t[(4, "offset")] == [("attribute", set())]
    assert (4, "e3") not in t
    line4 = [r for r in raw if r[0] == 3]
    assert {r[3] for r in line4} <= {"module", "action", "parameter", "vector", "attribute",
                                     "function"}               # nothing for numbers/operators


def test_merge_vec(ws):
    t, _ = toks(ws, "in file=a.wiz merge=vec(b.wiz, TRACE, MODEL) match=fldr,tracf\n"
                    "traces compute name=D expr=TRACE-MODEL\n")
    assert t[(1, "vec")] == [("function", set())]
    assert t[(1, "TRACE")] == [("vector", set())]
    assert t[(1, "MODEL")] == [("vector", {"declaration"})]
    assert t[(1, "fldr")] == [("attribute", set())]
    assert t[(2, "MODEL")] == [("vector", set())]


def test_macros(ws):
    env = {"D": str(ws), "K": "fldr"}
    text = 'in file=$D/a.wiz\nsort keys=${K}\nlist keys=fldr file="$$x.txt"\n'
    t, _ = toks(ws, text, env)
    assert t[(1, "$D")] == [("macro", set())]
    assert t[(2, "${K}")] == [("macro", set())]
    assert not any(typ == "macro" for (line, _), v in t.items() if line == 3 for typ, _ in v)


def test_errors_keep_lexical_tokens(ws):
    text = ("in file=a.wiz\n"
            "sort keys=fldr \"oops\n"
            "nosuchmodule x=1\n"
            "list keys=fldr\n")
    t, _ = toks(ws, text)
    assert t[(2, "sort")] == [("module", {"defaultLibrary"})]
    assert t[(2, "keys")] == [("parameter", set())]
    assert (3, "nosuchmodule") not in t
    assert t[(3, "x")] == [("parameter", set())]
    assert t[(4, "list")] == [("module", {"defaultLibrary"})]
    assert (4, "fldr") not in t                     # past the first error: no stream


def test_range_matches_full(ws):
    text = ("in file=a.wiz\n"
            "traces compute name=ENV expr=\"abs(TRACE)\"\n"
            "attributes add name=a2 expr=offset*2\n"
            "sort keys=fldr,a2 drop=ENV\n")
    _, full = toks(ws, text)
    _, part = toks(ws, text, within=T.Range(T.Position(1, 0), T.Position(3, 0)))
    assert part == [r for r in full if r[0] in (1, 2)]
    assert part


def test_utf16_columns(ws):
    line = 'list file="𝄞.txt" keys=fldr'
    _, raw = toks(ws, "in file=a.wiz\n" + line + "\n")
    keys = line.index("keys")
    assert (1, keys + 1, 4, "parameter", set()) in raw      # 𝄞 is two UTF-16 units
    assert (1, keys + 6, 4, "attribute", set()) in raw


def _fifty_line_job():
    lines = ["in file=a.wiz select=range(fldr, 1, 3)"]
    for i in range(16):
        lines += [f"attributes add name=a{i} expr=offset*{i + 1} units=m",
                  f"traces compute name=V{i} expr=TRACE*a{i} drop=V{i - 1}" if i else
                  "traces compute name=V0 expr=TRACE*a0",
                  f"list keys=fldr,a{i} every=10 file=l{i}.txt"]
    lines.append("out file=o.wiz overwrite=true")
    return "\n".join(lines[:49] + [lines[-1]])


def test_fast_and_reuses_the_diagnostics_analysis(ws, no_samples, monkeypatch):
    text = _fifty_line_job()
    path = str(ws / "t.job")
    assert analysis.diagnostics(text, path, {}) == []
    calls = []
    real = Flow.validate
    monkeypatch.setattr(Flow, "validate", lambda self, *a, **k: calls.append(1) or
                        real(self, *a, **k))
    best = float("inf")
    for _ in range(3):
        t = time.perf_counter()
        encode(semantic.tokens(text, path, {}), text.splitlines())
        best = min(best, time.perf_counter() - t)
    assert calls == [], "semantic tokens validated again instead of reusing the analysis"
    assert best < 0.1, f"semantic tokens took {best * 1000:.0f} ms"

    analysis._ANALYSES.clear()                       # cold: one validation, same budget
    t = time.perf_counter()
    found = semantic.tokens(text, path, {})
    cold = time.perf_counter() - t
    assert len(calls) == 1
    assert cold < 0.1, f"cold semantic tokens took {cold * 1000:.0f} ms"
    assert any(x.type == "vector" and "dropped" in x.mods for x in found)
    assert not any(p.parent.name == "vectors" for p in no_samples)


def test_legend_matches_vscode_package_json():
    """The legend's non-standard names are what the VS Code extension declares."""
    pkg = json.loads(PACKAGE_JSON.read_text())["contributes"]
    standard_types = {t.value for t in T.SemanticTokenTypes}
    standard_mods = {m.value for m in T.SemanticTokenModifiers}
    custom_types = [t for t in semantic.LEGEND_TYPES if t not in standard_types]
    custom_mods = [m for m in semantic.LEGEND_MODIFIERS if m not in standard_mods]
    assert sorted(d["id"] for d in pkg["semanticTokenTypes"]) == sorted(custom_types)
    assert sorted(d["id"] for d in pkg["semanticTokenModifiers"]) == sorted(custom_mods)
    supers = {d["id"]: d["superType"] for d in pkg["semanticTokenTypes"]}
    assert supers == {"module": "function", "action": "keyword",
                      "vector": "variable", "attribute": "property"}
    for entry in pkg["semanticTokenScopes"]:
        assert entry["language"] == "wizjob"
        assert set(entry["scopes"]) <= set(semantic.LEGEND_TYPES)
    assert list(LEGEND.token_types) == list(semantic.LEGEND_TYPES)
