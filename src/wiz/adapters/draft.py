"""`wiz adapter draft-su|draft-rsf PROGRAM`: a first descriptor from a self-doc.

Madagascar drafts come from its Python self-documentation (rsf.doc.progs, filled
by `import rsf.prog`), read in a separate Python process; see rsf_selfdoc().
SU drafts:

The self-doc comes from `sudoc PROGRAM`, or else from running the program with
no arguments and a terminal as stdin (SU prints its self-doc only then; with a
pipe it waits for traces). Every `name=default  help` line of the parameter
sections becomes a parameter, with its type, units and su_key kind guessed;
the header lines become headers_read/headers_written. The draft is marked
`review: true`, which keeps it from being registered until someone has checked
it against the self-doc and the source and removed the flag.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

from ..dataset import WizError
from ..su import DATASET_FIELDS, SU_KEYS
from .descriptor import WIZ_ID_FIELDS, DescriptorError, _param, parse_descriptor

# name=default help; the default is glued to '=' ("xmute=<tab>array of ..." has none)
_PARAM_LINE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*=(\S*)\s*(.*?)\s*$")
_SECTION_START = re.compile(r"parameters", re.I)
_SECTION_END = re.compile(r"^\s*(notes?|credits?|examples?|defaults?|operation|caveats?|"
                          r"comments?|technical|references?|algorithm|trace header)\b", re.I)
_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
_INT = re.compile(r"^[-+]?\d+$")
_SECONDS = re.compile(r"\b(sec|secs|seconds?)\b|\(s\)", re.I)
_HZ = re.compile(r"\bhz\b", re.I)
_KEY_HELP = re.compile(r"header (key ?)?word|key header|header key|keyword", re.I)
_NOT_PARAMS = {"stdin", "stdout"}
_SKIP_HEADERS = set(DATASET_FIELDS) | set(WIZ_ID_FIELDS)


def _su_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    root = os.environ.get("CWPROOT")
    return shutil.which(name, path=str(Path(root) / "bin")) if root else None


def selfdoc(program: str, timeout: float = 30.0) -> tuple[str, str]:
    """(self-doc text, how it was obtained) of an SU program."""
    sudoc = _su_tool("sudoc")
    if sudoc:
        try:
            r = subprocess.run([sudoc, program], capture_output=True, text=True,
                               timeout=timeout)
            if r.returncode == 0 and program.upper() in (r.stdout or "").upper() \
                    and any(_PARAM_LINE.match(x) for x in r.stdout.splitlines()):
                return r.stdout, f"sudoc {program}"
        except (OSError, subprocess.TimeoutExpired):
            pass
    exe = _su_tool(program)
    if exe is None:
        raise WizError(f"{program} not found on PATH or in $CWPROOT/bin, and sudoc does "
                       f"not know it")
    import pty

    master, slave = pty.openpty()      # SU prints its self-doc when stdin is a terminal
    try:
        p = subprocess.Popen([exe], stdin=slave, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT)
        os.close(slave)
        slave = -1
        out = p.communicate(timeout=timeout)[0].decode(errors="replace")
    except subprocess.TimeoutExpired:
        p.kill()
        raise WizError(f"{exe} printed no self-doc within {timeout:g} s") from None
    finally:
        if slave >= 0:
            os.close(slave)
        os.close(master)
    if program.upper() not in out.upper():
        raise WizError(f"{exe} with no arguments did not print a self-doc:\n{out[:500]}")
    return out, f"{exe} (self-doc)"


def parse_selfdoc(text: str, program: str) -> dict:
    """The parts of a self-doc a descriptor needs: help, params, headers."""
    help_ = ""
    params: list[dict] = []
    seen: set[str] = set()
    read: list[str] = []
    written: list[str] = []
    in_params = False
    for raw in text.splitlines():
        line = raw.replace("\t", "    ").rstrip()
        if not help_:
            m = re.match(rf"^\s*{re.escape(program)}\s+-+\s+(.*)$", line, re.I)
            if m:
                help_ = m.group(1).strip()
                help_ = help_[:1].upper() + help_[1:]
                continue
        low = line.strip().lower()
        if low.startswith("trace header fields accessed"):
            read += _header_list(line.split(":", 1)[1])
            continue
        if low.startswith("trace header fields modified"):
            written += _header_list(line.split(":", 1)[1])
            continue
        if _SECTION_END.match(line):
            in_params = False
        if _SECTION_START.search(line) and "=" not in line:
            in_params = True
            continue
        if not in_params:
            continue
        m = _PARAM_LINE.match(line)
        if not m or m.group(1) in _NOT_PARAMS or m.group(1) == program:
            continue
        name, default, help_text = m.group(1), m.group(2), m.group(3)
        if name in seen:
            continue
        seen.add(name)
        params.append({"line": raw.strip(), **_guess(name, default, help_text)})
    names = {p["name"] for p in params}

    def resolve(fields):
        out = []
        for f in fields:
            if f.startswith("$") and f[1:] not in names:
                continue
            if f not in out:
                out.append(f)
        return out

    return {"help": help_ or f"{program} (SU)", "params": params,
            "headers_read": resolve(read), "headers_written": resolve(written)}


def _header_list(text: str) -> list[str]:
    out = []
    for tok in re.split(r"[,\s]+|\bor\b", text):
        tok = tok.strip(" .")
        if not tok:
            continue
        name, eq, _ = tok.partition("=")
        if eq and name.startswith("key"):
            out.append(f"${name}")
        elif tok in SU_KEYS and tok not in _SKIP_HEADERS:
            out.append(tok)
    return out


def _guess(name: str, default: str, help_text: str) -> dict:
    """Type, default, units and kind of one self-doc parameter (a guess)."""
    todo = []
    d = re.sub(r",?\.\.\.*$", "", default.strip())        # "0,..." -> "0"
    d = d.rstrip(",")
    items = [x for x in d.split(",") if x] if d else []
    is_list = "," in default or "array" in help_text.lower()
    p: dict = {"name": name}
    if name.startswith("key") or name.startswith("hmute") or _KEY_HELP.search(help_text):
        p["type"] = "strs" if is_list else "str"
        p["kind"] = "su_key"
        keys = [x for x in items if x in SU_KEYS]
        if keys and len(keys) == len(items):
            p["default"] = keys if is_list else keys[0]
    elif items and all(_INT.match(x) for x in items):
        if not is_list and items in (["0"], ["1"]) and (
                "flag" in help_text.lower() or re.match(r"^=\s*1\b", help_text)):
            p["type"], p["default"] = "bool", items == ["1"]
        else:
            p["type"] = "ints" if is_list else "int"
            vals = [int(x) for x in items]
            p["default"] = vals if is_list else vals[0]
    elif items and all(_NUMBER.match(x) for x in items):
        p["type"] = "floats" if is_list else "float"
        vals = [float(x) for x in items]
        p["default"] = vals if is_list else vals[0]
    else:
        p["type"] = "floats" if is_list else "float"
        if default and default.lower() not in ("none",):
            todo.append(f"self-doc default {default!r} is not a plain value")
    if re.search(r"file|dir", name, re.I) or \
            re.search(r"\b(files?|director(y|ies))\b", help_text, re.I):
        todo.append("names a file or directory: usually left out of a wiz adapter")
    if p["type"] in ("float", "floats") and _SECONDS.search(help_text):
        p["units"] = "s"
        todo.append("units s guessed from the help: check it is a time in seconds")
    elif p["type"] in ("float", "floats", "int", "ints") and _HZ.search(help_text):
        p["units"] = "Hz"
    if name in ("dt", "ns", "d1"):
        todo.append("wiz supplies this from the stream: usually left out")
    p["help"] = re.sub(r"\s+", " ", help_text).strip()
    p["todo"] = todo
    return p


def draft_text(program: str, doc: str, source: str) -> str:
    """The YAML text of a draft descriptor (checked to load, with review: true)."""
    info = parse_selfdoc(doc, program)
    lines = [
        f"# Draft made by `wiz adapter draft-su {program}` from `{source}` on "
        f"{date.today().isoformat()}.",
        "# Check every parameter (type, default, units, kind), mode and trace_behavior",
        "# against the self-doc and the source; delete what wiz cannot use (files, dt);",
        "# then remove `review: true` (until then the adapter is not registered).",
        f"program: {program}",
        "package: su",
        "review: true",
        f"help: {json.dumps(info['help'])}",
        "mode: stream            # TODO: stream (trace by trace), or gather if it works "
        "across traces",
        'trace_behavior: "1:1"   # TODO: 1:1, or reducing if it outputs fewer traces',
        "params:" if info["params"] else "params: []",
    ]
    for i, p in enumerate(info["params"]):
        entry = {k: v for k, v in p.items() if k not in ("line", "todo")}
        try:
            _param(entry, i, _raise)
        except DescriptorError as e:            # keep the draft loadable
            entry = {"name": p["name"], "type": "str", "help": p["help"]}
            p["todo"].append(f"could not use the guess ({e}); typed as str")
            try:
                _param(entry, i, _raise)
            except DescriptorError:
                p["todo"].append("reserved or invalid name: rename or delete")
                lines.append(f"  # {p['line']}")
                lines.append(f"  # TODO: {'; '.join(p['todo'])}")
                continue
        lines.append(f"  # {p['line']}")
        if p["todo"]:
            lines.append(f"  # TODO: {'; '.join(p['todo'])}")
        lines.append("  - " + _flow(entry))
    for key in ("headers_read", "headers_written"):
        lines.append(f"{key}: {json.dumps(info[key])}")
    text = "\n".join(lines) + "\n"
    import yaml

    parse_descriptor(yaml.safe_load(text), f"draft of {program}")   # must load
    return text


def _raise(msg):
    raise DescriptorError(msg)


def _flow(entry: dict) -> str:
    order = ["name", "type", "kind", "units", "default", "choices", "help"]
    parts = [f"{k}: {json.dumps(entry[k])}" for k in order if k in entry]
    return "{" + ", ".join(parts) + "}"


def write_draft(program: str, out=None, force: bool = False) -> Path:
    """Draft a descriptor for an SU program and write it atomically."""
    path = _out_path(program, out, force)
    doc, source = selfdoc(program)
    return _write(path, draft_text(program, doc, source))


def _out_path(program: str, out, force: bool) -> Path:
    path = Path(out) if out is not None else Path(f"{program}.yaml")
    if path.exists() and not force:
        raise WizError(f"{path} already exists (use --force to replace it)")
    return path


def _write(path: Path, text: str) -> Path:
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


# ----------------------------------------------------------------------------
# Madagascar: `wiz adapter draft-rsf PROGRAM`
# ----------------------------------------------------------------------------
# Runs in a separate Python process with Madagascar's package on its path, so
# its modules never load into wiz: prints the program's rsf.doc entry as JSON.
_RSF_SCRIPT = r"""
import json, sys
import rsf.prog, rsf.doc
p = rsf.doc.progs.get(sys.argv[1])
if p is None:
    print("\n" + json.dumps(None))
    sys.exit(0)
pars = []
for k, v in p.pars.items():
    d = v.default[1:] if v.default.startswith("=") else v.default
    pars.append({"name": k, "type": v.type.strip(), "default": d,
                 "range": v.range.strip(), "desc": v.desc.strip()})
print("\n" + json.dumps({"name": p.name, "desc": (p.desc or "").strip(),
                          "snps": (p.snps or "").strip(), "file": p.file or "",
                          "pars": pars}))
"""
_RSF_TYPES = {"int": "int", "float": "float", "bool": "bool", "string": "str",
              "ints": "ints", "floats": "floats", "strings": "strs"}
_UNIT_GUESSES = [   # (pattern on name + description, units, why)
    (re.compile(r"\bhz\b|frequenc", re.I), "Hz", "frequency"),
    (re.compile(r"velocit", re.I), "m/s",
     "a velocity (Madagascar defaults often assume km/s; wiz axes are m and s)"),
    (re.compile(r"slope", re.I), "s",
     "a slope in time per axis-2 unit (s per m; ms per m in wiz)"),
    (re.compile(r"\btime\b|\btaper\b|window length|\bt0\b", re.I), "s",
     "a time in seconds of axis 1"),
    (re.compile(r"offset|\bspace\b|distance", re.I), "m", "a distance along axis 2"),
]


def rsf_selfdoc(program: str, timeout: float = 60.0) -> dict:
    """Madagascar's self-doc of a program (rsf.doc.progs), as a dict."""
    root = os.environ.get("RSFROOT")
    if not root:
        exe = shutil.which(program)
        if exe is None:
            raise WizError(f"RSFROOT is not set and {program} is not on PATH: cannot find "
                           f"Madagascar's Python self-documentation")
        root = str(Path(exe).resolve().parent.parent)
    sites = sorted(Path(root).glob("lib/python3*/site-packages"))
    sites = [p for p in sites if (p / "rsf" / "doc.py").exists()]
    if not sites:
        raise WizError(f"no Madagascar Python package (lib/python3*/site-packages/rsf/doc.py) "
                       f"under {root}")
    site = sites[-1]
    version = site.parent.name                      # e.g. python3.12
    python = shutil.which(version) or sys.executable
    env = {**os.environ, "PYTHONPATH": str(site)}
    import tempfile

    with tempfile.TemporaryDirectory() as cwd:      # nothing imported from the cwd
        try:
            r = subprocess.run([python, "-c", _RSF_SCRIPT, program], capture_output=True,
                               text=True, env=env, cwd=cwd, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise WizError(f"cannot read Madagascar's self-doc with {python}: {e}") from None
    if r.returncode != 0:
        tail = "\n".join(r.stderr.strip().splitlines()[-5:])
        raise WizError(f"reading Madagascar's self-doc ({site}) with {python} failed:\n{tail}")
    doc = json.loads(r.stdout.strip().splitlines()[-1])
    if doc is None:
        raise WizError(f"Madagascar's self-doc ({site}) has no program {program!r}")
    doc["source"] = f"rsf.doc in {site}"
    return doc


def _rsf_default(d: str, type_: str):
    """(value or None, problem or None) for a self-doc default."""
    d = d.strip()
    if d == "":
        return None, None
    if type_ == "bool":
        if d in ("y", "n", "true", "false", "1", "0"):
            return d in ("y", "true", "1"), None
        return None, f"self-doc default {d!r}"
    if type_ == "str":
        return d.strip('"'), None
    items = d.strip("()").split(",") if type_ in ("ints", "floats", "strs") else [d]
    out = []
    for x in items:
        x = x.strip()
        try:
            out.append(int(x) if type_ in ("int", "ints") else float(x)
                       if type_ in ("float", "floats") else x)
        except ValueError:
            return None, f"self-doc default {d!r} is an expression"
    return (out if type_ in ("ints", "floats", "strs") else out[0]), None


def _rsf_param(par: dict, axis: int | None = None) -> tuple[dict | None, list[str]]:
    """A descriptor parameter (or None) and TODO notes for one rsf.doc parameter."""
    todo: list[str] = []
    name, rtype, desc = par["name"], par["type"], par["desc"]
    raw_default = par["default"]
    if axis is not None:                    # rect# -> rect1, rect2; default (125,1,1,...)
        name = name.rstrip("#") + str(axis)
        what = "time samples" if axis == 1 else "traces"
        desc = re.sub(r"#(-th)?\s+axis", f"axis {axis}", desc)
        desc = f"{desc} ({what})" if f"axis {axis}" in desc else f"{desc} (axis {axis}: {what})"
        items = [x.strip() for x in raw_default.strip("()").split(",")]
        raw_default = items[axis - 1] if len(items) >= axis and items[axis - 1] not in (
            "", "...") else ""
    if rtype == "file" or (rtype == "string" and re.search(r"\bfile\b", desc, re.I)):
        return None, ["auxiliary file: wiz cannot pass files"]
    type_ = _RSF_TYPES.get(rtype)
    if type_ is None:
        return None, [f"unknown self-doc type {rtype!r}"]
    p: dict = {"name": name, "type": type_}
    default, problem = _rsf_default(raw_default, type_)
    if problem:
        todo.append(f"{problem}: no default set")
    elif default is not None:
        p["default"] = default
    rng = par["range"]
    if rng and rng != "[y/n]":
        values = [x.strip() for x in rng.strip("[]").split(",") if x.strip()]
        if type_ in ("int", "str") and values and all(
                re.match(r"^[-+]?\d+$", v) if type_ == "int" else re.match(r"^\w+$", v)
                for v in values):
            p["choices"] = [int(v) for v in values] if type_ == "int" else values
        else:
            desc = f"{desc} (range {rng})"
    if type_ in ("float", "floats", "int", "ints"):
        for pattern, units, why in _UNIT_GUESSES:
            if pattern.search(f"{name} {desc}"):
                if units == "s" and type_ not in ("float", "floats"):
                    continue
                p["units"] = units
                todo.append(f"confirm units {units}: guessed as {why}")
                if units == "m/s" and "default" in p:
                    todo.append(f"self-doc default {p.pop('default')} left out (km/s?)")
                break
    p["help"] = re.sub(r"\s+", " ", desc).strip()
    return p, todo


def rsf_draft_text(program: str, doc: dict) -> str:
    """The YAML text of a draft Madagascar descriptor (checked to load)."""
    help_ = re.sub(r"\s+", " ", doc["desc"]).strip().rstrip(".") or f"{program} (Madagascar)"
    lines = [
        f"# Draft made by `wiz adapter draft-rsf {program}` from {doc['source']} on "
        f"{date.today().isoformat()}.",
        f"# Source: {doc['file']}" if doc.get("file") else "# Source: unknown",
        f"# Synopsis: {doc['snps']}" if doc.get("snps") else "# Synopsis: none",
        "# Check every parameter (type, default, units) and axis2 against the self-doc",
        "# and the source, then remove `review: true` (until then it is not registered).",
        f"program: {program}",
        "package: madagascar",
        "review: true",
        f"help: {json.dumps(help_)}",
        "mode: gather            # Madagascar programs run once per gather",
        'trace_behavior: "1:1"   # the output must keep the shape of the input',
        "axis2: trace            # TODO: {attribute: offset, tolerance: X} if the program "
        "reads o2/d2",
        "params:",
    ]
    n = 0
    for par in doc["pars"]:
        axes = [1, 2] if par["name"].endswith("#") else [None]
        for axis in axes:
            entry, todo = _rsf_param(par, axis)
            shown = f"{par['type']} {par['name']}={par['default']} {par['range']} " \
                    f"{par['desc']}".strip()
            lines.append(f"  # {re.sub(r'\\s+', ' ', shown)}")
            if entry is not None:
                try:
                    _param(entry, n, _raise)
                except DescriptorError as e:
                    todo.append(f"left out: {e}")
                    entry = None
            if todo:
                lines.append(f"  # TODO: {'; '.join(todo)}")
            if entry is not None:
                lines.append("  - " + _flow(entry))
                n += 1
    if n == 0:
        lines[-1] = "params: []"
    text = "\n".join(lines) + "\n"
    import yaml

    parse_descriptor(yaml.safe_load(text), f"draft of {program}")   # must load
    return text


def write_rsf_draft(program: str, out=None, force: bool = False) -> Path:
    """Draft a descriptor for a Madagascar program and write it atomically."""
    path = _out_path(program, out, force)
    return _write(path, rsf_draft_text(program, rsf_selfdoc(program)))
