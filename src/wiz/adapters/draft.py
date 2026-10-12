"""`wiz adapter draft-su PROGRAM`: a first descriptor drafted from an SU self-doc.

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
    order = ["name", "type", "kind", "units", "default", "help"]
    parts = [f"{k}: {json.dumps(entry[k])}" for k in order if k in entry]
    return "{" + ", ".join(parts) + "}"


def write_draft(program: str, out=None, force: bool = False) -> Path:
    """Draft a descriptor for an SU program and write it atomically."""
    path = Path(out) if out is not None else Path(f"{program}.yaml")
    if path.exists() and not force:
        raise WizError(f"{path} already exists (use --force to replace it)")
    doc, source = selfdoc(program)
    text = draft_text(program, doc, source)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path
