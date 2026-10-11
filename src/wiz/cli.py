"""Command line entry point:  wiz info | su2wiz | wiz2su | run | modules"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

from .dataset import Dataset, WizError
from .expr import Expr
from .runtime import JobError, get_module, list_modules
from .su import su2wiz, wiz2su


def _info(args) -> None:
    ds = Dataset.open(args.dataset)
    t0 = "per-trace (delrt)" if ds.t0 is None else f"{ds.t0:g} ms"
    print(f"{ds.path}")
    print(f"  traces    {ds.ntr}")
    print(f"  samples   {ds.nt}   dt {ds.dt:g} ms   t0 {t0}   "
          f"length {(ds.nt - 1) * ds.dt:g} ms")
    print(f"  sorted_by {ds.sorted_by}")
    attrs = ds.attributes(hidden=args.all)
    print(f"  attributes ({len(attrs)}):")
    w = max((len(n) for n in attrs), default=4)
    for name, spec in attrs.items():
        col = ds.header(name)
        rng = f"{np.min(col):g} .. {np.max(col):g}" if ds.ntr else "-"
        units = spec.get("units", "")
        print(f"    {name:<{w}}  {spec['type']}  {units:<3}  {rng}")


def _format_value(v) -> str:
    """A configured value written back in job syntax."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ",".join(map(str, v))
    text = repr(v) if isinstance(v, float) else str(v)
    if _bare_ok(text):
        return text
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _bare_ok(text: str) -> bool:
    """True if text can be written unquoted: blanks only inside balanced parentheses."""
    depth = 0
    for c in text:
        if c in '"#' or (c in " \t" and depth == 0):
            return False
        depth += (c == "(") - (c == ")")
        if depth < 0:
            return False
    return bool(text) and depth == 0 and not text.endswith("\\")


def _attr_list(attrs: dict, prev: dict | None) -> list[str]:
    items = []
    for name, spec in attrs.items():
        mark = "+" if prev is not None and name not in prev else ""
        items.append(f"{mark}{name}({spec['type']})")
    if prev is not None:
        items += [f"-{name}" for name in prev if name not in attrs]
    return items


def _dry_run(path: str, flow) -> None:
    infos = flow.validate()
    print(f"{path}: {len(flow.modules)} steps, valid")
    prev = None
    for i, (m, info) in enumerate(zip(flow.modules, infos), 1):
        params = " ".join(f"{k}={_format_value(v)}" for k, v in m.values.items()
                          if v is not None)
        line = f"  (line {m.origin.line})" if m.origin else ""
        print(f"\n[{i}] {m.label} {params}".rstrip() + line)
        t0 = "per-trace" if info.t0 is None else f"{info.t0:g} ms"
        sort = ",".join(info.sort_keys) if info.sort_keys else "unknown"
        print(f"    nt {info.nt}  dt {info.dt:g} ms  t0 {t0}  sort {sort}  "
              f"grouped {'yes' if info.grouped else 'no'}")
        items = _attr_list(info.attributes, prev)
        body = textwrap.fill(" ".join(items), width=88, initial_indent="      ",
                             subsequent_indent="      ", break_on_hyphens=False)
        print(f"    attributes ({len(info.attributes)}):")
        print(body)
        prev = info.attributes


def _run(args) -> None:
    from .job import load_job
    from . import modules  # noqa: F401  (registers the built-in modules)

    flow = load_job(args.job)
    if args.dry_run:
        _dry_run(args.job, flow)
        return
    job = Path(args.job)
    header = f"job: {job.resolve()}\n" + textwrap.indent(job.read_text(), "  | ")
    flow.run(log_path=job.with_suffix(".log"), log_header=header)


def _modules(args) -> None:
    from . import modules  # noqa: F401

    if args.name:
        print(json.dumps(get_module(args.name).describe(), indent=2))
        return
    classes = list_modules()
    if not classes:
        print("no modules registered")
        return
    rows = [(c.name, c.trace_behavior, "|".join(c.actions), c.describe()["help"])
            for c in classes]
    w = [max(len(r[i]) for r in rows) for i in range(3)]
    for r in rows:
        print(f"{r[0]:<{w[0]}}  {r[1]:<{w[1]}}  {r[2]:<{w[2]}}  {r[3]}".rstrip())


def _print_job_error(e: JobError) -> None:
    print(str(e), file=sys.stderr)
    try:
        src = Path(e.path).read_text().splitlines()[e.line - 1]
    except (OSError, IndexError):
        return
    lead = src[:e.col - 1]
    print(f"    {src.expandtabs(1)}", file=sys.stderr)
    print(f"    {' ' * len(lead.expandtabs(1))}^", file=sys.stderr)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wiz", description="wiz seismic data tools")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="describe a wiz dataset")
    s.add_argument("dataset")
    s.add_argument("--all", action="store_true", help="include hidden attributes")
    s.set_defaults(func=_info)

    s = sub.add_parser("su2wiz", help="convert SU to wiz")
    s.add_argument("su")
    s.add_argument("wiz")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--keep-all", action="store_true",
                   help="store every SU header field, even all-zero ones")
    s.set_defaults(func=lambda a: su2wiz(a.su, a.wiz, overwrite=a.overwrite,
                                         keep_all=a.keep_all))

    s = sub.add_parser("wiz2su", help="convert wiz to SU")
    s.add_argument("wiz")
    s.add_argument("su")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--big-endian", action="store_true", help="write XDR/big-endian SU")
    s.set_defaults(func=lambda a: wiz2su(a.wiz, a.su, overwrite=a.overwrite,
                                         endian=">" if a.big_endian else "<"))

    s = sub.add_parser("run", help="validate and run a job file")
    s.add_argument("job")
    s.add_argument("--dry-run", action="store_true",
                   help="validate only; print each step and the stream after it")
    s.set_defaults(func=_run)

    s = sub.add_parser("modules", help="list modules, or describe one")
    s.add_argument("name", nargs="?")
    s.set_defaults(func=_modules)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except JobError as e:
        _print_job_error(e)
        return 1
    except WizError as e:
        print(f"wiz {args.cmd}: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
