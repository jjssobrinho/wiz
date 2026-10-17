"""Command line entry point:  wiz info | upgrade | su2wiz | wiz2su | run | attr | list | modules |
expire | clean | adapter | lsp"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import os
import shutil
import sys

import textwrap
import warnings
from pathlib import Path

import numpy as np

from .dataset import Dataset, WizError, upgrade
from .expiry import delete_dataset, disk_usage, expires, find_expired, set_expiry
from .runtime import JobError, get_module, list_modules, load_modules, module_source
from .su import su2wiz, wiz2su


def _info(args) -> None:
    ds = Dataset.open(args.dataset)
    t0 = "per-trace (delrt)" if ds.t0 is None else f"{ds.t0:g} ms"
    print(f"{ds.path}")
    print(f"  traces    {ds.ntr}")
    print(f"  samples   {ds.nt}   dt {ds.dt:g} ms   t0 {t0}   "
          f"length {(ds.nt - 1) * ds.dt:g} ms")
    print(f"  sorted_by {ds.sorted_by}")
    fmt = ds.format + ("  (read-only; run `wiz upgrade` to migrate)" if ds.format == "0.1" else "")
    print(f"  format    {fmt}")
    when = expires(ds.meta)
    if when is not None:
        print(f"  expires   {_when(when)}")
    vecs = ds.vectors()
    print(f"  vectors ({len(vecs)}):")
    vw = max(len(n) for n in vecs)
    for name, spec in vecs.items():
        line = f"    {name:<{vw}}  {spec['type']}"
        if args.vector_stats:
            st = ds.vector_stats(name)
            line += ("  -" if st["min"] is None else
                     f"  min {st['min']:g}  max {st['max']:g}  rms {st['rms']:g}")
        print(line)
    attrs = ds.attributes(hidden=args.all)
    print(f"  attributes ({len(attrs)}):")
    w = max((len(n) for n in attrs), default=4)
    for name, spec in attrs.items():
        col = ds.header(name)
        rng = f"{np.min(col):g} .. {np.max(col):g}" if ds.ntr else "-"
        units = spec.get("units", "")
        print(f"    {name:<{w}}  {spec['type']}  {units:<3}  {rng}")


def _when(when: _dt.datetime) -> str:
    """An expiry time and how far away it is, in days."""
    days = (when - _dt.datetime.now()).total_seconds() / 86400
    rel = f"in {days:.1f} days" if days >= 0 else f"expired {-days:.1f} days ago"
    return f"{when.isoformat(sep=' ')}  ({rel})"


def _size(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.0f} {unit}" if unit == "B" else f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def _expire(args) -> None:
    if (args.days is None) == (not args.never):
        raise WizError("give either --days N or --never")
    when = set_expiry(args.dataset, None if args.never else args.days)
    print(f"{args.dataset}: " + ("never expires" if when is None else f"expires {_when(when)}"))


def _clean(args) -> None:
    found = find_expired(args.dirs)
    if not found:
        print("no expired datasets")
        return
    total = 0
    for path, when in found:
        size = disk_usage(path)
        total += size
        if args.delete:
            delete_dataset(path)
        print(f"{'deleted ' if args.delete else ''}{path}  {_size(size)}  "
              f"expired {when.isoformat(sep=' ')}")
    if args.delete:
        print(f"{len(found)} dataset(s) deleted, {_size(total)} freed")
    else:
        print(f"{len(found)} expired dataset(s), {_size(total)}; run with --delete to "
              f"remove them")


def _upgrade(args) -> None:
    if upgrade(args.dataset):
        print(f"{args.dataset}: upgraded to format {Dataset.open(args.dataset).format}")
    else:
        print(f"{args.dataset}: already format {Dataset.open(args.dataset).format}")


def _attr_list(attrs: dict, prev: dict | None) -> list[str]:
    items = []
    for name, spec in attrs.items():
        if spec.get("hidden"):
            continue
        mark = "+" if prev is not None and name not in prev else ""
        items.append(f"{mark}{name}({spec['type']})")
    if prev is not None:
        items += [f"-{name}" for name, spec in prev.items()
                  if name not in attrs and not spec.get("hidden")]
    return items


def _vector_list(vecs: dict, prev: dict | None) -> str:
    items = [("+" if prev is not None and v not in prev else "") + v for v in vecs]
    if prev is not None:
        items += [f"-{v}" for v in prev if v not in vecs]
    return " ".join(items)


def _dry_run(path: str, flow) -> None:
    infos = flow.validate()
    print(f"{path}: {len(flow.modules)} steps, valid")
    for w in flow.warnings:
        print(f"warning: {w}")

    rows = []  # (module, info after it, fused step it ends) in the user's order
    for step, info in zip(flow.steps, infos):
        parts = getattr(step, "parts", None)
        if parts:
            rows += [(p, pi, None) for p, pi in zip(parts, step.part_infos)]
            rows[-1] = (rows[-1][0], rows[-1][1], step)
        else:
            rows.append((step, info, None))
    prev = prev_vecs = None
    fused_parts = {id(p) for step in flow.steps for p in getattr(step, "parts", ())}
    for m, info, fused in rows:
        line = f"  (line {m.origin.line})" if m.origin else ""
        behavior = "fused" if id(m) in fused_parts and not m.is_source else m.behavior_label()
        first, *rows = m.job_line().split("\n")
        print(f"\n[{m.step + 1}] {first}  — {behavior}{line}")
        for row in rows:                      # table rows, one per line
            print(f"    {row}")
        if fused is not None:
            print(f"    fused: {fused.name} runs as one step; {fused.fused_note}")
        t0 = "per-trace" if info.t0 is None else f"{info.t0:g} ms"
        sort = ",".join(info.sort_keys) if info.sort_keys else "unknown"
        print(f"    nt {info.nt}  dt {info.dt:g} ms  t0 {t0}  sort {sort}  "
              f"grouped {'yes' if info.grouped else 'no'}")
        print(f"    vectors: {_vector_list(info.vectors, prev_vecs)}")
        prev_vecs = info.vectors
        items = _attr_list(info.attributes, prev)
        body = textwrap.fill(" ".join(items), width=88, initial_indent="      ",
                             subsequent_indent="      ", break_on_hyphens=False)
        visible = [n for n, spec in info.attributes.items() if not spec.get("hidden")]
        print(f"    attributes ({len(visible)}):")
        print(body)
        prev = info.attributes


def _run(args) -> None:
    from .job import load_job

    flow = load_job(args.job)
    if args.dry_run:
        _dry_run(args.job, flow)
        return
    job = Path(args.job)
    header = f"job: {job.resolve()}\n" + textwrap.indent(job.read_text(), "  | ")
    flow.run(log_path=job.with_suffix(".log"), log_header=header)


def module_reference(classes) -> str:
    """Markdown reference for module classes, generated from their descriptors."""
    from .runtime.module import format_value

    def cell(text: str) -> str:
        return text.replace("|", "\\|")

    from .runtime.module import COMMON_PARAMS

    out = ["Every module also accepts:", "",
           "| parameter | type | description |", "|-----------|------|-------------|"]
    for prm in COMMON_PARAMS:
        out.append(f"| `{prm.name}` | {prm.type} | {cell(prm.help)} |")
    out.append("")
    for cls in classes:
        d = cls.describe()
        dep = " (param-dependent)" if d["behavior_param_dependent"] else ""
        facts = ["source" if d["is_source"] else f"trace behavior `{d['trace_behavior']}`{dep}"]
        if d["actions"]:
            facts.append("actions " + ", ".join(f"`{a}`" for a in d["actions"]))
        if d["requires_gathers"]:
            facts.append("requires gathers")
        out += [f"### `{d['name']}`", "", f"{d['help']} ({'; '.join(facts)})", ""]
        if d["actions"]:
            out += [f"* `{d['name']} {a}`: {d['action_help'][a]}" for a in d["actions"]]
            out.append("")
        out += ["| parameter | type | default | description |",
                "|-----------|------|---------|-------------|"]
        for prm in d["params"]:
            if prm["common"]:
                continue
            name = f"`{prm['name']}`" + (" **required**" if prm["required"] else "")
            default = "" if prm["default"] is None else f"`{format_value(prm['default'])}`"
            desc = prm["help"]
            if prm["choices"]:
                desc += " (one of " + ", ".join(f"`{c}`" for c in prm["choices"]) + ")"
            if prm["multiple"]:
                desc += " (repeatable)"
            if prm["table"]:
                desc += f" (table `{prm['table']}`: one row per line)"
            if prm["allow_none"]:
                desc += " (`none` allowed)"
            if prm["suffix"]:
                desc += " (items may be `NAME:suffix`)"
            if prm["actions"]:
                desc += " [" + ", ".join(prm["actions"]) + "]"
            out.append(f"| {name} | {prm['type']} | {default} | {cell(desc)} |")
        out.append("")
        if d["examples"]:
            out += ["```", *d["examples"], "```", ""]
    return "\n".join(out).rstrip("\n") + "\n"


def module_descriptors(classes) -> dict:
    """The `wiz modules --json` document (docs/descriptor.schema.json)."""
    from . import __version__

    return {"wiz_version": __version__, "modules": [c.describe() for c in classes]}


def _modules(args) -> None:
    load_modules()

    if args.markdown:
        print(module_reference(list_modules()), end="")
        return
    if args.json:
        print(json.dumps(module_descriptors(list_modules()), indent=2))
        return
    if args.name:
        print(json.dumps(get_module(args.name).describe(), indent=2))
        return
    classes = list_modules()
    if not classes:
        print("no modules registered")
    else:
        width = shutil.get_terminal_size().columns if sys.stdout.isatty() else None
        print(module_table(classes, width), end="")
    if args.all:
        print(unavailable_table(), end="")


def unavailable_table() -> str:
    """The `wiz modules --all` section listing adapters that are not registered."""
    from .adapters import UNAVAILABLE

    if not UNAVAILABLE:
        return "\nunavailable adapters: none\n"
    rows = [(u.name, u.package or "invalid", u.reason) for u in
            sorted(UNAVAILABLE.values(), key=lambda u: u.name)]
    w = [max(len(r[i]) for r in rows) for i in range(2)]
    out = ["", "unavailable adapters:"]
    out += [f"{r[0]:<{w[0]}}  {r[1]:<{w[1]}}  {r[2]}" for r in rows]
    return "\n".join(out) + "\n"


def module_table(classes, width: int | None = None) -> str:
    """The `wiz modules` listing: name, source, behavior, actions and help.

    width None (output is not a terminal): one line per module, help last, so
    the output greps well. Otherwise each module's help goes on the lines below
    it, wrapped to width and indented to the third column (behavior), and
    param-dependent behaviors are marked with '*' and a footnote.
    """
    wrap = width is not None
    rows = []
    for c in classes:
        behavior = c.trace_behavior
        if c.behavior_is_param_dependent():
            behavior += "*" if wrap else " (param-dependent)"
        rows.append((c.name, module_source(c), behavior, "|".join(c.actions),
                     c.describe()["help"]))
    w = [max(len(r[i]) for r in rows) for i in range(4)]
    out = []
    if not wrap:
        for r in rows:
            out.append("  ".join(f"{c:<{w[i]}}" for i, c in enumerate(r[:4]))
                       + f"  {r[4]}".rstrip())
        return "\n".join(out) + "\n"
    indent = w[0] + 2 + w[1] + 2
    line_width = max(width, indent + 40)        # very narrow terminals: let lines run over
    for r in rows:
        out.append("  ".join(f"{c:<{w[i]}}" for i, c in enumerate(r[:4])).rstrip())
        out += textwrap.wrap(r[4], line_width, initial_indent=" " * indent,
                             subsequent_indent=" " * indent, break_on_hyphens=False)
    if any(r[2].endswith("*") for r in rows):
        out += ["", "* behavior depends on parameters (see: wiz modules NAME)"]
    return "\n".join(out) + "\n"


def _adapter_draft_su(args) -> None:
    from .adapters.draft import write_draft

    path = write_draft(args.program, args.output, force=args.force)
    print(f"{path}: draft descriptor for {args.program} (review: true). Check it against "
          f"the self-doc and the source, then remove `review: true`; see docs/ADAPTERS.md.")


def _adapter_draft_rsf(args) -> None:
    from .adapters.draft import write_rsf_draft

    path = write_rsf_draft(args.program, args.output, force=args.force)
    print(f"{path}: draft descriptor for {args.program} (review: true). Confirm the units "
          f"and axis2 against the self-doc and the source, then remove `review: true`; "
          f"see docs/ADAPTERS.md.")


def _lsp(args) -> None:
    try:
        from .lsp.server import main as serve
    except ImportError as e:
        # the lsp extra is only pygls; install it into the Python that runs this wiz
        raise WizError(f"the language server needs pygls ({e}); install it into this "
                       f"Python environment with: {sys.executable} -m pip install "
                       f"'pygls>=2.1,<3'") from None
    if args.check:
        from importlib.metadata import version

        from . import __version__
        print(f"wiz lsp: ok (wiz {__version__}, pygls {version('pygls')}, "
              f"python {sys.executable})")
        here = Path(sys.executable).parent / "wiz"
        on_path = shutil.which("wiz")
        if not here.exists():
            print(f"editors: start the server with {sys.executable} -m wiz.cli lsp")
        elif on_path and Path(on_path).resolve() == here.resolve():
            print(f"editors: the default command `wiz lsp` works (wiz on PATH is {on_path})")
        else:
            what = f"is {on_path}, another install" if on_path else "is not found"
            print(f"editors: `wiz` on PATH {what}; set the server command to the full "
                  f"path: {here} lsp")
        return
    serve()


def _key_values(params, repeatable=()) -> dict:
    """Parse key=value command-line arguments (values arrive already unquoted)."""
    values: dict = {}
    for item in params:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise WizError(f"expected key=value, got {item!r}")
        if key in repeatable:
            values.setdefault(key, []).append(value)
        elif key in values:
            raise WizError(f"parameter {key!r} given twice")
        else:
            values[key] = value
    return values


def _attr(args) -> None:
    from .modules.attributes import Attributes

    values = _key_values(args.params)
    module = Attributes(args.action, **values)
    module.apply_in_place(Dataset.open(args.dataset, "r+"))
    print(f"{args.dataset}: {module.job_line()}")


def _list(args) -> None:
    from .modules.listing import list_dataset

    list_dataset(args.dataset, **_key_values(args.params, repeatable=("select",)))


def _stats(args) -> None:
    from .modules.stats import stats_dataset

    stats_dataset(args.dataset, **_key_values(args.params, repeatable=("select",)))


def _print_job_error(e: JobError) -> None:
    print(str(e), file=sys.stderr)
    try:
        src = Path(e.path).read_text().splitlines()[e.line - 1]
    except (OSError, IndexError):
        return
    lead = src[:e.col - 1]
    print(f"    {src.expandtabs(1)}", file=sys.stderr)
    print(f"    {' ' * len(lead.expandtabs(1))}^", file=sys.stderr)


class _StderrHandler(logging.StreamHandler):
    """Writes to whatever sys.stderr is at the time of each message."""

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, value):
        pass


def _plugin_warnings_to_stderr() -> None:
    """Show plugin load failures as 'wiz: warning: ...' (once per process)."""
    log = logging.getLogger("wiz.plugins")
    if not log.handlers:
        h = _StderrHandler()
        h.setFormatter(logging.Formatter("wiz: warning: %(message)s"))
        log.addHandler(h)
        log.propagate = False


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wiz", description="wiz seismic data tools")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="describe a wiz dataset")
    s.add_argument("dataset")
    s.add_argument("--all", action="store_true", help="include hidden attributes")
    s.add_argument("--vector-stats", action="store_true",
                   help="min/max/rms of each vector (reads all samples, in chunks)")
    s.set_defaults(func=_info)

    s = sub.add_parser("upgrade", help="migrate a format 0.1 dataset to the current format")
    s.add_argument("dataset")
    s.set_defaults(func=_upgrade)

    s = sub.add_parser("su2wiz", help="convert SU to wiz")
    s.add_argument("su")
    s.add_argument("wiz")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--keep-all", action="store_true",
                   help="store every SU header field, even all-zero ones")
    s.add_argument("--vector", default="TRACE", help="vector name for the samples (TRACE)")
    s.set_defaults(func=lambda a: su2wiz(a.su, a.wiz, overwrite=a.overwrite,
                                         keep_all=a.keep_all, vector=a.vector))

    s = sub.add_parser("wiz2su", help="convert wiz to SU")
    s.add_argument("wiz")
    s.add_argument("su")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--big-endian", action="store_true", help="write XDR/big-endian SU")
    s.add_argument("--vector", default="TRACE", help="vector to export (TRACE)")
    s.set_defaults(func=lambda a: wiz2su(a.wiz, a.su, overwrite=a.overwrite,
                                         endian=">" if a.big_endian else "<",
                                         vector=a.vector))

    s = sub.add_parser("run", help="validate and run a job file")
    s.add_argument("job")
    s.add_argument("--dry-run", action="store_true",
                   help="validate only; print each step and the stream after it")
    s.set_defaults(func=_run)

    s = sub.add_parser("attr", help="add, delete or rename attributes in place",
                       description="Edit a dataset's attributes without rewriting traces. "
                                   "Parameters are those of the attributes module "
                                   "(see: wiz modules attributes).")
    s.add_argument("action", choices=("add", "delete", "rename"))
    s.add_argument("dataset")
    s.add_argument("params", nargs="*", metavar="key=value")
    s.set_defaults(func=_attr)

    s = sub.add_parser("stats", help="sample statistics of a vector (as sfattr)",
                       description="Statistics of a vector of a wiz dataset or SU file, "
                                   "after Madagascar's sfattr: over the whole dataset "
                                   "(per=all) or per gather (per=gather). Parameters are "
                                   "those of the stats module plus select= (see: wiz "
                                   "modules stats).")
    s.add_argument("dataset")
    s.add_argument("params", nargs="*", metavar="key=value")
    s.set_defaults(func=_stats)

    s = sub.add_parser("list", help="print header values (reads no traces)",
                       description="Print attribute values of a wiz dataset or SU file. "
                                   "Parameters are those of the list module plus "
                                   "select= (see: wiz modules list).")
    s.add_argument("dataset")
    s.add_argument("params", nargs="*", metavar="key=value")
    s.set_defaults(func=_list)

    s = sub.add_parser("modules", help="list modules, or describe one")
    s.add_argument("name", nargs="?")
    s.add_argument("--markdown", action="store_true",
                   help="print a Markdown reference of all modules")
    s.add_argument("--json", action="store_true",
                   help="print the descriptors of all modules as JSON "
                        "(schema: docs/descriptor.schema.json)")
    s.add_argument("--all", action="store_true",
                   help="also list adapters whose program is not installed, with the reason")

    s.set_defaults(func=_modules)

    s = sub.add_parser("expire", help="set or clear a dataset's expiry",
                       description="Tag a dataset to expire DAYS days from now, or never "
                                   "(--never). Expired datasets are deleted by "
                                   "`wiz clean --delete`; `out expire_days=N` sets the tag "
                                   "when a job writes the dataset.")
    s.add_argument("dataset")
    s.add_argument("--days", type=float, help="days from now until it expires")
    s.add_argument("--never", action="store_true", help="remove the expiry")
    s.set_defaults(func=_expire)

    s = sub.add_parser("clean", help="list or delete expired datasets",
                       description="Find the datasets at or below each DIR whose expiry "
                                   "(out expire_days=, wiz expire) has passed. Lists them "
                                   "with their size; --delete removes them. Symbolic links "
                                   "are not followed.")
    s.add_argument("dirs", nargs="+", metavar="DIR")
    s.add_argument("--delete", action="store_true", help="delete the expired datasets")
    s.set_defaults(func=_clean)

    s = sub.add_parser("adapter", help="external-program adapters (see docs/ADAPTERS.md)")
    asub = s.add_subparsers(dest="adapter_cmd", required=True)
    a = asub.add_parser("draft-su", help="draft a descriptor from an SU program's self-doc "
                                         "(marked review: true, not registered until checked)")
    a.add_argument("program")
    a.add_argument("-o", "--output", help="output file (default: PROGRAM.yaml)")
    a.add_argument("--force", action="store_true", help="replace an existing output file")
    a.set_defaults(func=_adapter_draft_su)
    a = asub.add_parser("draft-rsf", help="draft a descriptor from a Madagascar program's "
                                          "self-doc (marked review: true)")
    a.add_argument("program")
    a.add_argument("-o", "--output", help="output file (default: PROGRAM.yaml)")
    a.add_argument("--force", action="store_true", help="replace an existing output file")
    a.set_defaults(func=_adapter_draft_rsf)

    s = sub.add_parser("lsp", help="language server for job files (stdio; needs the lsp extra)")
    s.add_argument("--check", action="store_true",
                   help="check that the server can start (pygls installed), print the "
                        "command editors should use, and exit")
    s.add_argument("--stdio", action="store_true",
                   help="talk LSP over stdin/stdout (the default and only transport; "
                        "accepted because many editors pass it)")
    s.set_defaults(func=_lsp)

    args = p.parse_args(argv)

    _plugin_warnings_to_stderr()
    formatter = warnings.formatwarning
    prefix = f"{args.cmd}: "
    warnings.formatwarning = lambda msg, *a, **k: (
        f"wiz {args.cmd}: warning: {str(msg).removeprefix(prefix)}\n")
    try:
        args.func(args)
    except BrokenPipeError:
        # the reader closed stdout (e.g. `wiz list ... | head`): point stdout at
        # /dev/null so the interpreter's final flush cannot fail again, and exit
        # like a process killed by SIGPIPE (128 + 13)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
        return 141
    except JobError as e:
        _print_job_error(e)
        return 1
    except WizError as e:
        print(f"wiz {args.cmd}: error: {e}", file=sys.stderr)
        return 1
    finally:
        warnings.formatwarning = formatter
    return 0


if __name__ == "__main__":
    sys.exit(main())
