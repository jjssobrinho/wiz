"""Command line entry point:  wiz info | su2wiz | wiz2su"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .dataset import Dataset, WizError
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

    args = p.parse_args(argv)
    try:
        args.func(args)
    except WizError as e:
        print(f"wiz {args.cmd}: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
