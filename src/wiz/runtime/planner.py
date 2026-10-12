"""Flow planner: rewrites the user's module list into the steps that actually run.

A rule is a function steps -> steps registered with @planner_rule; rules run in
registration order on every Flow.validate() (unless Flow(optimize=False)).
A rule may replace adjacent modules by a Fused step, which validates exactly
like its parts (each part's own checks, errors located at that part) but
executes them together, e.g. `in` + `sort` reading traces in sorted order.
"""
from __future__ import annotations

from typing import Callable

from ..dataset import WizError
from .effects import apply_effects
from .gather import StreamInfo
from .module import Module

PlannerRule = Callable[[list[Module]], list[Module]]
_RULES: list[PlannerRule] = []


def planner_rule(fn: PlannerRule) -> PlannerRule:
    """Register a planner rule (idempotent)."""
    if fn not in _RULES:
        _RULES.append(fn)
    return fn


def plan(modules: list[Module]) -> list[Module]:
    steps = list(modules)
    for rule in _RULES:
        steps = list(rule(steps))
    return steps


def tag(exc: BaseException, module: Module) -> BaseException:
    """Mark which module an error belongs to (used by Flow to locate it)."""
    if getattr(exc, "wiz_module", None) is None:
        exc.wiz_module = module
    return exc


class Fused(Module):
    """A step standing for several adjacent modules. Subclasses implement execution."""
    fused_note: str = ""   # one line for dry-run output, e.g. "in reads traces in sorted order"

    def __init__(self, *parts: Module):
        # deliberately skip Module.__init__: parts are already configured
        self.parts = list(parts)
        self.action = None
        self.values = {}
        head = parts[0]
        self.origin, self.flow, self.step = head.origin, head.flow, head.step

    @property
    def name(self) -> str:  # type: ignore[override]
        return "+".join(p.name for p in self.parts)

    @property
    def is_source(self) -> bool:  # type: ignore[override]
        return self.parts[0].is_source

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(map(repr, self.parts))})"

    def job_line(self) -> str:
        return " + ".join(p.job_line() for p in self.parts)

    def behavior(self) -> str:
        return "fused"

    @property
    def drops(self) -> list[str]:
        """Vectors removed (drop=) by any of the parts, applied to the fused output."""
        out = []
        for p in self.parts:
            out += [v for v in p.values.get("drop") or [] if v not in out]
        return out

    def check_input(self, info):
        pass  # each part checks its own input in validate()

    def validate(self, info: StreamInfo | None) -> StreamInfo:
        self.part_infos = []
        for p in self.parts:
            p.static = self.static
            try:

                p.check_input(info)
                info = apply_effects(p, info, p.validate(info))
            except WizError as e:
                raise tag(e, p)
            self.part_infos.append(info)
        return info

    def abort(self) -> None:
        for p in self.parts:
            p.abort()
