"""Checks goals against the observed scene. The agent's own claims are never trusted."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from tabletop.core.types import Scene
from tabletop.sim.predicates import PredicateError, evaluate, parse, unknown_objects


@dataclass
class Verdict:
    ok: bool
    failed: list[str] = field(default_factory=list)

    def describe(self) -> str:
        return "all goals hold" if self.ok else "not yet true: " + "; ".join(self.failed)


def verify(scene: Scene, goals: Iterable[str]) -> Verdict:
    failed: list[str] = []
    for g in goals:
        try:
            if not evaluate(scene, g):
                failed.append(g)
        except PredicateError as e:
            failed.append(f"{g} ({e})")
    return Verdict(ok=not failed, failed=failed)


def predicate_errors(scene: Scene, goals: Iterable[str]) -> list[str]:
    """Syntax and unknown-id problems, for rejecting a plan before it runs."""
    errors: list[str] = []
    for g in goals:
        try:
            missing = unknown_objects(scene, parse(g))
        except PredicateError as e:
            errors.append(str(e))
            continue
        if missing:
            errors.append(f"{g}: unknown object id(s) {', '.join(missing)}")
    return errors
