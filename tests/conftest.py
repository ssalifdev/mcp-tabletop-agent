from __future__ import annotations

from collections.abc import Callable

import pytest

from tabletop.sim.scenes import ObjectSpec, SceneSpec
from tabletop.sim.symbolic import FaultConfig, SymbolicBackend
from tabletop.skills import Skills


@pytest.fixture
def backend() -> SymbolicBackend:
    return SymbolicBackend()


@pytest.fixture
def skills(backend: SymbolicBackend) -> Skills:
    return Skills(backend)


@pytest.fixture
def spec_with() -> Callable[..., SceneSpec]:
    """Build a SceneSpec from compact (kind, color, x, y[, size]) tuples."""

    def _make(*objs: tuple[object, ...]) -> SceneSpec:
        specs = []
        for o in objs:
            kind, color, x, y, *rest = o
            size = rest[0] if rest else "medium"
            specs.append(ObjectSpec(kind=kind, color=color, x=x, y=y, size=size))  # type: ignore[arg-type]
        return SceneSpec(objects=specs)

    return _make


def make_backend(spec: SceneSpec, **faults: object) -> SymbolicBackend:
    return SymbolicBackend(spec, FaultConfig(**faults))  # type: ignore[arg-type]
