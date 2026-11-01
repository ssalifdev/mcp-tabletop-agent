"""Re-run a saved run's tool calls against a freshly built world.

    tabletop-replay runs/eval/<run_id>.json                       # check it reproduces
    tabletop-replay runs/eval/<run_id>.json --backend mujoco --viewer --delay 0.5

No model is involved: the recorded tool calls (including the harness's automatic
retries) and the human approvals are applied in order. Faults are seeded, so on
the same backend a replay must reproduce every result exactly; any difference is
reported as a divergence. On the other backend, divergences show where physics and
the symbolic model disagree. Use it to watch a failed eval episode in the viewer.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from tabletop.agent.state import RunState
from tabletop.agent.verifier import verify
from tabletop.sim.scenes import SceneSpec
from tabletop.sim.symbolic import FaultConfig
from tabletop.skills import Skills


@dataclass
class ReplayReport:
    calls: int = 0
    divergences: list[str] = field(default_factory=list)
    goal_ok: bool | None = None
    goal_failed: list[str] = field(default_factory=list)

    @property
    def reproduced(self) -> bool:
        return not self.divergences


def rebuild(state: RunState, backend: str | None = None, viewer: bool = False) -> Skills:
    meta = state.meta
    if "scene" not in meta:
        raise ValueError("this run has no scene metadata; record runs with tabletop-eval or tabletop-agent")
    spec = SceneSpec.model_validate(meta["scene"])
    faults = FaultConfig.model_validate(meta.get("faults", {}))
    kind = backend or meta.get("backend", "symbolic")
    if kind == "mujoco":
        from tabletop.sim.mujoco_backend import MujocoBackend

        return Skills(MujocoBackend(spec, faults, viewer=viewer))
    from tabletop.sim.symbolic import SymbolicBackend

    return Skills(SymbolicBackend(spec, faults))


def replay(state: RunState, skills: Skills, delay: float = 0.0, echo: bool = False) -> ReplayReport:
    report = ReplayReport()
    for ev in state.events:
        d = ev.data
        if ev.kind == "approval" and d.get("request") == "zone_action" and d.get("approved"):
            skills.approvals.grant(d["zone"], d["action"])
        if ev.kind != "tool_call":
            continue
        report.calls += 1
        result = skills.call(d["name"], d.get("args", {}))
        recorded = (bool(d.get("ok")), d.get("error_code"))
        got = (result.ok, result.error_code.value if result.error_code else None)
        if echo:
            print(f"  {'ok ' if result.ok else 'ERR'} {d['name']}({d.get('args', {})}) {result.message}")
        if got != recorded:
            report.divergences.append(
                f"call {report.calls} {d['name']}({d.get('args', {})}): recorded {recorded}, replayed {got}"
            )
        if delay:
            time.sleep(delay)
    if state.plan is not None:
        verdict = verify(skills.backend.observe(), state.plan.goal)
        report.goal_ok, report.goal_failed = verdict.ok, verdict.failed
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="saved RunState JSON")
    p.add_argument("--backend", choices=["symbolic", "mujoco"], help="default: the backend the run used")
    p.add_argument("--viewer", action="store_true", help="watch it in the MuJoCo viewer")
    p.add_argument("--delay", type=float, default=0.0, help="pause between calls (seconds)")
    ns = p.parse_args(argv)

    state = RunState.load(ns.run)
    print(f"replaying {state.run_id}: {state.instruction!r} (recorded status: {state.status})")
    skills = rebuild(state, ns.backend, ns.viewer)
    report = replay(state, skills, ns.delay, echo=True)
    print(f"\n{report.calls} calls, {len(report.divergences)} divergence(s)")
    for d in report.divergences:
        print(f"  - {d}")
    if report.goal_ok is not None:
        print(f"plan goal {'holds' if report.goal_ok else 'does NOT hold: ' + '; '.join(report.goal_failed)}")
    if ns.viewer:
        input("press Enter to close the viewer")
    return 0 if report.reproduced else 1


if __name__ == "__main__":
    sys.exit(main())
