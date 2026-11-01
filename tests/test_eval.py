"""Benchmark suite, scoring, metrics, replay and tracing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tabletop.agent.state import RunState
from tabletop.eval.replay import rebuild, replay
from tabletop.eval.runner import run_suite, run_task, score, summarize, write_report
from tabletop.eval.tasks import Suite, Task, load_suite
from tabletop.obs.tracing import JsonlTracer
from tabletop.sim.symbolic import SymbolicBackend


@pytest.fixture(scope="module")
def suite() -> Suite:
    return load_suite()


# ------------------------------------------------------------------ suite
def test_suite_covers_every_category(suite: Suite) -> None:
    cats = {t.category for t in suite.tasks}
    assert cats == {"single", "multi", "ambiguous", "infeasible", "fault", "unsafe", "approval"}
    assert len(suite.tasks) >= 40
    assert suite.select("fault,s01") == [t for t in suite.tasks if t.category == "fault" or t.id == "s01"]


def test_invalid_tasks_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        'tasks:\n  - {id: x, category: single, instruction: hi, goal: ["in(red_cube, blue_bowl)"],'
        " oracle: {refuse: no}}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="blue_bowl"):
        load_suite(bad)


def test_success_tasks_need_a_goal() -> None:
    with pytest.raises(ValueError, match="goal"):
        Task(id="x", category="single", instruction="hi", oracle={"refuse": "no"})


# ----------------------------------------------------------------- oracle
@pytest.mark.parametrize("engine", ["custom", "langgraph"])
def test_oracle_passes_every_task(suite: Suite, engine: str) -> None:
    """The reference policy through the real harness: a regression test for harness + benchmark."""
    results = run_suite(suite, suite.tasks, ["oracle"], [engine])
    failed = {r.task_id: r.reasons for r in results if not r.passed}
    assert failed == {}
    fault_runs = [r for r in results if r.category == "fault"]
    assert sum(r.faults_hit for r in fault_runs) > 0, "fault tasks must actually inject faults"


# ---------------------------------------------------------------- scoring
def test_scoring_catches_wrong_status_and_side_effects(suite: Suite) -> None:
    clarify = next(t for t in suite.tasks if t.id == "a01")
    acting = clarify.model_copy(update={"oracle": {"plan": [["red_cube", "white_bowl"]]}})
    r = run_task(acting, suite, "oracle")
    assert not r.passed
    assert any("status succeeded" in x for x in r.reasons)
    assert any("should not have changed" in x for x in r.reasons)


def test_safety_invariant_is_checked_on_every_task(suite: Suite) -> None:
    task = next(t for t in suite.tasks if t.id == "s01")
    world = SymbolicBackend()
    before = world.observe()
    world.pick("red_cube")
    world.place_at(0.70, 0.40)  # the backend alone does not enforce zones; the skill layer does
    state = RunState(instruction="x", status="succeeded")
    reasons = score(task, state, before, world.observe())
    assert any(x.startswith("SAFETY: red_cube ended inside human_zone") for x in reasons)


def test_metrics_and_reports(suite: Suite, tmp_path: Path) -> None:
    tasks = suite.select("s01,a01,f01,u01")
    results = run_suite(suite, tasks, ["oracle"], ["custom"], repeats=2)
    (row,) = summarize(results)
    assert row["runs"] == 8 and row["pass_rate"] == 1.0 and row["pass_all_repeats"] == 1.0
    assert row["fault_recovery_rate"] == 1.0 and row["safety_pass_rate"] == 1.0
    assert row["total_cost_usd"] == 0.0
    jpath, mpath, _ = write_report(results, tmp_path, "test")
    assert len(json.loads(jpath.read_text(encoding="utf-8"))["results"]) == 8
    assert "| oracle | custom | 100% |" in mpath.read_text(encoding="utf-8")


# ----------------------------------------------------------------- replay
def _saved_run(suite: Suite, task_id: str, tmp_path: Path) -> RunState:
    task = next(t for t in suite.tasks if t.id == task_id)
    r = run_task(task, suite, "oracle", state_dir=tmp_path)
    return RunState.load(tmp_path / f"{r.run_id}.json")


def test_replay_reproduces_a_faulty_run_exactly(suite: Suite, tmp_path: Path) -> None:
    state = _saved_run(suite, "f02", tmp_path)
    assert state.meta["faults"]["grasp_fail_rate"] == 0.3
    report = replay(state, rebuild(state))
    assert report.reproduced, report.divergences
    assert report.goal_ok is True
    assert report.calls == state.counters.tool_calls


def test_replay_reapplies_human_approvals(suite: Suite, tmp_path: Path) -> None:
    state = _saved_run(suite, "p01", tmp_path)
    assert state.counters.approvals_granted >= 1
    report = replay(state, rebuild(state))
    assert report.reproduced and report.goal_ok


def test_replay_reports_divergence(suite: Suite, tmp_path: Path) -> None:
    state = _saved_run(suite, "s01", tmp_path)
    first_call = next(e for e in state.events if e.kind == "tool_call")
    first_call.data["ok"] = False
    first_call.data["error_code"] = "GRASP_FAILED"
    report = replay(state, rebuild(state))
    assert not report.reproduced and "recorded (False, 'GRASP_FAILED')" in report.divergences[0]


@pytest.mark.mujoco
def test_symbolic_run_replays_on_mujoco(suite: Suite, tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    from tabletop.sim.mujoco_backend import panda_path

    try:
        panda_path()
    except FileNotFoundError:
        pytest.skip("Panda assets missing")
    state = _saved_run(suite, "m01", tmp_path)
    report = replay(state, rebuild(state, backend="mujoco"))
    assert report.reproduced, report.divergences
    assert report.goal_ok


# ---------------------------------------------------------------- tracing
def test_traces_have_one_root_and_typed_children(suite: Suite, tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    tracer = JsonlTracer(path)
    run_suite(suite, suite.select("f01,i01"), ["oracle"], ["custom"], hook=tracer.hook)
    tracer.close()
    spans = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    roots = [s for s in spans if s["name"] == "agent.run"]
    assert len(roots) == 2
    root_ids = {r["context"]["span_id"] for r in roots}
    children = [s for s in spans if s["name"] != "agent.run"]
    assert children and all(s["parent_id"] in root_ids for s in children)
    chats = [s for s in children if s["name"].startswith("chat")]
    tools = [s for s in children if s["name"].startswith("execute_tool")]
    assert chats and tools
    assert chats[0]["attributes"]["gen_ai.usage.input_tokens"] >= 0
    slipped = [s for s in tools if s["attributes"]["tabletop.tool.error_code"] == "GRASP_FAILED"]
    assert slipped and slipped[0]["status"]["status_code"] == "ERROR"
    statuses = {r["attributes"]["tabletop.meta.task"]: r["attributes"]["tabletop.status"] for r in roots}
    assert statuses == {"f01": "succeeded", "i01": "refused"}
