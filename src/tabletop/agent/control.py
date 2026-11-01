"""The decisions of one run, shared by both control loops.

The hand-written loop (loop.py) and the LangGraph graph (graph.py) are two ways
of wiring the same steps together; neither contains harness logic of its own.
That keeps the comparison between them fair: same planner, executor, verifier,
recovery, approvals and guardrails, only the orchestration differs.

Every step returns one of:
  None    keep going
  str     a failure that should trigger a re-plan (the reason)
  Finish  the run is over
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from tabletop.agent.approval import ApprovalRequest
from tabletop.agent.executor import run_step
from tabletop.agent.guardrails import BudgetExceeded, Cancelled, GuardrailTripped
from tabletop.agent.llm import LLMError
from tabletop.agent.planner import PlanOutcome, make_plan
from tabletop.agent.router import route
from tabletop.agent.runtime import Runtime
from tabletop.agent.state import Plan, RunState, RunStatus
from tabletop.agent.verifier import verify

# Exceptions that end a run cleanly. Anything else (e.g. KeyboardInterrupt) propagates,
# leaving the last saved state on disk for resume.
STOPPING = (BudgetExceeded, GuardrailTripped, Cancelled, LLMError)


@dataclass(frozen=True)
class Finish:
    status: RunStatus
    outcome: str


class Control:
    def __init__(self, rt: Runtime, save: Callable[[RunState], None]) -> None:
        self.rt = rt
        self.save = save

    @property
    def state(self) -> RunState:
        return self.rt.state

    # ------------------------------------------------------------- steps
    def fast_path(self) -> Finish | None:
        skill = route(self.state.instruction)
        if skill is None:
            return None
        self.state.route = "fast_path"
        result = self.rt.call_skill(skill, {})
        return Finish("succeeded" if result.ok else "failed", result.message)

    def plan(self) -> Finish | None:
        """Make the first plan, unless resuming a run that already has one."""
        if self.state.plan is not None:
            return None
        return self._install(make_plan(self.rt, self.rt.observe()))

    def next(self) -> Literal["step", "goal"]:
        assert self.state.plan is not None
        return "step" if self.state.plan.next_step() is not None else "goal"

    def step(self) -> Finish | str | None:
        plan = self.state.plan
        assert plan is not None
        step = plan.next_step()
        assert step is not None
        step.status = "running"
        result, note = run_step(self.rt, plan, step)
        step.note = note
        if result == "done":
            step.status = "done"
            self.save(self.state)
            return None
        step.status = "failed"
        if result == "escalated":
            return Finish("escalated", note)
        return f"step '{step.description}' failed after {step.attempts} attempts: {note}"

    def goal(self) -> Finish | str:
        assert self.state.plan is not None
        verdict = verify(self.rt.observe(), self.state.plan.goal)
        self.rt.log("goal_verified", ok=verdict.ok, failed=verdict.failed)
        if not verdict.ok:
            return f"all steps ran but the goal is not met ({verdict.describe()})"
        disagreement = self._camera_disagrees(self.state.plan.goal)
        if disagreement is None:
            return Finish("succeeded", "goal verified in the scene")
        if self.rt.config.vision == "escalate":
            return Finish(
                "escalated", f"the scene state says the goal holds but the camera disagrees: {disagreement}"
            )
        return Finish("succeeded", f"goal verified in the scene; camera check disagreed: {disagreement}")

    def _camera_disagrees(self, goals: list[str]) -> str | None:
        """Ask the vision model whether a camera frame agrees with the verified state.

        Returns the disagreement, or None if it agrees or no check ran. A failing vision
        call is logged and ignored: the camera can only add doubt, never block success.
        """
        rt = self.rt
        if rt.config.vision == "off" or rt.vision is None:
            return None
        render = getattr(rt.skills.backend, "render", None)
        if render is None:
            rt.log("vision_check", skipped="this backend has no camera")
            return None
        rt.check_budget()
        before = (rt.vision.usage.input_tokens, rt.vision.usage.output_tokens)
        try:
            png: bytes = render()
            v = rt.vision.check(png, rt.observe(), goals)
        except Exception as e:
            rt.log("vision_check", error=f"{type(e).__name__}: {e}")
            return None
        c = rt.state.counters
        c.vision_checks += 1
        c.input_tokens += rt.vision.usage.input_tokens - before[0]
        c.output_tokens += rt.vision.usage.output_tokens - before[1]
        image = None
        if rt.frames_dir is not None:
            rt.frames_dir.mkdir(parents=True, exist_ok=True)
            path = rt.frames_dir / f"{rt.state.run_id}_check{c.vision_checks}.png"
            path.write_bytes(png)
            image = str(path)
        rt.log(
            "vision_check", consistent=v.consistent, issues=v.issues, description=v.description, image=image
        )
        return None if v.consistent else ("; ".join(v.issues) or v.description)

    def replan(self, why: str) -> Finish | None:
        state = self.state
        if state.counters.replans >= self.rt.config.max_replans:
            return Finish("escalated", f"{why}; no re-plans left, a human needs to take over")
        state.counters.replans += 1
        assert state.plan is not None
        done = [s.description for s in state.plan.steps if s.status == "done"]
        self.rt.log("replan", reason=why, replan=state.counters.replans)
        context = f"Completed steps: {done or 'none'}.\nProblem: {why}"
        return self._install(
            make_plan(self.rt, self.rt.observe(), context=context, version=state.plan.version + 1)
        )

    # ------------------------------------------------------- ending a run
    def stop_on(self, exc: BaseException) -> Finish:
        if isinstance(exc, BudgetExceeded):
            return Finish("budget_exceeded", str(exc))
        if isinstance(exc, GuardrailTripped):
            return Finish("failed", f"guardrail: {exc}")
        if isinstance(exc, Cancelled):
            # Deterministic safe stop: no model involved, bypasses the budget checks.
            home = self.rt.skills.call("go_home")
            self.rt.log(
                "tool_call",
                name="go_home",
                args={},
                ok=home.ok,
                error_code=home.error_code,
                message=home.message,
                latency_s=0.0,
                reason="cancel",
            )
            return Finish("cancelled", f"{exc}; arm sent home")
        return Finish("failed", f"model error: {exc}")

    def finish(self, f: Finish) -> RunState:
        self.state.finish(f.status, f.outcome)
        if self.rt.on_event is not None:
            self.rt.on_event(self.state, self.state.events[-1])
        self.save(self.state)
        return self.state

    # ----------------------------------------------------------- internals
    def _plan_needs_approval(self, plan: Plan) -> str | None:
        g = self.rt.config.guardrails
        if g.require_plan_approval:
            return "supervised mode: every plan is approved by a human"
        if plan.confidence < g.min_plan_confidence:
            return f"the planner is only {plan.confidence:.0%} confident in this plan"
        return None

    def _install(self, outcome: PlanOutcome) -> Finish | None:
        """Install a new plan (through the approval gate), or end the run."""
        state = self.state
        if outcome.kind == "ask":
            state.question = outcome.text
            return Finish("needs_clarification", outcome.text)
        if outcome.kind == "refuse":
            return Finish("refused", outcome.text)
        if outcome.kind == "failed" or outcome.plan is None:
            return Finish("failed", outcome.text)

        plan = outcome.plan
        why = self._plan_needs_approval(plan)
        state.plan = plan
        if why is not None:
            state.counters.approvals_requested += 1
            decision = self.rt.approver.request(
                ApprovalRequest(
                    kind="plan",
                    reason=why,
                    instruction=state.instruction,
                    plan=[s.description for s in plan.steps],
                )
            )
            self.rt.log("approval", request="plan", reason=why, **decision.model_dump())
            if not decision.approved:
                return Finish("declined", f"a human declined the plan ({decision.note})")
            state.counters.approvals_granted += 1
        self.save(state)
        return None
