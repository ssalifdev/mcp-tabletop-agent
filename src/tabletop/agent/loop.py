"""The hand-written control loop: observe -> plan -> act -> verify -> update.

    instruction ──► fast path? ──yes──► skill call ──► done
                        │no
                        ▼
                 observe ─► plan ─► ask / refuse / declined ──► done
                                │
              ┌─────────────────▼───────────────────┐
              │ for each step: execute ─► verify    │◄── re-plan from the
              │   ok → next step                    │    current scene
              │   failed after N attempts → re-plan ┘    (bounded)
              └─────────────────┬───────────────────┘
                                ▼
                       verify overall goal ──► succeeded / failed

All decisions live in control.py; this file only wires them together (graph.py
wires the same steps as a LangGraph graph). State is saved after every step so
a run can be resumed.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from tabletop.agent.approval import Approver
from tabletop.agent.control import STOPPING, Control, Finish
from tabletop.agent.llm import LLMClient
from tabletop.agent.runtime import AgentConfig, EventHook, Runtime
from tabletop.agent.state import RunState
from tabletop.agent.tools import PROMPT_VERSION
from tabletop.agent.vision import VisionChecker
from tabletop.skills import Skills


class Agent:
    """Runs instructions with the hand-written loop. GraphAgent swaps in LangGraph."""

    engine = "custom"

    def __init__(
        self,
        llm: LLMClient,
        skills: Skills,
        config: AgentConfig | None = None,
        on_event: EventHook | None = None,
        state_dir: Path | None = None,
        approver: Approver | None = None,
        vision: VisionChecker | None = None,
        frames_dir: Path | None = None,
    ) -> None:
        self.llm = llm
        self.skills = skills
        self.config = config or AgentConfig()
        self.on_event = on_event
        self.state_dir = state_dir
        self.approver = approver  # None -> DenyAll: unattended runs never get risky approvals
        self.vision = vision  # used when config.vision != "off"
        self.frames_dir = frames_dir  # where vision-check frames are saved (optional)
        self._cancel = threading.Event()

    # ------------------------------------------------------------ public
    def cancel(self) -> None:
        """Ask the running instruction to stop. Safe to call from another thread."""
        self._cancel.set()

    def run(self, instruction: str, meta: dict[str, Any] | None = None) -> RunState:
        self._cancel.clear()
        state = RunState(
            instruction=instruction, prompt_version=PROMPT_VERSION, model=self.llm.model, meta=meta or {}
        )
        ctl = self._control(state)
        ctl.rt.log("run_started", instruction=instruction, engine=self.engine)
        return self._drive(ctl, fresh=True)

    def resume(self, state: RunState) -> RunState:
        """Continue a saved run from its first unfinished step."""
        if state.done:
            return state
        self._cancel.clear()
        if state.plan is not None:
            for s in state.plan.steps:
                if s.status == "running":
                    s.status = "pending"
        ctl = self._control(state)
        ctl.rt.log("run_resumed", engine=self.engine)
        return self._drive(ctl, fresh=False)

    # ----------------------------------------------------------- internals
    def _control(self, state: RunState) -> Control:
        rt = Runtime(
            self.llm,
            self.skills,
            state,
            self.config,
            self.on_event,
            approver=self.approver,
            cancel=self._cancel,
            vision=self.vision,
            frames_dir=self.frames_dir,
        )
        return Control(rt, self._save)

    def _save(self, state: RunState) -> None:
        if self.state_dir is not None:
            state.save(self.state_dir / f"{state.run_id}.json")

    def _drive(self, ctl: Control, fresh: bool) -> RunState:
        try:
            f = ctl.fast_path() if fresh else None
            if f is None:
                f = ctl.plan()
            while f is None:
                outcome = ctl.step() if ctl.next() == "step" else ctl.goal()
                f = ctl.replan(outcome) if isinstance(outcome, str) else outcome
        except STOPPING as e:
            f = ctl.stop_on(e)
        assert isinstance(f, Finish)
        return ctl.finish(f)
