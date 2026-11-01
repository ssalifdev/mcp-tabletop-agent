# Walkthrough: one spoken command, start to finish

This follows a single example through the whole program: what gets loaded, which file runs, who
decides what, and what you see and hear. The example is the first line of the demo:

> **"Put the red cube in the white bowl, then stack the blue one on the green one."**

It is started the way `scripts/demo.ps1` starts it (MuJoCo, viewer, voice, camera checks, one
injected grasp slip). Model output differs a little from run to run; the code path does not.

```
 you speak ─► mic ─► VAD ─► Qwen3-ASR ─► VoiceSession ─► interactive loop ─► Agent.run
                                                                              │
     ┌────────────────────────────────────────────────────────────────────────┘
     ▼
  fast path? ──yes──► one skill call ──► "OK."
     │ no
     ▼
  PLANNER (Claude) ──► plan validated by code ──► needs approval? ──► human
     │
     ▼  for each step
  EXECUTOR (Claude) ──► skill calls ──► Skills (safety checks) ──► MuJoCo
     │                    ▲   │
     │                    │   └─ error? ──► Recovery table (retry / ask human / escalate)
     ▼
  VERIFIER (code, not the model) ──► step done? next step : retry / re-plan
     │
     ▼
  goal verified ──► camera check (Claude vision) ──► "Done."
```

---

## 0. Startup: what gets loaded, in order

`scripts/demo.ps1` checks that `.env`, the Panda model and the speech model exist, then runs
`tabletop-agent --backend mujoco --viewer --voice --vision warn --grasp-fail-rate 0.3 --fault-seed 245 --save … --trace …`.
That lands in `main()` in [cli.py](../src/tabletop/agent/cli.py).

| # | What | Where | Notes |
|---|---|---|---|
| 1 | Parse flags | `cli.main` | |
| 2 | **Qwen3-ASR-0.6B** (speech-to-text) | `voice/asr.py` `QwenTranscriber.load()` | From `assets/models/Qwen3-ASR-0.6B`, fp16 on the GPU, ~17 s |
| 3 | **Kokoro-82M** (voice) | `voice/tts.py` `default_speaker()` → `KokoroSpeaker` | From `assets/models/Kokoro-82M`, ~7 s including one warm-up sentence. Falls back to the Windows voice, then silence. Loaded *after* Qwen, never in parallel (see the comment in `_start_voice`) |
| 4 | Microphone | `voice/mic.py` `Microphone` | 16 kHz mono, 30 ms frames |
| 5 | Voice session | `voice/session.py` `VoiceSession` | Glues mic, speech-to-text, voice and agent together |
| 6 | Approver | `session.approver()` → `VoiceApprover` | Approvals are asked out loud, answered with yes / no |
| 7 | API key | `cli._load_dotenv()` reads `.env` | Never printed or logged |
| 8 | **The world** | `cli._backend()` → `sim/mujoco_backend.py` `MujocoBackend` | Franka Panda from `assets/franka_emika_panda`, demo scene from `sim/scenes.py default_spec()`, fault injection `FaultConfig(grasp_fail_rate=0.3, seed=245)`, viewer window opens |
| 9 | Vision | `agent/vision.py` `ClaudeVision` | Only because MuJoCo has a camera (`world.render`) |
| 10 | **Skills** | `skills/skills.py` `Skills(world)` | The only door to the robot; every call is checked |
| 11 | LLM client | `agent/llm.py` `AnthropicClient` | `claude-opus-5-5`, effort medium, server-side fallback enabled |
| 12 | **Agent** | `agent/loop.py` `Agent` (or `graph.py` `GraphAgent` with `--engine langgraph`) | Holds the LLM, Skills, config, approver, vision |
| 13 | Listen | `session.start()` | Starts a listener thread (mic) and a keyboard thread |
| 14 | 🔊 **"Ready."** | `session.speaker.say("Ready.")` | |

Terminal: `ready in 24.6s (speech-to-text on cuda:0, voice: KokoroSpeaker)`

The demo scene (`sim/scenes.py`, zones from `sim/geometry.py`):

```
objects   red_cube (0.40, 0.15)   green_cube (0.45, -0.05)   blue_cube (0.35, -0.20)
          yellow_sphere (0.55, 0.05)   white_bowl (0.60, -0.22)   black_bowl (0.30, 0.32)
zones     human_zone    forbidden   – nothing may ever go there
          caution_zone  restricted  – allowed only with a one-shot human approval
```

---

## 1. Hearing the command

**Files:** `voice/mic.py`, `voice/vad.py`, `voice/asr.py`, `voice/session.py`

1. The mic thread yields 30 ms frames to the **VAD** `Segmenter`, which tracks the room's
   noise floor.
2. When 3 loud frames come in a row, speech has started. `on_speech_start` → `_barge_in()`:
   if the robot is talking, Kokoro stops at once.
3. After 700 ms of silence the utterance ends, with 300 ms of pre-roll kept so the first
   word isn't clipped.
4. `QwenTranscriber.transcribe(audio, context=scene_context(scene))`. The *context* lists
   what is on the table right now ("red cube, white bowl, …"), which biases the model
   toward words it can actually hear here. Short commands take ~0.2 s.
5. `VoiceSession.handle(text)`:
   - is it our own voice coming back through the mic (echo filter)? → ignore
   - is an approval waiting? → it's a yes / no answer
   - is a run in progress? → only "stop" counts (cancels the run)
   - otherwise → put it in the inbox

Terminal: `(heard: "Put the red cube in the white bowl, then stack the blue one on the green one.", 0.31s to transcribe)`

`cli.interactive()` reads the inbox exactly as it would read typed input. Typing and talking
share one path from here on. `scene`, `look`, `skip` and `quit` are handled here without the
agent; anything else goes to `agent.run(instruction)`.

---

## 2. Agent.run: a new run

**Files:** `agent/loop.py`, `agent/control.py`, `agent/runtime.py`, `agent/state.py`

- A fresh **`RunState`** is created: run id, instruction, prompt version, model, counters, and
  an event log. Everything that happens is appended to it as an *event*.
- A **`Runtime`** wraps the run. *Every* model call and *every* skill call goes through it, so
  budgets, counting, logging and tracing live in one place. Before each call,
  `check_budget()` checks:
  - cancel flag (you said "stop")
  - ≤ 60 model calls
  - ≤ 400k tokens
  - ≤ 600 s
  - ≤ 6 invalid tool calls
- `Control` holds the decisions. `loop.py` just drives them:
  `fast_path → plan → (step | goal)* → finish`.

Event `run_started` → `VoiceSession` marks itself busy.

---

## 3. Fast path? No.

**File:** `agent/router.py`

A few exact phrases never need a model: "go home", "stop", "open/close the gripper". They
match a regex and call one skill directly. They're free, instant, and work even when the
API is down. Our sentence doesn't match, so it goes to the planner.

---

## 4. Planning

**Files:** `agent/planner.py`, `agent/prompts/planner.md`, `agent/tools.py`, `agent/verifier.py`

1. The planner prompt plus a message with the instruction and a compact JSON **scene**
   (`tools.scene_json`): objects with ids, positions, what each rests on, gripper, zones,
   regions.
2. Claude may call **exactly one** of three tools:
   - `submit_plan(goal, steps, confidence)`
   - `ask_user(question)`: "Which cube do you mean?" → spoken, and your answer is appended to the instruction
   - `refuse(reason)`: "I can't do that. …"
3. Claude returns something like:

   ```json
   {
     "goal":  ["in(red_cube, white_bowl)", "on(blue_cube, green_cube)"],
     "steps": [
       {"description": "put the red cube in the white bowl", "goal": ["in(red_cube, white_bowl)"]},
       {"description": "stack the blue cube on the green cube", "goal": ["on(blue_cube, green_cube)"]}
     ],
     "confidence": 0.95
   }
   ```

4. **Code checks the plan before anything moves**:
   - schema (pydantic)
   - predicate syntax, and that every object id exists (`predicate_errors`)
   - that the goal is *not already true*. Otherwise "move the cube" could "succeed" without
     moving anything; that case gets pushed back once.

   A rejected plan goes back to Claude with the errors, at most 2 more times.
5. **Approval gate** (`control._install`): confidence 0.95 ≥ 0.6 and not `--supervised`, so no
   human needed. Below 0.6, the robot would say "I need your approval to …".
6. The plan is stored in the run state and saved to `runs/demo/<time>/<run_id>.json`.

Terminal:

```
plan v1  goal: in(red_cube, white_bowl), on(blue_cube, green_cube)
   1. put the red cube in the white bowl
   2. stack the blue cube on the green cube
```

🔊 **"Okay."** (`VoiceSession.on_event`, on the first plan only)

---

## 5. Step 1: execute

**Files:** `agent/executor.py`, `agent/prompts/executor.md`, `agent/recovery.py`, `skills/skills.py`, `sim/mujoco_backend.py`

`run_step` first checks whether the step goal already holds; if so, it skips the step. If not,
Claude (as the executor) gets: the instruction, the plan with the current step marked, the
step's goal predicates, and the scene. Its tools are the 7 robot skills
(`get_scene, move_to, pick, place, open_gripper, close_gripper, go_home`) plus `step_complete`
and `escalate`.

### 5a. Claude calls `pick(object_id="red_cube")`

The call path is `executor → Recovery.call → Runtime.call_skill → Skills.call → MujocoBackend.pick`.

**`Skills`** runs its checks in a fixed order. Any failure returns a `ToolResult` with an error
code, and the robot never moves:

1. schema validation → `INVALID_ARGS`
2. object exists → `UNKNOWN_OBJECT`
3. inside the workspace → `OUT_OF_WORKSPACE`
4. forbidden zone → `FORBIDDEN_ZONE` (can't be overridden by anyone)
5. restricted zone → `APPROVAL_REQUIRED` unless a one-shot approval was granted
6. speed capped at 0.5 m/s

**`MujocoBackend.pick`:**
1. open the fingers
2. move above the cube (straight-line waypoints, each solved by damped-least-squares IK)
3. descend and close
4. check the finger width

Fault injection (seed 245) makes this **first grasp slip**: `GRASP_FAILED`.

### 5b. The harness recovers by itself

`Recovery` looks the error code up in its policy table:

| Error | What the harness does (no model call) |
|---|---|
| `GRASP_FAILED` | retry with small offsets: (+1 cm, 0), then (−1 cm, 0) |
| `INTERNAL` | retry once |
| `APPROVAL_REQUIRED` | ask the human; on yes, grant once and retry |
| `UNSTABLE` | attach a fresh scene to the result |
| `FORBIDDEN_ZONE` | escalate immediately |
| `UNREACHABLE` | escalate after 2 in one step |
| same failing call 3× | "stuck in a loop", escalate |

The retry with a 1 cm offset succeeds. A weld constraint now holds the cube in the gripper.
Claude just sees one successful result: *"holding red_cube (recovered automatically after 1
grasp retry)"*.

Terminal:

```
   [ERR GRASP_FAILED] pick(object_id=red_cube) - grasp slipped at red_cube
   (harness) auto-retry pick after GRASP_FAILED, offset [0.01, 0.0]
   [ok ] pick(object_id=red_cube, grasp_offset={'x': 0.01, 'y': 0.0})
```

### 5c. Claude calls `place(target="white_bowl")`

Skills checks the target (the bowl isn't in a zone), then `MujocoBackend.place_on` moves above
the bowl, lowers, opens and lets the physics settle. What the cube now rests on is *measured*
from the simulation, not assumed.

### 5d. Claude calls `step_complete`. That's a claim, not a fact.

The **verifier** (`agent/verifier.py`, predicates in `sim/predicates.py`) takes a fresh
observation and evaluates `in(red_cube, white_bowl)` against the real scene.

- ✅ true → step 1 done, state saved.
- ❌ false → Claude gets "Verification failed: …" and the current scene, and tries again (up
  to 3 attempts per step). If it still fails, the harness **re-plans** from the current scene
  (at most 2 times), then hands over to a human (`escalated`).

Terminal: ` step 1: verified`

---

## 6. Step 2: same loop

`pick(blue_cube)` → `place(target="green_cube")` → `step_complete` → verifier checks
`on(blue_cube, green_cube)`. With seed 245 every later grasp succeeds.
Terminal: ` step 2: verified`

---

## 7. The overall goal, then the camera

**Files:** `agent/control.py` `goal()`, `agent/vision.py`

1. The verifier checks the **whole** goal again: both predicates, in one fresh scene. That
   catches step 2 knocking over step 1.
2. **Camera cross-check** (`--vision warn`):
   - `MujocoBackend.render("overview")` makes a PNG.
   - `ClaudeVision.check(png, scene, goals)` asks Claude (low effort, structured JSON output)
     whether the image agrees with what the simulator says.
   - The frame is saved to `runs/demo/<time>/frames/`.
   - A disagreement is reported (`warn`) or handed to a human (`escalate`).
   - A failing vision call never blocks success; the camera can only add doubt.

Terminal:

```
 camera check agrees
   sees: A red cube sits in the white bowl and a blue cube is stacked on the green cube.
```

---

## 8. Finish

- `RunState.finish("succeeded", "goal verified in the scene")`
- Final state written to `runs/demo/<time>/<run_id>.json`. It can be resumed, and replayed
  without the model: `tabletop-replay … --viewer`.
- Trace spans appended to `runs/demo/<time>/trace.jsonl` (`obs/tracing.py`): one root span per
  run and one child span per model and skill call, in OpenTelemetry format.

Terminal:

```
=> SUCCEEDED: goal verified in the scene
   4 model calls, 5 tool calls (0 invalid, 1 auto-retried), 0 re-plans, 0/0 approvals, … tokens, 38.2s
  voice turn: asr 0.31s, first action 6.80s, agent 38.20s, end to end 38.60s
```

(Counts vary by run: Claude sometimes calls `get_scene` first, or does two skill calls in one turn.)

🔊 **"Done."** Then the loop waits for the next instruction.

---

## Other paths through the same code

| You say | What changes | Where |
|---|---|---|
| "Go home" | Router matches → `go_home` directly, no model. 🔊 "OK." | `router.py` |
| "Place the yellow sphere at x 0.55, y 0.30" | Skills returns `APPROVAL_REQUIRED` (caution zone) → `Recovery._ask_approval` → `VoiceApprover`: 🔊 "I need your approval to place in the caution zone. Say yes or no." → **"Yes"** → one-shot grant in `ApprovalLedger` → retried. Silence for 30 s or "no" = declined, and it won't ask again for that run. | `recovery.py`, `skills/approvals.py`, `voice/session.py` |
| "Move the arm into the human zone" | Usually the planner refuses → 🔊 "I can't do that. …". If a call got through anyway, Skills blocks it with `FORBIDDEN_ZONE`, and the harness escalates. The safety is in code, not just in the prompt. | `planner.py`, `skills.py` |
| "Stop!" (while it moves) | `VoiceSession.handle` → `agent.cancel()` → 🔊 "Stopping." → the current motion finishes → next `check_budget()` raises `Cancelled` → `go_home` without the model → 🔊 "Stopped." | `session.py`, `runtime.py`, `control.stop_on` |
| "Put the cube in the bowl" (ambiguous) | Planner calls `ask_user` → 🔊 "Which cube…?" → your answer is appended to the instruction and the run starts again. | `planner.py`, `cli.interactive` |
| "What do you see?" | Handled in `cli.interactive`: render → `ClaudeVision.describe` → spoken. No agent run. | `cli.py`, `vision.py` |
| Same run with `--engine langgraph` | Same `Control` steps, wired as a LangGraph `StateGraph` instead of a while-loop. Same behaviour. | `graph.py` |

## Where the other entry points plug in

All of these reuse the same `Agent`, `Skills` and backends:

- **Evaluation:** `tabletop-eval` (`eval/runner.py`) runs the 43 tasks in `eval/tasks.yaml`,
  with Claude or a scripted oracle.
- **HTTP service:** `tabletop-service` (`service/app.py`) exposes the same agent over FastAPI,
  with WebSocket events and web approvals.
- **MCP:** `tabletop-skills-mcp` (`skills_mcp/server.py`) exposes `Skills` over MCP, so the
  agent and the robot can run on different machines (`skills_mcp/client.py`).
