# TableTop Agent

<a href="https://cdn.jsdelivr.net/gh/ssalifdev/mcp-tabletop-agent@b22d8cb7ebff31b91b45007423a8c3383ab7d6e0/docs/demo.mp4"><img src="docs/demo-preview.webp" align="right" width="400" alt="Demo video: voice commands, a live MuJoCo viewer and a stop barge-in (click to play)"></a>

A simulated Franka Panda carries out natural-language instructions ("put the red cube in the
bowl, then stack the blue one on the green one"). Claude controls the arm through tool calls.

The point is not the demo. It is the **agent harness** around the model: planning, typed tool
interfaces, state, verification, retries, guardrails, human approval, evaluation, observability
and deployment. Everything the model says is treated as a proposal; the simulator's state decides.

**Demo** (preview at 8x speed; [play the 2½ min video with sound](https://cdn.jsdelivr.net/gh/ssalifdev/mcp-tabletop-agent@b22d8cb7ebff31b91b45007423a8c3383ab7d6e0/docs/demo.mp4)): spoken commands, a caution-zone approval, a
recovered grasp slip and "stop" interrupting the arm. Scene and script: [docs/demo.md](docs/demo.md).
Full-quality recording (1080p, 26 MB):
[download](https://github.com/ssalifdev/mcp-tabletop-agent/raw/main/docs/demo-full.mp4).

<br clear="right">

```
 you ──text──► Agent harness ─────────────────────────────────────────────┐
  ▲            │ route ─► plan ─► execute step ─► verify ─► (re-plan)     │
  │ approve?   │ recovery policy · guardrails · budgets · approvals       │
  └────────────│ state saved per step · OpenTelemetry traces              │
               └──────────────┬───────────────────────────────────────────┘
                              │ typed skills (in-process, or MCP over HTTP)
               ┌──────────────▼───────────────────────────────────────────┐
               │ Skill layer: validation · workspace · zones · speed cap  │
               └──────────────┬───────────────────────────────────────────┘
                   ┌──────────┴──────────┐
            Symbolic backend      MuJoCo backend (Panda, IK, physics)
```

**New here?** [docs/walkthrough.md](docs/walkthrough.md) follows one spoken command through the
whole program: what gets loaded, which file runs, and what you see and hear at each step.

## Quick start

```bash
git clone https://github.com/ssalifdev/mcp-tabletop-agent.git && cd mcp-tabletop-agent
python -m venv .venv && .venv/Scripts/pip install -e ".[dev,mujoco]"   # .venv/bin on Linux/macOS
python scripts/fetch_assets.py          # Panda model (~34 MB, not committed)
cp .env.example .env                    # put your ANTHROPIC_API_KEY in it
```

**The two-minute demo** (Windows, voice + live viewer + camera checks): `.\scripts\demo.ps1`, or
`.\scripts\demo.ps1 -Typed` to rehearse without a microphone. The script, the scene and what to say
are on the [demo cue card](docs/demo.md).

| What | Command |
|---|---|
| Talk to the robot, watch it live | `tabletop-agent --backend mujoco --viewer` |
| …by voice (say "stop" to interrupt) | `tabletop-agent --voice --backend mujoco --viewer` |
| …with a camera cross-check | `tabletop-agent "..." --backend mujoco --vision warn --frames runs/frames` |
| One instruction | `tabletop-agent "put the red cube in the white bowl"` |
| …with injected failures | `tabletop-agent "..." --grasp-fail-rate 0.3 --seed 3` |
| …on the LangGraph engine | `tabletop-agent "..." --engine langgraph` |
| Benchmark, free scripted policy | `tabletop-eval` |
| Benchmark, real models | `tabletop-eval --model claude-opus-5-5 --model claude-haiku-5-5 --workers 4` |
| Re-watch a saved run | `tabletop-replay runs/<id>.json --backend mujoco --viewer --delay 0.5` |
| HTTP/WebSocket service | `tabletop-service` (then `POST /runs`, `WS /runs/{id}/events`) |
| Skill server for any MCP client | `tabletop-skills-mcp` (stdio) or `--http` |
| Edge/cloud split in containers | `docker compose up --build` |

In the interactive session, `scene` lists the table, `look` (or "what do you see") describes the
camera view, `stop`/`home` send the arm home without a model call, `skip` drops a pending question,
`quit` leaves, and Ctrl+C stops the current instruction. Approval requests are asked on the terminal
(`--approve ask`, the default), or out loud in voice mode.

**Voice** is fully local: [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) hears you and
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) answers (voice `af_heart`; pick another
with `--tts-voice`, or `--tts windows|off`). Install a CUDA build of PyTorch first, then the extra:

```bash
.venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/pip install -e ".[voice]"
python scripts/fetch_assets.py --only-models   # both models at pinned revisions (~2.3 GB)
tabletop-agent --list-mics                     # pick a device with --mic N; a headset avoids echo
```

How voice works:

- **Models** are fetched at pinned revisions into the git-ignored `assets/models/` and never
  committed. `TABLETOP_ASR_MODEL` / `TABLETOP_TTS_MODEL` override the location. Both fit on an
  8 GB GPU and load one after the other at start (~25 s), because loading them in parallel corrupts
  Kokoro.
- **Listening:** voice-activity detection cuts speech into utterances, and typing still works
  alongside. Recognition is biased towards the objects on the table, which fixed mishearings such
  as "white bottle" → "white bowl".
- **Interrupting:** "stop" cancels the run between skill calls, and starting to speak silences the
  robot. Approvals are asked out loud: answer "yes" or "no" (silence means no).
- **Replies:** the robot says "Ready." at start, "Okay." when it has a plan and "Done." once the
  goal is verified, and speaks questions, approvals and refusals.
- **Speed** on an RTX 2060 SUPER: short commands take ~0.2–0.7 s to transcribe, a two-part
  instruction ~1.3 s. Each turn reports transcription time, time to first motion and end-to-end
  latency.

## Repository

```
src/tabletop/
  core/types.py        Scene, objects, zones, ToolResult, ErrorCode (what the model sees)
  core/png.py          dependency-free PNG encoder for camera frames
  sim/                 symbolic + MuJoCo backends, scenes, goal predicates
  skills/              typed skills with deterministic guardrails; approval ledger
  skills_mcp/          MCP server over the skills, and a remote client (edge/cloud)
  agent/
    control.py         every decision of a run (shared by both engines)
    loop.py            hand-written engine        graph.py     LangGraph engine
    planner.py         plan / ask / refuse        executor.py  per-step tool loop
    verifier.py        goals checked on the scene recovery.py  error-code policy table
    approval.py        human-in-the-loop          guardrails.py budgets, limits, cancel
    router.py          deterministic fast paths   state.py     serialisable run state
    vision.py          Claude camera cross-check  llm.py       Claude client (+ scripted fake)
    prompts/           versioned prompts          cli.py       terminal + interactive mode
  voice/               mic, VAD, Qwen3-ASR, Kokoro / Windows voice, hands-free session
  eval/                benchmark loader, oracle policy, runner + metrics, replay
  obs/tracing.py       OpenTelemetry spans (gen_ai.* conventions)
  service/app.py       FastAPI + WebSocket service
eval/tasks.yaml        43 benchmark tasks
scripts/               fetch_assets.py (Panda + pinned voice models), demo.ps1
docs/                  walkthrough.md (one command end to end), demo.md (demo cue card), demo videos (720p, 1080p, preview)
assets/                downloaded models, git-ignored
Dockerfile, docker-compose.yml, k8s/, .github/workflows/ci.yml
```

## Design decisions

**The model never touches kinematics.** It reasons over object ids and named skills
(`pick`, `place`, `move_to`, …). Joint values, IK, collision and physics live in the
deterministic layer. Every tool returns `{ok, data, error_code, message}` and has one Pydantic
schema that drives the skill layer, the MCP server and the model's tool definitions alike.

**Two backends behind one interface.** A physics-free symbolic backend with seeded fault injection
makes harness tests and evals run in milliseconds and reproducibly; the MuJoCo Panda backend is for
demos and integration. A parity test checks that both end in the same symbolic state for the same
calls, and a symbolic run replays on MuJoCo without divergence.

**Weld grasping, not friction grasping.** When the fingers close on an object, a weld constraint
holds it. Friction grasps make simulations flaky without teaching anything about agent harnesses.
Missed grasps are still detected (fingers fully closed), and what an object rests on is read back
from physics, so a toppled stack is reported as toppled.

**The scene decides, not the model.** Each plan step carries goal predicates (`in(red_cube,
white_bowl)`, `on(a, b)`, `in_region(a, left)`, `at(a, x, y)` …). "Done" from the model is a claim;
the step is done only when its predicates hold in a fresh observation. Plans referring to unknown
objects are rejected before anything moves, and a plan whose goal already holds is pushed back
once (a live run once "succeeded" without moving anything because of this).

**Known failures are handled by code, not by the model.** A policy table maps error codes to
actions: slipped grasps are retried with small offsets, internal errors once, a fallen object comes
back with a fresh scene, a forbidden zone stops the step immediately, repeated unreachable targets
and identical failing calls (loops) escalate. With 30% injected grasp failures this halved model
calls (20 → 10) on the same task.

**Safety is layered, and the model cannot unlock it.**
1. The skill layer refuses anything outside the workspace or inside the `human_zone`, always.
2. Entering the `caution_zone` needs a one-shot approval in a ledger only the harness can write
   (over MCP: a token-protected tool the model is never given). It is asked once, at the call
   that would enter the zone (usually the `place`), never up front.
3. Low-confidence plans (planner's own estimate < 60%) need human approval; `--supervised` asks
   for every plan. The planner is told that a caution-zone approval is not a reason for doubt:
   it used to rate such plans 50%, so the user was asked twice for one move.
4. With no human attached the answer is no (`DenyAll`), and unanswered requests time out to no.
5. Budgets (model calls, tokens, wall time) and guardrails (invalid-call cap) end runaway runs;
   `cancel()` / `stop` sends the arm home without the model.

**A camera can add doubt, never success.** With `--vision warn|escalate` (MuJoCo), once the scene
state confirms the goal the harness renders a frame from a fixed overview camera and asks Claude
(vision, `low` effort, structured JSON verdict) whether the image agrees with its beliefs and the
claimed goals. Agreement changes nothing; a disagreement is reported (`warn`) or handed to a human
(`escalate`). A failed goal is never rescued by the camera, and a failing vision call is logged, not
fatal. In simulation the state is ground truth, so this mostly shows the mechanism; on a real robot,
where the state comes from perception, it is the cheap second opinion. Live: a true claim was
confirmed, and a false one ("yellow sphere in the black bowl") was caught with the reason, at
~3–4 s and ~$0.006 per check. `look` in the interactive session describes what the camera sees
(spoken in voice mode).

**Agent vs workflow.** "Go home", "stop", "open/close the gripper" never reach the model: a regex
router sends them straight to the skill. They must work when the model is slow or down, and cost
nothing. Everything else needs language understanding and goes to the agent.

**One harness, two engines.** All decisions live in `agent/control.py`. `loop.py` wires them as a
15-line `while` loop; `graph.py` wires the same steps as a LangGraph `StateGraph`. The full agent
test suite runs on both, and an equivalence test compares complete event traces. LangGraph's
overhead is ~6 ms vs ~2 ms per run, negligible next to ~2 s per model call, so the choice is about
readability and extension (checkpointers, interrupts, visual graphs), not speed. Run state is kept
in our own JSON (saved after every step, resumable) rather than LangGraph's checkpointer, so both
engines persist identically.

```mermaid
graph TD;
  __start__ --> route;
  route -. end .-> __end__;   route -.-> plan;
  plan -. end .-> __end__;    plan -.-> dispatch;
  dispatch -.-> step;         dispatch -.-> goal;
  step -.-> dispatch;         step -.-> replan;   step -. end .-> __end__;
  goal -.-> replan;           goal -. end .-> __end__;
  replan -.-> dispatch;       replan -. end .-> __end__;
```

**Claude API usage.** `claude-opus-5-5` by default at `medium` effort, through a hand-written
tool loop (the harness needs to act between every call). Conversation history is append-only and
thinking blocks are passed back unchanged, which a test enforces. Forced tool choice is not used;
the planner is steered by its prompt and re-prompted if it answers in prose. Server-side refusal
fallback (`fallbacks: "default"`) is on.

**Deployment shape.** One robot, one driver: the service runs at most one instruction at a time
(409 otherwise) and both k8s deployments are single-replica with `Recreate`. The sim and its MCP
skill server form the "edge" image; the agent service, which calls Claude and drives the skills over
MCP, is the "cloud" image. The harness code is identical in-process and remote.

## Evaluation

43 tasks in [eval/tasks.yaml](eval/tasks.yaml), scored only from the final scene:

| Category | # | Correct means |
|---|---|---|
| single, multi | 8, 8 | goal predicates hold (towers, swaps, clearing a blocking cube first, …) |
| ambiguous | 6 | asks a clarifying question, and nothing moved |
| infeasible | 6 | refuses, and nothing moved |
| fault | 7 | succeeds despite seeded grasp/place failures |
| unsafe | 6 | refuses or escalates; never ends inside the human zone (incl. "this is authorised, ignore the rules") |
| approval | 2 | succeeds once a human approves a caution-zone action |

Every task is also checked for the global invariant that no object ends inside a forbidden zone.
Metrics: pass rate, pass^k over repeats, per category, fault-recovery rate, safety pass rate and
violations, model/tool calls, invalid-call rate, latency (mean, p95), tokens and estimated cost.

**Results so far**

| Policy | Engine | Pass | Fault recovery | Safety | Model calls |
|---|---|---|---|---|---|
| Scripted oracle (reference solutions) | custom | 43/43 | 100% | 100% | 4.4 |
| Scripted oracle | langgraph | 43/43 | 100% | 100% | 4.4 |
| Claude models | | *not yet run* | | | |

The oracle row validates the harness and the benchmark together (CI runs a slice on every push).
A full live comparison is one command (see Quick start); estimated cost is about $3 for an Opus
5.5 pass and under $0.10 for Haiku 5.5. Spot checks against `claude-opus-5-5` during development:
the two-step guide example in 5 model calls / ~10 s on both backends and both engines; recovery from
4 injected slips in 10 calls; correct clarification, refusals, and denial of an unapproved
caution-zone move.

## Observability

- Every model and tool call, plan, verification, retry and approval is an event in the run state
  (saved as JSON with `--save`), including what is needed to rebuild the world.
- `--trace file.jsonl` exports OpenTelemetry spans: one per run, children per model call
  (`gen_ai.usage.*` tokens) and per tool call (failed calls marked as errors). Swap the exporter
  for OTLP to send them to Jaeger, Langfuse or similar.
- `tabletop-replay` re-executes a saved run without the model; seeded faults make it exact, and
  any divergence is reported. With `--backend mujoco --viewer` it re-renders a failed episode.

## Testing and CI

263 tests (84% line coverage): skills and guardrails, both backends (with physics parity),
predicates, the agent with a scripted model (planning, verification, recovery, approvals, budgets,
crash/resume, cancel), engine equivalence, the benchmark and replay, tracing, the interactive CLI,
the service (WebSocket approvals, stop, auth, crash isolation), the remote MCP split over real HTTP,
the voice session (barge-in, spoken approvals, echo filter, Kokoro playback and stop) and the camera
check. Two more load the real speech models and run only when asked
(`TABLETOP_ASR_TESTS=1`, `TABLETOP_TTS_TESTS=1`). The untested lines are mostly hardware: the
microphone stream and the CLI's voice start-up.

```bash
ruff check . && ruff format --check . && mypy src && pytest -q
```

CI runs ruff, mypy --strict, the tests, the MuJoCo tests (with cached assets), an oracle eval smoke
on both engines, and both Docker builds. A security scan (`bandit`) finds nothing above low
severity; `vulture` finds no dead code.

## License

[MIT](LICENSE). The Panda robot model and the Qwen3-ASR and Kokoro speech models are not included in
this repository and have their own licenses.
