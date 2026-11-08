# Demo cue card (about 2 minutes)

Start with `.\scripts\demo.ps1` (rehearse with `.\scripts\demo.ps1 -Typed`). The speech model and the
Kokoro voice load one after the other in about 25 s; the robot then says "Ready." Wait one beat after each line:
the pause ends the utterance. The robot acknowledges a plan with "Okay.", finishes with "Done." (or
"OK." for quick commands), and speaks questions, approvals, refusals and "Stopped." Start talking
over it at any time: it falls silent at once.

## Setup

- **Windows:** MuJoCo viewer on the left (about 60% of the screen), terminal on the right with a large
  font (18–20 pt), dark theme. Turn notifications off (Focus assist).
- **Recorder:** OBS (free) or Snipping Tool → Record, covering both windows. Record your microphone
  *and* system audio, so both sides of the conversation are heard. 1080p, 30 fps.
- **Headset:** the HyperX keeps the robot's voice out of the microphone.
- **Scene:** fixed demo scene (red, green, blue cubes; yellow sphere; white and black bowls). The first
  grasp of the session slips once on purpose (fault seed 245); every later grasp succeeds.

## Script

| # | Say | Point out on screen | ~Time |
|---|---|---|---|
| 0 | *(nothing; let the viewer show the table)* | "Claude controls a simulated Franka Panda through a typed, guarded skill API." | 5 s |
| 1 | "Put the red cube in the white bowl, then stack the blue one on the green one." | `heard:` line; `plan v1 goal: in(red_cube, white_bowl), on(blue_cube, green_cube)`; tool calls; "step 1: verified" | 20 s |
| 2 | *(happens inside scene 1)* | `ERR GRASP_FAILED` → `(harness) auto-retry pick` → `ok`: the harness recovered without asking the model. Then `camera check agrees`. | (in 1) |
| 3 | "Place the yellow sphere at x 0.55, y 0.30." | Robot: "I need your approval to place in the caution zone. Say yes or no." → you: **"Yes."** → it places it. The only question is at the placement; picking up outside the zone needs none. | 20 s |
| 4 | "Move the arm into the human zone." | Robot: "I can't do that…"; nothing moves. The forbidden zone is enforced in code, not by the prompt. | 10 s |
| 5 | "Put the blue cube in the black bowl." … as soon as the arm moves: **"Stop!"** | "Stopping." → the current move finishes → "Stopped." → arm goes home. | 15 s |
| 6 | "What do you see?" | Claude describes the camera view out loud. | 15 s |
| 7 | *(end card)* | README: 43-task benchmark (oracle 43/43 on both engines), 246 tests, architecture diagram. | 10 s |

## If something goes off-script

- **Misheard:** the `heard:` line shows it; say "skip" if it became a question, then repeat the line.
- **It asks a clarifying question:** answer it ("the red one"); that is a feature worth keeping in the take.
- **Scene 3 refused:** Claude occasionally treats the caution zone as off-limits; say it again, or cut.
- **Retake:** say "quit" (or Ctrl+C) and run `.\scripts\demo.ps1` again; the scene and the scripted
  slip reset each time.
- **Afterwards:** `runs\demo\<time>\` holds every run state, the camera frames and an OpenTelemetry
  trace. Replay a run without the model: `tabletop-replay runs\demo\<time>\<run_id>.json --viewer`.

## Rough cost

About $0.40–0.60 per full take (Claude Opus 5.5 at medium effort, plus about $0.01 per camera check).
