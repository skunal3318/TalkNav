# TalkNav architecture

## Data flow

```mermaid
flowchart LR
    U[User: web chat / ros2 run talknav chat / /talknav/command] --> A[Agent]
    A -->|text + world + semantic map + history| P[Planner: rules / Claude / Ollama]
    P -->|plan JSON| V[Validator]
    V -->|invalid: errors as feedback| P
    V -->|refuse / clarify| A
    V -->|execute| E[Executor: tick-based skills]
    E --> B[RobotBackend]
    B -->|Nav2 NavigateToPose, Spin| N[Nav2 + KeepoutFilter]
    N --> G[Gazebo / robot]
    G -->|camera| D[sim_detector or yolo_detector]
    D -->|/talknav/detections| M[Semantic map]
    M --> A
    A -->|/talknav/say, chat UI| U
```

## The plan contract

Every planner returns:

```json
{"action": "execute | clarify | refuse",
 "reply": "short sentence for the user",
 "question": "only for clarify",
 "steps": [{"skill": "find", "args": {"category": "box", "color": "red", "room": "lab"}}]}
```

| Skill | Arguments | Behaviour |
|---|---|---|
| `navigate_to` | target | drive to a room's viewpoint or a named place |
| `find` | category, color?, room?, which?, go?, object_id? | use the semantic map; if unknown, search rooms nearest-first with a 360 degree look in each; approach and report |
| `check` | category, color?, room | go and look, answer yes or no |
| `count` | category, color?, room | go and look, report the number |
| `patrol` | rooms, rounds?, stop_on? | visit and look; stop early when a category is seen |
| `look_around` | | turn 360 degrees |
| `wait` | seconds (max 300) | |
| `dock` | | go to the charger |
| `report` | message | say something (`{room}`, `{object}`, `{count}` placeholders) |

## Validator rules

| Check | Result |
|---|---|
| unknown action, missing or unknown argument, wrong type, empty plan, more than 12 steps | **invalid**: retried with the errors as feedback (max 3 attempts) |
| unknown skill, unknown place, unknown category or colour | **refuse** |
| restricted room, no-go area, object that is only inside a restricted room | **refuse** (safety) |
| wait longer than 300 s, more than 5 patrol rounds | **refuse** |
| `find` matches more than one known object and the user did not say "nearest"/"any" | **clarify**, listing the candidates by room or by left/right |
| object description given as a `navigate_to` target ("go to the fridge") | normalised to `find` |
| synonyms ("conference room", "mug") | normalised to canonical names |

## Two safety layers

1. **Validator** (`core/plan.py`): nothing reaches the robot without passing it, whatever the planner.
2. **Nav2 KeepoutFilter** (`talknav_navigation`): the same restricted areas, rasterised from
   `layout/building.yaml` into `maps/keepout.pgm`, are lethal in both costmaps. The 2D simulator
   enforces the same rule, so a goal inside a no-go area fails even if a bug let it through.

Both layers grow the no-go areas by the robot radius (0.22 m). They check the robot's centre, so
without the margin the body could reach into a restricted doorway or over the edge of the stairs.

## Perception model

`core/perception.py` is shared by the benchmark simulator and the Gazebo `sim_detector` node:
70 degree field of view, 0.3 to 5 m range, line of sight blocked by walls and tall furniture (but an
object never hides itself), detection probability 0.95 within 3 m and 0.75 beyond, position noise
growing with distance, and 2% wrong colours. In Gazebo, visibility uses the true pose but detections
are placed with the AMCL estimate, so localisation error reaches the semantic map. The semantic map
fuses detections within 0.8 m by running mean and votes on colour.

## Why a tick-based executor

Skills are small state machines ticked at 10 Hz. Nothing blocks, so the same skills run inside a
ROS timer callback (Nav2 actions complete asynchronously), in the simulator, and in unit tests
with simulated time. It gives behaviour-tree semantics (sequence, running/success/failure,
cancellation) without a dependency.
