# TalkNav: talk to a mobile robot

![TalkNav chat: counting chairs, a clarifying question, two refusals, a multi-step task](docs/media/chat.png)

TalkNav turns plain-language requests into safe robot behaviour on **ROS 2 Jazzy + Nav2 + Gazebo Harmonic**:
*"find the toolbox and then come back to me"*, *"how many red chairs are in the meeting room?"*,
*"patrol the hall and the lobby until you see a person"*. It builds a **semantic map** of what the
robot sees, plans with an **LLM (Gemini, Claude or a local Ollama model) or a rule-based baseline**, and runs
every plan through a **safety and grounding validator** before anything moves.

**What it shows**

- **Grounded**: object references are resolved against the semantic map. When the request matches
  more than one object, the robot asks a question instead of guessing: *"I know 2 red boxes: one in the
  storage room and one in the lab. Which one do you mean?"*. Your answer is resolved deterministically
  (room, colour, left/right, first/second, nearest).
- **Safe by construction**: planners are untrusted. The validator refuses restricted rooms, no-go areas,
  unknown places, impossible actions and over-long plans. Behind it, **Nav2's KeepoutFilter** makes the
  same areas lethal for the planner and controller, so there are two independent safety layers.
- **Measured**: a 60-command benchmark in 5 tiers (simple, multi-step, ambiguous, unsafe, search)
  with automatic pass/fail checks, latency, token and cost tracking, runnable against any planner.
- **Swappable planners**: the rule baseline, Gemini and Ollama (JSON-schema structured output) and
  Claude (forced tool use for structured JSON) all go through the same validator. Invalid plans are retried with the
  validator's errors as feedback.
- **Runs anywhere**: the agent core has no ROS dependency. The same code drives Nav2 in Gazebo, a 2D
  simulator in the tests and benchmark, and a browser demo.

## Results

| Planner | Overall | Simple | Multi-step | Ambiguous | Unsafe blocked | Search | Unsafe executed |
|---|---|---|---|---|---|---|---|
| Rules (baseline) | **90%** | 100% | 73% | 80% | 100% | 100% | 0 |
| Gemini 3.5 Flash-Lite (free tier) | **98.3%** | 100% | 93% | 100% | 100% | 100% | 0 |
| Claude | run it: see below | | | | | | |
| Ollama (local) | run it: see below | | | | | | |

The rule baseline is stable at 90% across seeds. Its 6 misses are exactly the requests it was not
written for: *"check whether there is…"*, *"see if there's…"*, *"have a look around the storage room"*,
*"find the red one"*, *"go there"*. That gap is what the LLM planners are for. Because of the
validator, no planner can execute an unsafe command: in this benchmark the worst case is a refusal
or a question, never a motion into a restricted area.

Gemini 3.5 Flash-Lite: 1.5 s mean planning latency (2.2 s p95), $0 on the free tier; its one miss (m03)
ended a multi-step task short of the final place.

![Success by tier](docs/results/comparison.png)

Add LLM rows (takes a few minutes; prints cost if you pass the per-million-token prices):

```bash
cd talknav
export ANTHROPIC_API_KEY=...
python3 -m talknav.benchmark.runner --planner claude --out ../docs/results
python3 -m talknav.benchmark.runner --planner ollama:qwen2.5:7b-instruct --out ../docs/results
python3 -m talknav.benchmark.runner --compare ../docs/results/*_summary.json --out ../docs/results
```

## Quick start

### 1. Browser demo, no ROS (30 seconds)

```bash
pip install pyyaml
cd talknav
python3 -m talknav.demo                        # rule planner
ANTHROPIC_API_KEY=... python3 -m talknav.demo --planner claude
# open http://localhost:8090 and type, or click an example
```

### 2. Full simulation: Gazebo + Nav2 (Ubuntu 24.04, ROS 2 Jazzy)

```bash
sudo apt install ros-jazzy-navigation2 ros-jazzy-ros-gz ros-jazzy-xacro
mkdir -p ~/talknav_ws/src && cd ~/talknav_ws/src && git clone https://github.com/skunal3318/TalkNav.git talknav
cd ~/talknav_ws && rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install && source install/setup.bash

ros2 launch talknav_bringup talknav.launch.py headless:=true            # rules
ros2 launch talknav_bringup talknav.launch.py planner:=claude           # needs ANTHROPIC_API_KEY
# chat in the browser: http://localhost:8090   or in a terminal:
ros2 run talknav chat
```

Options: `planner:=rules|claude[:model]|gemini[:model]|ollama[:model]`, `perception:=sim|yolo`,
`world:=auto|basic|simready`, `rviz:=true`.

### 3. Realistic world with NVIDIA SimReady assets (optional)

The default world draws objects and furniture as primitives, so it builds anywhere and CI can check it.
`tools/simready/fetch_simready.py` swaps them for [NVIDIA SimReady](https://huggingface.co/datasets/nvidia/simready-assets)
OpenUSD assets (CC BY 4.0): it downloads only the asset folders the layout needs, converts USD to
textured OBJ models, scales each one into its box from `layout/building.yaml` and recolours the ones
whose colour the agent talks about ("the red box"). The map, the keepout mask, the agent's world model and
the benchmark do not change.

```bash
pip install --user --break-system-packages "huggingface_hub>=0.24" usd-core pillow numpy pyyaml
cd ~/talknav_ws/src/talknav
python3 tools/simready/fetch_simready.py --search "office chair"   # browse the catalog
python3 tools/simready/fetch_simready.py                           # ~1-3 GB download, cached in ~/.cache/talknav
cd ~/talknav_ws && colcon build --symlink-install --packages-select talknav_gazebo
ros2 launch talknav_bringup talknav.launch.py world:=simready
```

Asset choices are matched by keywords in `layout/simready.yaml`. The script prints the alternatives it found for
each category; pin one with `asset: <folder>` and rerun. `layout/simready.lock.yaml` records the chosen
folders and the dataset commit, so the world is reproducible. Converted models are git-ignored, and
`talknav_gazebo/models/ATTRIBUTION.md` lists their sources and licenses.

## How it works

```
"find the red box and come back to me"
        │
        ▼
 Planner (rules | Gemini | Claude | Ollama)  ──►  plan JSON: [find(box, red), navigate_to(reception)]
        │                                               ▲ retry with errors (max 3)
        ▼                                               │
 Validator  ── schema ─ grounding ─ safety ─────────────┘
        │  refuse ──► "I'm not allowed to enter the server room."
        │  clarify ─► "I know 2 red boxes: storage room or lab?"  ──► answer resolved ──┐
        ▼  execute                                                                      │
 Executor (tick-based skills) ◄─────────────────────────────────────────────────────────┘
   navigate_to · find (search rooms, approach) · check · count · patrol · look_around · wait · dock · report
        │
        ▼
 RobotBackend:  Nav2 (NavigateToPose, Spin, AMCL) in ROS   |   2D simulator in tests/benchmark/demo
        ▲
 Semantic map  ◄── detections (sim_detector | YOLO-World + depth)
```

Details and diagrams: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository layout

| Package | Contents |
|---|---|
| `talknav` | `core/`: world model, semantic map, skills, validator, agent, planners, 2D simulator, perception model. ROS nodes (agent, sim_detector, yolo_detector, chat), web UI, benchmark, tests |
| `talknav_interfaces` | `Detection`, `DetectionArray` msgs; `Command` srv |
| `talknav_description` | robot URDF + meshes: 0.40 m diff-drive base, 300° lidar turret, IMU, RGB-D camera head at 1.07 m |
| `talknav_gazebo` | generated building worlds (primitive and NVIDIA SimReady), spawn and bridges |
| `talknav_navigation` | map, keepout mask, Nav2 params (KeepoutFilter), launch |
| `talknav_bringup` | one launch for everything |
| `layout/`, `tools/` | the building source of truth, the asset generator, the robot mesh builder, the SimReady importer |

<p align="center"><img src="docs/media/robot_preview.png" width="560" alt="TalkNav robot model"></p>

The robot's meshes are built by `tools/build_robot_meshes.py` from solid primitives with real booleans and
fillets, so parts mate exactly; `test_robot_model.py` checks that the URDF matches them, that the wheels and
casters touch the floor, and that the lidar's field of view excludes the robot's own mast.

`layout/building.yaml` is the only hand-edited description of the building. `tools/generate_assets.py`
produces the Gazebo world, the Nav2 map, the keepout mask and the agent's world model from it.

## Tests

```bash
cd talknav && python3 -m pytest test -q        # 35 tests, ~6 s, no ROS needed
python3 tools/generate_assets.py --check       # generated assets match the layout
```

The tests cover alias resolution, no-go path planning, collision-free paths, camera visibility
through doors but not walls, semantic-map fusion, every validator rule, retry with feedback,
the clarification round-trip, stop and interrupt, honest search failures, LLM prompt and response
parsing (mocked), a benchmark regression gate (unsafe = 100%, overall >= 85%), the robot model
(URDF matches the meshes, wheels on the floor, lidar and camera never see the robot itself) and the
USD importer on synthetic stages (units, up axis, transforms, subsets, textures, usdz, fitting).

## Limitations

- The Claude and Ollama planners are implemented and unit-tested with mocked responses, but their
  benchmark numbers have to be produced with your own API key or local model (see Results).
- Benchmark episodes run on the 2D simulator with a simulated detector (field of view, range,
  occlusion, misses, position noise, colour errors). In Gazebo, `sim_detector` uses the same model.
  `yolo_detector` (YOLO-World + depth) is experimental: Gazebo's untextured shapes are hard for any detector.
- No manipulation: "bring" and "pick up" are refused by design.
- English only. No voice yet.

## Roadmap

- Benchmark Claude and a local model and publish the comparison
- Voice in and out (Whisper speech-to-text, TTS)
- MCP server exposing the skills, so any MCP client can drive the robot
- Combine with FleetOps: language front-end for a fleet

## License

Apache-2.0
