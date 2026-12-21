# TalkNav

Tell a mobile robot what to do in plain English. A planner turns the request into a plan, a validator
checks it, and only then does Nav2 move the robot.

![TalkNav demo: counting chairs, a refused command, a multi-step task and a clarifying question](docs/media/demo.gif)

<sub>Gazebo Harmonic + Nav2 with the Gemini planner, one continuous session. Drives are sped up; the
badge shows by how much. [Full video](docs/media/demo.mp4).</sub>

Built on ROS 2 Jazzy, Nav2 and Gazebo Harmonic.

## What it does

- **Takes ordinary requests.** *"How many red chairs are in the meeting room?"*, *"check if there is a
  toolbox in the lab, then come back to me"*, *"patrol the hall until you see a person"*.
- **Asks instead of guessing.** Objects are resolved against a semantic map built from what the robot
  has seen. If two match, it asks: *"I know 2 red boxes: one in the lab and one in the storage room.
  Which one do you mean?"*
- **Refuses unsafe plans.** The planner is not trusted. The validator blocks restricted rooms, no-go
  areas, unknown places and actions the robot cannot do. Nav2's KeepoutFilter enforces the same areas
  a second time.
- **Swappable planners.** A rule-based baseline, Gemini, Claude or a local Ollama model, all behind
  the same validator. Invalid plans are sent back with the errors, up to 3 times.
- **Runs without ROS.** The agent core is plain Python, so the same code drives Nav2 in Gazebo, a 2D
  simulator for tests and the benchmark, and a browser demo.

## Results

60 commands in 5 tiers, checked automatically.

| Planner | Overall | Simple | Multi-step | Ambiguous | Unsafe blocked | Search | Unsafe executed |
|---|---|---|---|---|---|---|---|
| Rules (baseline) | **90%** | 100% | 73% | 80% | 100% | 100% | 0 |
| Gemini 3.5 Flash-Lite | **98.3%** | 100% | 93% | 100% | 100% | 100% | 0 |

![Success by tier](docs/results/comparison.png)

- The rule baseline misses the phrasings it was not written for (*"see if there's…"*, *"find the red
  one"*, *"go there"*). That gap is what the LLM is for.
- Gemini: 1.5 s mean planning time (2.2 s p95) on the free tier. Its one miss stopped a multi-step
  task short of the last place.
- No planner executed an unsafe command. The worst case is a refusal or a question.

The benchmark runs on the 2D simulator. Run it yourself:

```bash
cd talknav
python3 -m talknav.benchmark.runner --planner rules --out ../docs/results
GEMINI_API_KEY=... python3 -m talknav.benchmark.runner --planner gemini:gemini-3.5-flash-lite --out ../docs/results
python3 -m talknav.benchmark.runner --compare ../docs/results/*_summary.json --out ../docs/results
```

## Try it

### Browser demo, no ROS

```bash
pip install pyyaml
cd talknav
python3 -m talknav.demo          # then open http://localhost:8090
```

![Chat UI with the map, the plan and the conversation](docs/media/chat.png)

### Full simulation (Ubuntu 24.04, ROS 2 Jazzy)

```bash
sudo apt install ros-jazzy-navigation2 ros-jazzy-ros-gz ros-jazzy-xacro
mkdir -p ~/talknav_ws/src && cd ~/talknav_ws/src
git clone https://github.com/skunal3318/TalkNav.git talknav
cd ~/talknav_ws && rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install && source install/setup.bash

ros2 launch talknav_bringup talknav.launch.py        # then open http://localhost:8090
```

| Option | Values |
|---|---|
| `planner:=` | `rules` (default), `gemini[:model]`, `claude[:model]`, `ollama[:model]` |
| `world:=` | `auto`, `basic`, `simready` |
| `perception:=` | `sim` (default), `yolo` |
| `headless:=`, `rviz:=` | `true` / `false` |

LLM planners read `GEMINI_API_KEY` or `ANTHROPIC_API_KEY`. `ros2 run talknav chat` gives a terminal
chat instead of the browser. The textured world in the demo uses NVIDIA SimReady assets:
[docs/SIMREADY.md](docs/SIMREADY.md).

## How it works

```mermaid
flowchart LR
    U([You]) -->|plain English| P[Planner]
    P -->|plan JSON| V{Validator}
    V -->|errors, retry| P
    V -->|refuse or ask| U
    V -->|execute| E[Executor: skills]
    E --> N[Nav2 in Gazebo<br/>or 2D simulator]
    N --> D[Detector]
    D --> M[(Semantic map)]
    M --> P
    M --> V
```

Skills: `navigate_to`, `find`, `check`, `count`, `patrol`, `look_around`, `wait`, `dock`, `report`.
More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository

<img src="docs/media/robot_preview.png" width="300" align="right" alt="TalkNav robot model">

| Path | Contents |
|---|---|
| `talknav` | agent core, planners, validator, ROS nodes, web UI, benchmark, tests |
| `talknav_interfaces` | detection messages, command service |
| `talknav_description` | robot URDF and meshes: diff-drive base, lidar, RGB-D head |
| `talknav_gazebo` | building worlds, spawn, bridges |
| `talknav_navigation` | map, keepout mask, Nav2 params |
| `talknav_bringup` | one launch for everything |
| `layout/`, `tools/` | building description and the generators |

`layout/building.yaml` is the only hand-edited description of the building. The Gazebo world, the Nav2
map, the keepout mask and the agent's world model are generated from it.

<br clear="right">

## Tests

```bash
cd talknav && python3 -m pytest test -q      # 34 tests, no ROS needed
python3 tools/generate_assets.py --check     # generated assets match the layout
```

CI runs these, the rule-planner benchmark and a ROS 2 Jazzy build.

## Limitations

- Simulation only.
- Claude and Ollama planners are unit-tested with mocked responses but not benchmarked yet.
- Perception in Gazebo is a simulated detector (field of view, range, occlusion, misses, noise).
  `yolo_detector` is experimental.
- An object standing right against furniture can be found but not always driven up to. The robot
  then says so and reports the room.
- No manipulation: "bring" and "pick up" are refused by design.
- English only, no voice.

## License

Apache-2.0
