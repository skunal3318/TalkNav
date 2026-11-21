"""No-ROS demo: talk to the simulated robot in your browser.

    python3 -m talknav.demo                         # rule-based planner, no API key needed
    ANTHROPIC_API_KEY=... python3 -m talknav.demo --planner claude
    python3 -m talknav.demo --planner ollama:qwen2.5:7b-instruct
    # open http://localhost:8090
"""
from __future__ import annotations

import argparse
import threading
import time

import yaml

from .core import Agent, SimBackend, WorldModel
from .core.planners import make_planner
from .paths import default_world
from .web.server import ChatServer


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--planner", default="rules")
    ap.add_argument("--speedup", type=float, default=2.0, help="simulated seconds per real second")
    ap.add_argument("--explored", action="store_true", help="start with a fully explored semantic map")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--world", default=default_world())
    args = ap.parse_args(argv)

    with open(args.world) as f:
        world_data = yaml.safe_load(f)
    world = WorldModel(world_data)
    semmap = None
    if args.explored:
        from .benchmark.runner import explore
        semmap = explore(world, seed=1)
    backend = SimBackend(world, seed=1)
    agent = Agent(world, backend, make_planner(args.planner), semmap=semmap, clock=lambda: backend.t)
    lock = threading.Lock()

    def state():
        with lock:
            s = agent.state()
            s["trail"] = backend.trail[-400:]
            return s

    def command(text):
        # planning may call an LLM: do it outside the sim lock so the robot keeps moving
        with lock:
            turn = agent.handle(text)
        return {"ok": True, "outcome": turn.outcome, "reply": turn.reply}

    server = ChatServer(world_data, state, command, port=args.port)
    server.start()
    print(f"TalkNav demo ({agent.planner.name}). Open http://localhost:{args.port}")
    dt = 0.1
    try:
        while True:
            t0 = time.time()
            with lock:
                backend.step(dt)
                agent.tick()
            time.sleep(max(0.0, dt / args.speedup - (time.time() - t0)))
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
