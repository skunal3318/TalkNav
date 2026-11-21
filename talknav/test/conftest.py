import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

from talknav.core import Agent, SimBackend, WorldModel  # noqa: E402
from talknav.core.semantic_map import Detection, SemanticMap  # noqa: E402


@pytest.fixture(scope="session")
def world():
    return WorldModel.from_yaml(PKG / "config" / "world.yaml")


@pytest.fixture
def known_map(world):
    """A semantic map that already knows every object (ground truth positions)."""
    m = SemanticMap(world.room_of)
    m.integrate([Detection(o["category"], o["color"], *o["pos"]) for o in world.objects])
    return m


def run(agent, backend, limit=900.0):
    t0 = backend.t
    while agent.busy and backend.t - t0 < limit:
        backend.step(0.1)
        agent.tick()


def make_agent(world, planner, semmap=None, seed=1):
    be = SimBackend(world, seed=seed)
    return Agent(world, be, planner, semmap=semmap, clock=lambda: be.t), be
