"""Planner interface. A planner turns one user message into a plan dict (see core/plan.py).

Planners are untrusted: whatever they return goes through the Validator before the
robot moves, so a planner can be swapped (rules, Claude, a local Ollama model, a
scripted test double) without changing anything about safety.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..world import WorldModel


@dataclass
class PlanContext:
    world: WorldModel
    objects: list[dict]                   # semantic map summary
    robot_room: str | None
    history: list[tuple[str, str]] = field(default_factory=list)   # (role, text)
    feedback: str = ""                    # validator errors / failure from a previous attempt


@dataclass
class PlanResult:
    plan: dict
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    raw: str = ""


class Planner:
    name = "planner"
    replans = False   # whether a failed plan is worth re-planning (deterministic planners: no)

    def plan(self, text: str, ctx: PlanContext) -> PlanResult:
        raise NotImplementedError


class ScriptedPlanner(Planner):
    """Test double: returns queued plans in order."""
    name = "scripted"

    def __init__(self, plans: list[dict]):
        self.plans = list(plans)
        self.calls: list[tuple[str, PlanContext]] = []

    def plan(self, text, ctx):
        self.calls.append((text, ctx))
        return PlanResult(self.plans.pop(0) if self.plans else {"action": "refuse", "reply": "no plan", "steps": []})
