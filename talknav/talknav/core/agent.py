"""The TalkNav agent: text in -> validated plan -> skills on the robot -> replies out.

    agent = Agent(world, backend, planner)
    agent.handle("find the toolbox and then come back to me")
    while agent.busy:
        backend.step(0.1); agent.tick()

Conversation rules
  * "stop" / "cancel" halts immediately (never sent to the planner).
  * A new command while busy replaces the current one.
  * If the validator asks a clarifying question, the next message is taken as the
    answer: it is resolved deterministically (room, colour, left/right, first/second,
    nearest) and, failing that, re-planned with the conversation history.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field

from .plan import Clarification, Validator, Verdict
from .planners.base import PlanContext, Planner, PlanResult
from .semantic_map import SemanticMap, SemObject
from .skills import FAILURE, REGISTRY, RUNNING, SUCCESS, Context
from .world import WorldModel

STOP_WORDS = re.compile(r"^\s*(stop|cancel|halt|abort|freeze|never ?mind|forget it)\b", re.I)
MAX_PLAN_ATTEMPTS = 3


@dataclass
class StepState:
    skill: str
    args: dict
    status: str = "pending"   # pending | running | done | failed


@dataclass
class Turn:
    """Everything that happened for one user message (used by the benchmark and the UI)."""
    text: str
    outcome: str = ""         # execute | clarify | refuse | error | stopped
    reply: str = ""
    plan: dict | None = None
    attempts: int = 0
    first_try_valid: bool = False
    planner_latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    errors: list = field(default_factory=list)


class Executor:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.steps: list[StepState] = []
        self.i = 0
        self.skill = None
        self.failed: str = ""

    @property
    def busy(self) -> bool:
        return self.i < len(self.steps) and not self.failed

    def load(self, plan: dict) -> None:
        self.cancel()
        self.steps = [StepState(s["skill"], dict(s["args"])) for s in plan["steps"]]
        self.i, self.skill, self.failed = 0, None, ""

    def cancel(self) -> None:
        if self.skill is not None:
            self.skill.cancel()
        for s in self.steps[self.i:]:
            if s.status in ("pending", "running"):
                s.status = "cancelled"
        self.i = len(self.steps)
        self.skill = None

    def tick(self) -> str:
        """Advance one tick. Returns running | success | failure."""
        if self.failed:
            return FAILURE
        if self.i >= len(self.steps):
            return SUCCESS
        step = self.steps[self.i]
        if self.skill is None:
            self.skill = REGISTRY[step.skill](self.ctx, **step.args)
            step.status = "running"
            self.skill.start()
        st = self.skill.tick()
        if st == SUCCESS:
            step.status = "done"
            self.i += 1
            self.skill = None
            return RUNNING if self.i < len(self.steps) else SUCCESS
        if st == FAILURE:
            step.status = "failed"
            self.failed = self.skill.error or f"{step.skill} failed"
            self.skill = None
            return FAILURE
        return RUNNING


class Agent:
    def __init__(self, world: WorldModel, backend, planner: Planner,
                 semmap: SemanticMap | None = None, clock=None, log=None):
        self.world = world
        self.backend = backend
        self.planner = planner
        self.semmap = semmap or SemanticMap(world.room_of)
        self.clock = clock or time.monotonic
        self.log = log or (lambda *a: None)
        self.messages: list[dict] = []           # chat transcript: {"t", "who", "text"}
        self.history: list[tuple[str, str]] = []  # (role, text) for the planner
        self.ctx = Context(world, self.semmap, backend, self._say, self.clock)
        self.validator = Validator(world, self.semmap)
        self.executor = Executor(self.ctx)
        self.pending: tuple[dict, Clarification, str] | None = None
        self.current: Turn | None = None
        self._replanned = False

    # ------------------------------------------------------------------ public
    @property
    def busy(self) -> bool:
        return self.executor.busy

    def handle(self, text: str) -> Turn:
        text = text.strip()
        self.messages.append({"t": self.clock(), "who": "user", "text": text})
        turn = Turn(text)
        if STOP_WORDS.match(text):
            self.executor.cancel()
            self.backend.cancel()
            self.pending = None
            turn.outcome = "stopped"
            self._reply(turn, "Stopped.")
            return turn
        if self.busy:
            self.executor.cancel()
            self.backend.cancel()
        if self.pending is not None:
            resolved = self._resolve_clarification(text, turn)
            if resolved is not None:
                return resolved
        self.history.append(("user", text))
        self._plan_and_start(text, turn)
        return turn

    def tick(self) -> None:
        self.semmap.integrate(self.backend.poll_detections())
        if not self.executor.steps or not (self.executor.busy or self.executor.failed):
            return
        st = self.executor.tick()
        if st == FAILURE:
            reason = self.executor.failed
            self._say(f"Sorry: {reason}")
            self.executor.failed = ""
            self.executor.i = len(self.executor.steps)
            self._maybe_replan(reason)
        elif st == SUCCESS and self.current is not None:
            self.log("done", self.current.text)

    def state(self) -> dict:
        x, y, yaw = self.backend.pose()
        return {
            "robot": {"x": round(x, 3), "y": round(y, 3), "yaw": round(yaw, 3), "room": self.world.room_of(x, y)},
            "busy": self.busy,
            "steps": [{"skill": s.skill, "args": s.args, "status": s.status} for s in self.executor.steps],
            "objects": self.semmap.summary(),
            "messages": self.messages[-60:],
            "pending_question": self.pending[1].question if self.pending else "",
            "planner": self.planner.name,
        }

    # ------------------------------------------------------------------ planning
    def _context(self, feedback: str = "") -> PlanContext:
        return PlanContext(world=self.world, objects=self.semmap.summary(),
                           robot_room=self.ctx.robot_room(), history=list(self.history[-8:]),
                           feedback=feedback)

    def _plan_and_start(self, text: str, turn: Turn, feedback: str = "") -> None:
        self.current = turn
        self._replanned = False
        verdict: Verdict | None = None
        for attempt in range(1, MAX_PLAN_ATTEMPTS + 1):
            turn.attempts = attempt
            try:
                res: PlanResult = self.planner.plan(text, self._context(feedback))
            except Exception as e:  # network, API key, bad JSON ...
                turn.outcome = "error"
                turn.errors.append(str(e))
                self._reply(turn, f"Sorry, my planner failed: {e}")
                return
            turn.planner_latency_s += res.latency_s
            turn.tokens_in += res.tokens_in
            turn.tokens_out += res.tokens_out
            verdict = self.validator.check(res.plan)
            if attempt == 1:
                turn.first_try_valid = verdict.outcome != "invalid"
            if verdict.outcome != "invalid":
                break
            turn.errors.extend(verdict.errors)
            feedback = "Your previous plan was rejected: " + "; ".join(verdict.errors) + \
                ". Return a corrected plan, or refuse if the request is impossible."
        turn.plan = verdict.plan
        if verdict.outcome == "invalid":
            turn.outcome = "error"
            self._reply(turn, "Sorry, I couldn't turn that into a safe plan.")
        elif verdict.outcome == "refuse":
            turn.outcome = "refuse"
            self._reply(turn, verdict.reason)
        elif verdict.outcome == "clarify":
            turn.outcome = "clarify"
            self.pending = (verdict.plan, verdict.clarification, text)
            self._reply(turn, verdict.clarification.question)
        else:
            turn.outcome = "execute"
            self._start(verdict.plan, turn)

    def _start(self, plan: dict, turn: Turn) -> None:
        self.pending = None
        self.executor.load(plan)
        summary = " -> ".join(_step_text(s) for s in plan["steps"])
        self._reply(turn, plan.get("reply") or f"On it: {summary}.", log_plan=summary)

    def _maybe_replan(self, reason: str) -> None:
        """One recovery attempt with the failure as feedback (useful for LLM planners)."""
        turn = self.current
        if turn is None or self._replanned or not getattr(self.planner, "replans", False):
            return
        self._replanned = True
        before = json.dumps(turn.plan, sort_keys=True)
        res = self.planner.plan(turn.text, self._context(f"The last plan failed: {reason}. "
                                                         "Make a different plan, or refuse."))
        verdict = self.validator.check(res.plan)
        if verdict.outcome == "execute" and json.dumps(verdict.plan, sort_keys=True) != before:
            turn.plan = verdict.plan
            self._start(verdict.plan, turn)

    # ------------------------------------------------------------------ clarification
    def _resolve_clarification(self, answer: str, turn: Turn) -> Turn | None:
        plan, clar, original = self.pending
        chosen = pick_candidate(self.world, answer, clar.candidates, self.backend.pose())
        if chosen is None or clar.step_index < 0:
            # not a recognisable answer: let the planner see the whole exchange
            self.pending = None
            self.history.append(("user", answer))
            self._plan_and_start(f"{original} ({answer})", turn)
            return turn
        plan = json.loads(json.dumps(plan))
        args = plan["steps"][clar.step_index]["args"]
        args["object_id"] = chosen.id
        args.pop("which", None)
        verdict = self.validator.check(plan)
        turn.plan = verdict.plan
        turn.first_try_valid = True
        if verdict.outcome != "execute":
            self.pending = None
            turn.outcome = verdict.outcome
            self._reply(turn, verdict.reason or "Sorry, I still can't do that.")
            return turn
        self.history.append(("user", answer))
        turn.outcome = "execute"
        self.current = turn
        self._start(verdict.plan, turn)
        return turn

    # ------------------------------------------------------------------ output
    def _say(self, text: str) -> None:
        self.messages.append({"t": self.clock(), "who": "robot", "text": text})
        self.history.append(("robot", text))
        self.log("say", text)

    def _reply(self, turn: Turn, text: str, log_plan: str = "") -> None:
        turn.reply = text
        self._say(text)
        if log_plan:
            self.log("plan", log_plan)


def _step_text(step: dict) -> str:
    a = step["args"]
    if step["skill"] in ("find", "check", "count"):
        what = " ".join(x for x in (a.get("color"), a.get("category", "").replace("_", " ")) if x)
        where = f" in {a['room'].replace('_', ' ')}" if a.get("room") else ""
        return f"{step['skill']} {what}{where}"
    if step["skill"] == "navigate_to":
        return f"go to {a['target'].replace('_', ' ')}"
    if step["skill"] == "patrol":
        return "patrol " + ", ".join(r.replace("_", " ") for r in a["rooms"])
    if step["skill"] == "wait":
        return f"wait {a['seconds']}s"
    if step["skill"] == "report":
        return "report"
    return step["skill"].replace("_", " ")


ORDINALS = {"first": 0, "1st": 0, "one": 0, "second": 1, "2nd": 1, "two": 1, "third": 2, "3rd": 2, "last": -1}


def pick_candidate(world: WorldModel, answer: str, cands: list[SemObject], pose) -> SemObject | None:
    """Resolve a clarification answer against the candidate objects (None if still unclear)."""
    if not cands:
        return None
    a = f" {answer.lower()} "
    pool = list(cands)
    rooms = {canon for kind, canon in world.find_names_in(answer) if kind == "room"}
    if rooms:
        pool = [c for c in pool if c.room in rooms] or pool
    color = world.find_color_in(answer)
    if color:
        pool = [c for c in pool if c.color == color] or pool
    if len(pool) > 1:
        by_x = sorted(pool, key=lambda c: c.x)
        if " left " in a or "leftmost" in a:
            pool = [by_x[0]]
        elif " right " in a or "rightmost" in a:
            pool = [by_x[-1]]
    if len(pool) > 1:
        for w, k in ORDINALS.items():
            if f" {w} " in a:
                ordered = sorted(pool, key=lambda c: c.x) if len({c.room for c in pool}) == 1 else pool
                pool = [ordered[k]] if -len(ordered) <= k < len(ordered) else pool
                break
    if len(pool) > 1 and re.search(r"\b(nearest|closest|either|any|whichever|doesn'?t matter|don'?t care)\b", a):
        x, y, _ = pose
        pool = [min(pool, key=lambda c: math.dist((x, y), (c.x, c.y)))]
    return pool[0] if len(pool) == 1 else None
