"""Robot skills: small, tick-driven state machines on top of a RobotBackend.

Each skill is started once, then ticked (10 Hz) until it returns SUCCESS or FAILURE.
Skills never block, so the same code runs in the simulator, in tests, and inside a
ROS timer callback driving Nav2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from . import backend as B
from .semantic_map import SemanticMap, SemObject
from .world import WorldModel, label

RUNNING, SUCCESS, FAILURE = "running", "success", "failure"
FULL_TURN = 2 * math.pi


@dataclass
class Context:
    world: WorldModel
    semmap: SemanticMap
    backend: B.RobotBackend
    say: Callable[[str], None]
    now: Callable[[], float]
    memory: dict = field(default_factory=dict)
    visited: list = field(default_factory=list)   # rooms entered, in order (for reports/benchmark)

    def robot_room(self) -> str | None:
        x, y, _ = self.backend.pose()
        return self.world.room_of(x, y)


def a(word: str) -> str:
    return ("an " if word[:1].lower() in "aeiou" else "a ") + word


def plural(word: str, n: int) -> str:
    if n == 1:
        return word
    if word.endswith(("x", "s", "ch")):
        return word + "es"
    return word + "s"


class Skill:
    name = "skill"

    def __init__(self, ctx: Context, **args):
        self.ctx = ctx
        self.args = args
        self.error = ""

    def start(self) -> None: ...

    def tick(self) -> str:
        return SUCCESS

    def cancel(self) -> None:
        self.ctx.backend.cancel()

    def fail(self, msg: str) -> str:
        self.error = msg
        return FAILURE


class _Motion:
    """Helper: issue one backend motion and report when it finishes."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.active = False

    def go(self, x, y, yaw=None):
        self.ctx.backend.navigate(x, y, yaw)
        self.active = True

    def turn(self, angle=FULL_TURN):
        self.ctx.backend.spin(angle)
        self.active = True

    def poll(self) -> str:
        st = self.ctx.backend.status()
        if st == B.SUCCEEDED:
            self.active = False
            return SUCCESS
        if st == B.FAILED:
            self.active = False
            return FAILURE
        return RUNNING


def _note_room(ctx: Context) -> None:
    r = ctx.robot_room()
    if r and (not ctx.visited or ctx.visited[-1] != r):
        ctx.visited.append(r)


class NavigateTo(Skill):
    name = "navigate_to"

    def start(self):
        kind, canon = self.ctx.world.resolve_name(self.args["target"])
        self.t = self.ctx.world.target_for(kind, canon)
        self.m = _Motion(self.ctx)
        self.m.go(self.t.x, self.t.y, self.t.yaw)

    def tick(self):
        _note_room(self.ctx)
        st = self.m.poll()
        if st == SUCCESS:
            self.ctx.say(f"I'm at the {label(self.t.name)}.")
        elif st == FAILURE:
            return self.fail(f"I couldn't reach the {label(self.t.name)}.")
        return st


class Dock(NavigateTo):
    name = "dock"

    def start(self):
        self.args["target"] = "dock"
        super().start()

    def tick(self):
        _note_room(self.ctx)
        st = self.m.poll()
        if st == SUCCESS:
            self.ctx.say("Docked and charging.")
        elif st == FAILURE:
            return self.fail("I couldn't reach the dock.")
        return st


class LookAround(Skill):
    name = "look_around"

    def start(self):
        self.m = _Motion(self.ctx)
        self.m.turn()

    def tick(self):
        st = self.m.poll()
        if st == FAILURE:
            return self.fail("I couldn't turn around.")
        return st


class _RoomSurvey:
    """Go to a room's viewpoint (if not already in the room) and turn 360 degrees."""

    def __init__(self, ctx: Context, room: str):
        self.ctx, self.room = ctx, room
        self.m = _Motion(ctx)
        r = ctx.world.rooms[room]
        x, y, _ = ctx.backend.pose()
        if ctx.robot_room() == room and math.dist((x, y), r.view) < 2.0:
            self.phase = "turn"
            self.m.turn()
        else:
            self.phase = "drive"
            self.m.go(*r.view)

    def tick(self) -> str:
        _note_room(self.ctx)
        st = self.m.poll()
        if st == FAILURE:
            return FAILURE
        if st == SUCCESS and self.phase == "drive":
            self.phase = "turn"
            self.m.turn()
            return RUNNING
        return st


class Find(Skill):
    """Find an object: use the semantic map, else search room by room, then approach."""
    name = "find"

    def start(self):
        a = self.args
        self.category, self.color, self.room = a["category"], a.get("color"), a.get("room")
        self.go = a.get("go", True)
        self.what = f"{self.color + ' ' if self.color else ''}{label(self.category)}"
        self.searched: list[str] = []
        self.survey: _RoomSurvey | None = None
        self.m = _Motion(self.ctx)
        self.target: SemObject | None = None
        if a.get("object_id"):
            self.target = self.ctx.semmap.get(a["object_id"])
        else:
            self.target = self._best_known()
        if self.target is not None:
            self._found()
        else:
            self.queue = [self.room] if self.room else [
                r for r, room in self.ctx.world.rooms.items() if not room.restricted]
            self.phase = "search"
            self._next_room()

    def _matches(self) -> list[SemObject]:
        objs = self.ctx.semmap.query(self.category, self.color, self.room)
        return [o for o in objs if not self.ctx.world.forbidden_at(o.x, o.y)]

    def _best_known(self) -> SemObject | None:
        objs = self._matches()
        if not objs:
            return None
        x, y, _ = self.ctx.backend.pose()
        return min(objs, key=lambda o: (math.dist((x, y), (o.x, o.y)), o.id))

    def _next_room(self) -> None:
        if not self.queue:
            self.survey = None
            return
        x, y, _ = self.ctx.backend.pose()
        here = self.ctx.robot_room()
        self.queue.sort(key=lambda r: (r != here, self.ctx.world.path_length((x, y), self.ctx.world.rooms[r].view)))
        room = self.queue.pop(0)
        self.searched.append(room)
        self.survey = _RoomSurvey(self.ctx, room)

    def _found(self) -> None:
        o = self.target
        self.ctx.memory["last_found"] = o
        where = f"in the {label(o.room)}" if o.room else "nearby"
        if not self.go:
            self.phase = "done"
            self.ctx.say(f"The {o.describe()} is {where}.")
            return
        x, y, _ = self.ctx.backend.pose()
        ap = self.ctx.world.approach_point(o.x, o.y, (x, y))
        if ap is None:
            self.phase = "unreachable"
            return
        self.phase = "approach"
        self.aimed_at = (o.x, o.y)
        self.m.go(*ap)

    def _found_quiet(self) -> None:
        x, y, _ = self.ctx.backend.pose()
        o = self.target
        ap = self.ctx.world.approach_point(o.x, o.y, (x, y))
        if ap is None:
            self.phase = "unreachable"
            return
        self.aimed_at = (o.x, o.y)
        self.m.go(*ap)

    def tick(self):
        if self.phase == "search":
            hit = self._best_known()
            if hit is not None:
                self.ctx.backend.cancel()
                self.target = hit
                self._found()
                return RUNNING
            if self.survey is None:
                rooms = ", ".join(f"the {label(r)}" for r in self.searched)
                return self.fail(f"I searched {rooms} but couldn't find {a(self.what)}.")
            st = self.survey.tick()
            if st != RUNNING:
                self._next_room()
            return RUNNING
        if self.phase == "approach":
            _note_room(self.ctx)
            o = self.target
            if math.dist(self.aimed_at, (o.x, o.y)) > 0.4:   # estimate improved: re-aim
                self.ctx.backend.cancel()
                self._found_quiet()
                return RUNNING
            st = self.m.poll()
            if st == SUCCESS:
                o = self.target
                self.ctx.say(f"Found the {o.describe()} in the {label(o.room)}." if o.room
                             else f"Found the {o.describe()}.")
            elif st == FAILURE:
                return self.fail(f"I found the {self.what} but couldn't get to it.")
            return st
        if self.phase == "unreachable":
            return self.fail(f"I can see the {self.what} but there is no safe way to reach it.")
        return SUCCESS


class _LookInRoom(Skill):
    """Shared by check and count: survey the room, then answer from the semantic map."""

    def start(self):
        a = self.args
        self.category, self.color, self.room = a["category"], a.get("color"), a["room"]
        self.what = f"{self.color + ' ' if self.color else ''}{label(self.category)}"
        self.survey = _RoomSurvey(self.ctx, self.room)

    def tick(self):
        st = self.survey.tick()
        if st == FAILURE:
            return self.fail(f"I couldn't get into the {label(self.room)}.")
        if st == SUCCESS:
            self.answer(self.ctx.semmap.query(self.category, self.color, self.room))
        return st


class Check(_LookInRoom):
    name = "check"

    def answer(self, objs):
        if objs:
            self.ctx.memory["last_found"] = objs[0]
            self.ctx.say(f"Yes, there is {a(self.what)} in the {label(self.room)}.")
        else:
            self.ctx.say(f"No, I don't see {a(self.what)} in the {label(self.room)}.")


class Count(_LookInRoom):
    name = "count"

    def answer(self, objs):
        n = len(objs)
        words = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
        self.ctx.memory["last_count"] = n
        self.ctx.say(f"I count {words.get(n, n)} {plural(self.what, n)} in the {label(self.room)} ({n}).")


class Patrol(Skill):
    name = "patrol"

    def start(self):
        self.points: list[tuple[str, tuple[float, float]]] = []
        for _ in range(int(self.args.get("rounds", 1))):
            for r in self.args["rooms"]:
                room = self.ctx.world.rooms[r]
                for p in (room.patrol or [room.view]):
                    self.points.append((r, p))
        self.stop_on = self.args.get("stop_on")
        self.t0 = self.ctx.now()
        self.m = _Motion(self.ctx)
        self.phase = None
        self._next()

    def _next(self):
        if not self.points:
            self.phase = "done"
            return
        _, p = self.points.pop(0)
        self.phase = "drive"
        self.m.go(*p)

    def _spotted(self) -> SemObject | None:
        if not self.stop_on:
            return None
        for o in self.ctx.semmap.query(self.stop_on):
            if o.last_seen >= self.t0:
                return o
        return None

    def tick(self):
        _note_room(self.ctx)
        seen = self._spotted()
        if seen is not None:
            self.ctx.backend.cancel()
            self.ctx.memory["last_found"] = seen
            self.ctx.say(f"I see {a(seen.describe())} in the {label(seen.room or 'area')}. Stopping the patrol.")
            return SUCCESS
        if self.phase == "done":
            if self.stop_on:
                self.ctx.say(f"Patrol finished. I didn't see any {plural(label(self.stop_on), 2)}.")
            else:
                self.ctx.say("Patrol finished.")
            return SUCCESS
        st = self.m.poll()
        if st == FAILURE:
            return self.fail("I couldn't reach a patrol point.")
        if st == SUCCESS:
            if self.phase == "drive":
                self.phase = "turn"
                self.m.turn()
            else:
                self._next()
        return RUNNING


class Report(Skill):
    name = "report"

    def tick(self):
        msg = str(self.args["message"])
        o = self.ctx.memory.get("last_found")
        fields = {"room": label(o.room) if o and o.room else "unknown",
                  "object": o.describe() if o else "it",
                  "count": self.ctx.memory.get("last_count", "")}
        try:
            msg = msg.format(**fields)
        except (KeyError, IndexError, ValueError):
            pass
        self.ctx.say(msg)
        return SUCCESS


class Wait(Skill):
    name = "wait"

    def start(self):
        self.until = self.ctx.now() + float(self.args["seconds"])

    def tick(self):
        return SUCCESS if self.ctx.now() >= self.until else RUNNING


REGISTRY: dict[str, type[Skill]] = {s.name: s for s in
                                    (NavigateTo, Dock, LookAround, Find, Check, Count, Patrol, Report, Wait)}
