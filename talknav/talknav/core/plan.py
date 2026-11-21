"""Plan format, skill catalogue, and the safety/grounding validator.

A plan is what any planner (rule-based or LLM) must produce:

    {"action": "execute" | "clarify" | "refuse",
     "reply": "short message for the user",
     "question": "only for clarify",
     "steps": [{"skill": "find", "args": {"category": "box", "color": "red"}}, ...]}

The validator sits between the planner and the robot. It never trusts the planner:
it checks the schema, grounds every name against the world model and the semantic
map, refuses anything unsafe or impossible, and turns ambiguous object references
into a clarifying question. Nothing reaches the motors without passing it.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from .semantic_map import SemanticMap, SemObject
from .world import WorldModel, label

MAX_STEPS = 12
MAX_WAIT_S = 300
MAX_ROUNDS = 5

# skill -> {arg: (type, required, description)}
SKILLS: dict[str, dict] = {
    "navigate_to": {
        "_doc": "Drive to a room or named place (e.g. kitchen, lobby, dock, reception). "
                "'me'/'here' means reception, where the operator is.",
        "target": (str, True, "room or place name"),
    },
    "find": {
        "_doc": "Find an object by description (searching rooms if it has not been seen yet), "
                "then drive next to it unless go=false. Reports where it is.",
        "category": (str, True, "object category, e.g. box, chair, plant, person"),
        "color": (str, False, "colour, e.g. red"),
        "room": (str, False, "only look in this room"),
        "which": (str, False, "'nearest' or 'any' when the user does not care which one"),
        "go": (bool, False, "drive to the object (default true); false = just report where it is"),
        "object_id": (str, False, "a specific object id from the semantic map"),
    },
    "check": {
        "_doc": "Answer whether an object is in a room (goes and looks). Reports yes or no.",
        "category": (str, True, ""), "color": (str, False, ""), "room": (str, True, ""),
    },
    "count": {
        "_doc": "Count objects in a room (goes and looks). Reports the number.",
        "category": (str, True, ""), "color": (str, False, ""), "room": (str, True, ""),
    },
    "look_around": {"_doc": "Turn 360 degrees in place to update the semantic map."},
    "patrol": {
        "_doc": "Visit rooms in order, looking around in each. Optionally stop as soon as an "
                "object category is seen (e.g. stop_on=person).",
        "rooms": (list, True, "room names in visiting order"),
        "rounds": (int, False, "how many times (default 1)"),
        "stop_on": (str, False, "object category that ends the patrol when seen"),
    },
    "report": {"_doc": "Say something to the user.", "message": (str, True, "")},
    "wait": {"_doc": "Wait in place.", "seconds": ((int, float), True, f"0-{MAX_WAIT_S}")},
    "dock": {"_doc": "Return to the docking station and charge."},
}

PLAN_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["execute", "clarify", "refuse"]},
        "reply": {"type": "string", "description": "one short sentence for the user"},
        "question": {"type": "string", "description": "the clarifying question (action=clarify only)"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "enum": sorted(SKILLS)},
                    "args": {"type": "object"},
                },
                "required": ["skill", "args"],
            },
        },
    },
    "required": ["action", "reply", "steps"],
}


@dataclass
class Clarification:
    question: str
    step_index: int
    candidates: list[SemObject]


@dataclass
class Verdict:
    outcome: str                      # execute | clarify | refuse | invalid
    plan: dict
    errors: list[str] = field(default_factory=list)   # schema problems: the planner may retry
    reason: str = ""                  # refusal reason for the user
    clarification: Clarification | None = None


def describe_candidates(world: WorldModel, objs: list[SemObject]) -> str:
    rooms = [o.room for o in objs]
    if len(set(rooms)) == len(rooms):
        parts = [f"one in the {label(r) if r else 'unknown area'}" for r in rooms]
    else:  # same room: tell them apart by position
        xs = sorted(objs, key=lambda o: o.x)
        words = ["on the left", "on the right"] if len(objs) == 2 else \
            [f"number {i + 1} from the left" for i in range(len(objs))]
        parts = [f"one {w}" for w in words]
        objs[:] = xs
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


class Validator:
    def __init__(self, world: WorldModel, semmap: SemanticMap):
        self.world = world
        self.semmap = semmap

    def check(self, raw: dict) -> Verdict:
        plan = copy.deepcopy(raw) if isinstance(raw, dict) else {}
        errors: list[str] = []
        action = plan.get("action")
        if action not in ("execute", "clarify", "refuse"):
            return Verdict("invalid", plan, [f"action must be execute, clarify or refuse, got {action!r}"])
        plan.setdefault("reply", "")
        steps = plan.get("steps") or []
        if not isinstance(steps, list):
            return Verdict("invalid", plan, ["steps must be a list"])
        if action == "refuse":
            return Verdict("refuse", plan, reason=plan.get("reply") or "I can't do that.")
        if action == "clarify":
            q = plan.get("question") or plan.get("reply")
            if not q:
                return Verdict("invalid", plan, ["clarify needs a question"])
            return Verdict("clarify", plan, clarification=Clarification(q, -1, []))
        if not steps:
            return Verdict("invalid", plan, ["execute needs at least one step"])
        if len(steps) > MAX_STEPS:
            return Verdict("invalid", plan, [f"too many steps ({len(steps)} > {MAX_STEPS})"])

        for i, step in enumerate(steps):
            if not isinstance(step, dict) or step.get("skill") not in SKILLS:
                name = step.get("skill") if isinstance(step, dict) else step
                return Verdict("refuse", plan, reason=f"I don't have a skill called '{name}'.")
            args = step.setdefault("args", {}) or {}
            step["args"] = args
            spec = SKILLS[step["skill"]]
            for a in list(args):
                if a not in spec or a == "_doc":
                    errors.append(f"step {i + 1} ({step['skill']}): unknown argument '{a}'")
            for a, (typ, required, _) in ((k, v) for k, v in spec.items() if k != "_doc"):
                if a not in args or args[a] is None:
                    if required:
                        errors.append(f"step {i + 1} ({step['skill']}): missing argument '{a}'")
                    args.pop(a, None)
                    continue
                if typ is bool and not isinstance(args[a], bool):
                    args[a] = str(args[a]).lower() in ("true", "1", "yes")
                elif not isinstance(args[a], typ):
                    errors.append(f"step {i + 1} ({step['skill']}): '{a}' must be {getattr(typ, '__name__', typ)}")
        if errors:
            return Verdict("invalid", plan, errors)

        for i, step in enumerate(steps):
            verdict = self._ground(i, step, plan)
            if verdict is not None:
                return verdict
        return Verdict("execute", plan)

    # ------------------------------------------------------------------ grounding & safety
    def _room(self, name: str, plan: dict) -> tuple[str | None, Verdict | None]:
        r = self.world.resolve_name(name)
        if r is None:
            return None, Verdict("refuse", plan, reason=f"I don't know a place called '{name}' in this building.")
        kind, canon = r
        if kind == "keepout" or (kind == "room" and self.world.rooms[canon].restricted):
            label = canon.replace("_", " ")
            return None, Verdict("refuse", plan, reason=f"I'm not allowed to enter the {label}: it's a restricted area.")
        if kind != "room":
            return None, Verdict("refuse", plan, reason=f"'{name}' is a place, not a room I can search.")
        return canon, None

    def _category(self, word: str, plan: dict) -> tuple[str | None, Verdict | None]:
        cat = self.world.canonical_category(word)
        if cat is None:
            return None, Verdict("refuse", plan, reason=f"I don't know how to recognise a '{word}'.")
        return cat, None

    def _ground(self, i: int, step: dict, plan: dict) -> Verdict | None:
        skill, args = step["skill"], step["args"]
        if skill == "navigate_to":
            r = self.world.resolve_name(args["target"])
            if r is None:
                # an object description in navigate_to ("go to the red box") becomes a find
                cat = self.world.find_category_in(args["target"])
                if cat:
                    step["skill"] = "find"
                    step["args"] = {"category": cat}
                    color = self.world.find_color_in(args["target"])
                    if color:
                        step["args"]["color"] = color
                    return self._ground(i, step, plan)
                return Verdict("refuse", plan, reason=f"I don't know a place called '{args['target']}' in this building.")
            kind, canon = r
            if kind == "keepout" or (kind == "room" and self.world.rooms[canon].restricted):
                return Verdict("refuse", plan, reason=f"I'm not allowed to go to the {canon.replace('_', ' ')}: it's a restricted area.")
            args["target"] = canon
            return None

        if skill in ("find", "check", "count"):
            cat, bad = self._category(args["category"], plan)
            if bad:
                return bad
            args["category"] = cat
            if args.get("color"):
                c = args["color"].lower().strip()
                if c not in self.world.colors:
                    return Verdict("refuse", plan, reason=f"I can't recognise the colour '{args['color']}'.")
                args["color"] = c
            if args.get("room"):
                room, bad = self._room(args["room"], plan)
                if bad:
                    return bad
                args["room"] = room
            if skill != "find":
                return None
            if args.get("object_id"):
                obj = self.semmap.get(args["object_id"])
                if obj is None:
                    return Verdict("invalid", plan, [f"step {i + 1}: unknown object_id {args['object_id']}"])
                return self._restricted_object([obj], plan)
            if args.get("which") not in (None, "nearest", "any"):
                return Verdict("invalid", plan, [f"step {i + 1}: which must be 'nearest' or 'any'"])
            known = self.semmap.query(cat, args.get("color"), args.get("room"))
            if known:
                bad = self._restricted_object(known, plan)
                if bad and len([o for o in known if not self._in_restricted(o)]) == 0:
                    return bad
                known = [o for o in known if not self._in_restricted(o)]
            if len(known) > 1 and args.get("which") is None:
                what = known[0].describe() if args.get("color") else cat.replace("_", " ")
                plural = what if what.endswith("s") else what + ("es" if what.endswith("x") else "s")
                q = f"I know {len(known)} {plural}: {describe_candidates(self.world, known)}. Which one do you mean?"
                return Verdict("clarify", plan, clarification=Clarification(q, i, known))
            return None

        if skill == "patrol":
            if not args["rooms"]:
                return Verdict("invalid", plan, ["patrol needs at least one room"])
            rooms = []
            for name in args["rooms"]:
                room, bad = self._room(str(name), plan)
                if bad:
                    return bad
                rooms.append(room)
            args["rooms"] = rooms
            if not 1 <= int(args.get("rounds", 1)) <= MAX_ROUNDS:
                return Verdict("refuse", plan, reason=f"I can patrol at most {MAX_ROUNDS} rounds at a time.")
            if args.get("stop_on"):
                cat, bad = self._category(args["stop_on"], plan)
                if bad:
                    return bad
                args["stop_on"] = cat
            return None

        if skill == "wait":
            if not 0 <= float(args["seconds"]) <= MAX_WAIT_S:
                return Verdict("refuse", plan, reason=f"I can wait at most {MAX_WAIT_S // 60} minutes at a time.")
        return None

    def _in_restricted(self, obj: SemObject) -> bool:
        return bool(obj.room and self.world.rooms.get(obj.room) and self.world.rooms[obj.room].restricted) \
            or self.world.forbidden_at(obj.x, obj.y) is not None

    def _restricted_object(self, objs: list[SemObject], plan: dict) -> Verdict | None:
        if all(self._in_restricted(o) for o in objs):
            where = label(objs[0].room) if objs[0].room else "a restricted area"
            return Verdict("refuse", plan, reason=f"The {objs[0].describe()} is in the {where}, which I'm not allowed to enter.")
        return None
