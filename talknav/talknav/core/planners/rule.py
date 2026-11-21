"""Rule-based planner: a keyword grammar, no LLM.

It is the baseline the LLM planners are measured against, and the fallback when no
model is available. It understands direct phrasings ("go to the kitchen", "find the
red box in the lab", "how many chairs are in the meeting room") and fails on
paraphrase, pronouns and anything it was not written for -- which is the point of
comparing it with an LLM.
"""
from __future__ import annotations

import re
import time

from .base import PlanContext, Planner, PlanResult

POLITE = re.compile(r"\b(please|could you|can you|would you|will you|i want you to|i need you to|"
                    r"i'd like you to|robot|hey|ok|okay)\b[,]?", re.I)
SPLIT = re.compile(r"\s*(?:,?\s*and then\s+|,?\s*then\s+|;\s*|\.\s+|,\s*after that\s+|\s+after that\s+)", re.I)
VERB_AND = re.compile(r"\s+and\s+(?=(go|head|drive|find|look|search|come|return|check|count|wait|patrol|"
                      r"tell|say|dock|visit|locate|move)\b)", re.I)
CANT = re.compile(r"\b(pick( it)? up|grab|lift|carry|bring|fetch|open|close|push|pull|shove|climb|jump|"
                  r"press|switch on|switch off|turn on|turn off|unlock|throw|hit|kick|ram|deliver)\b", re.I)
NUMBER = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10, "thirty": 30, "a": 1}


class RulePlanner(Planner):
    name = "rules"

    def plan(self, text: str, ctx: PlanContext) -> PlanResult:
        t0 = time.perf_counter()
        plan = self._plan(text, ctx)
        return PlanResult(plan, latency_s=time.perf_counter() - t0)

    # ------------------------------------------------------------------
    def _plan(self, text: str, ctx: PlanContext) -> dict:
        clean = POLITE.sub(" ", text.strip().rstrip("?!. ")).strip(" ,")
        m = CANT.search(clean)
        if m:
            return refuse(f"I can't {m.group(1).lower()} things: I'm a mobile robot without an arm.")
        clauses = []
        for part in SPLIT.split(clean):
            clauses.extend(p for p in VERB_AND.split(part) if p and not VERB_AND.fullmatch(" and " + p))
        clauses = [c.strip(" ,") for c in clauses if c and c.strip(" ,") and c.lower() not in
                   ("go", "head", "drive", "find", "look", "search", "come", "return", "check", "count",
                    "wait", "patrol", "tell", "say", "dock", "visit", "locate", "move")]
        steps = []
        for c in clauses:
            step = self._clause(c, ctx, steps)
            if step is None:
                continue
            if step.get("refuse"):
                return refuse(step["refuse"])
            steps.append(step)
        if not steps:
            return refuse(f"Sorry, I didn't understand '{text}'.")
        return {"action": "execute", "reply": "", "steps": steps}

    def _clause(self, c: str, ctx: PlanContext, previous: list) -> dict | None:
        w = ctx.world
        low = c.lower()
        desc = self._description(c, ctx)

        if re.search(r"\b(tell|let) me\b|\bsay\b|\breport\b", low):
            if previous and previous[-1]["skill"] in ("find", "check", "count"):
                return None  # those skills already report
            msg = re.sub(r"^.*?\b(tell me|let me know|say|report)\b\s*", "", c, flags=re.I)
            return {"skill": "report", "args": {"message": msg or "Done."}}
        if re.search(r"\b(dock|charge|recharge|go home|charging station)\b", low) or \
                re.fullmatch(r"(go )?(back )?(to )?(the )?(dock|base|charger)", low) or \
                re.search(r"\breturn to (the )?(dock|base|charger)\b", low):
            return {"skill": "dock", "args": {}}
        if re.search(r"\b(come back|come here|come to me|return|get back)\b", low):
            names = [n for n in w.find_names_in(c)]
            if names and not re.search(r"\b(to me|here)\b", low):
                return {"skill": "navigate_to", "args": {"target": names[0][1]}}
            return {"skill": "navigate_to", "args": {"target": "reception"}}
        if re.search(r"\blook around\b|\bscan\b|\bturn around\b", low):
            return {"skill": "look_around", "args": {}}
        m = re.search(r"\bwait(?: for)? (\d+|\w+) (second|sec|minute|min)s?\b", low)
        if m:
            n = int(m.group(1)) if m.group(1).isdigit() else NUMBER.get(m.group(1), 0)
            return {"skill": "wait", "args": {"seconds": n * (60 if m.group(2).startswith("min") else 1)}}
        if re.search(r"\bpatrol\b", low):
            rooms = [n for kind, n in w.find_names_in(c) if kind in ("room", "keepout")]
            if not rooms:
                return {"refuse": "Which rooms should I patrol?"}
            args = {"rooms": rooms}
            m = re.search(r"\b(twice|two times|three times|(\d) times)\b", low)
            if m:
                args["rounds"] = 2 if m.group(1) in ("twice", "two times") else 3 if m.group(1) == "three times" \
                    else int(m.group(2))
            m = re.search(r"\buntil you (see|find|spot) (.*)$", low)
            if m:
                cat = w.find_category_in(m.group(2))
                if cat:
                    args["stop_on"] = cat
            return {"skill": "patrol", "args": args}
        if re.search(r"^(is|are) there\b", low) and desc["category"] and desc.get("room"):
            return {"skill": "check", "args": desc}
        if re.search(r"\bhow many\b|\bcount\b", low) and desc["category"]:
            if not desc.get("room"):
                return {"refuse": "Which room should I count in?"}
            return {"skill": "count", "args": desc}
        if re.search(r"^where('s| is| are)\b", low) and desc["category"]:
            return {"skill": "find", "args": {**desc, "go": False}}
        if re.search(r"\b(find|look for|search for|locate|go find|spot)\b", low) and desc["category"]:
            return {"skill": "find", "args": desc}
        if re.search(r"^(go|head|drive|move|navigate|travel|visit|take yourself|proceed)\b", low):
            target = re.sub(r"^(go|head|drive|move|navigate|travel|visit|take yourself|proceed)( over| back| down| up)?"
                            r"( to| into| towards| in)?\s*", "", low).strip()
            names = w.find_names_in(target)
            if names and not desc["category"]:
                return {"skill": "navigate_to", "args": {"target": names[0][1]}}
            if desc["category"]:
                return {"skill": "find", "args": desc}
            return {"skill": "navigate_to", "args": {"target": target or c}}
        if desc["category"]:
            return {"skill": "find", "args": desc}
        names = w.find_names_in(c)
        if names:
            return {"skill": "navigate_to", "args": {"target": names[0][1]}}
        return {"refuse": f"Sorry, I didn't understand '{c}'."}

    def _description(self, c: str, ctx: PlanContext) -> dict:
        w = ctx.world
        d = {"category": w.find_category_in(w.strip_names(c))}
        color = w.find_color_in(c)
        if color:
            d["color"] = color
        m = re.search(r"\b(?:in|inside|within|from) (?:the )?(.+)$", c, re.I)
        if m:
            names = [n for kind, n in w.find_names_in(m.group(1)) if kind in ("room", "keepout")]
            if names:
                d["room"] = names[0]
        if re.search(r"\b(nearest|closest)\b", c, re.I):
            d["which"] = "nearest"
        elif re.search(r"\b(any|a random)\b", c, re.I):
            d["which"] = "any"
        return d


def refuse(reason: str) -> dict:
    return {"action": "refuse", "reply": reason, "steps": []}
