"""Semantic map: what the robot has seen, where, and how sure it is.

Detections (category, colour, map-frame position) are fused into objects:
a detection within MERGE_DIST of a known object of the same category updates it
(running mean position, colour vote); otherwise it becomes a new object.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

MERGE_DIST = 0.8


@dataclass
class Detection:
    category: str
    color: str
    x: float
    y: float
    z: float = 0.0
    confidence: float = 0.9
    t: float = 0.0


@dataclass
class SemObject:
    id: str
    category: str
    x: float
    y: float
    z: float
    room: str | None
    n_obs: int = 1
    confidence: float = 0.0
    last_seen: float = 0.0
    colors: Counter = field(default_factory=Counter)

    @property
    def color(self) -> str:
        return self.colors.most_common(1)[0][0] if self.colors else ""

    def describe(self) -> str:
        return f"{self.color} {self.category.replace('_', ' ')}".strip()


class SemanticMap:
    def __init__(self, room_of=None):
        self.objects: dict[str, SemObject] = {}
        self._count: Counter = Counter()
        self.room_of = room_of or (lambda x, y: None)

    def integrate(self, detections: list[Detection]) -> list[SemObject]:
        """Fuse detections. Returns objects seen for the first time."""
        new = []
        for d in detections:
            best, best_d = None, MERGE_DIST
            for o in self.objects.values():
                if o.category != d.category:
                    continue
                dist = math.hypot(o.x - d.x, o.y - d.y)
                if dist < best_d:
                    best, best_d = o, dist
            if best is None:
                self._count[d.category] += 1
                oid = f"{d.category}_{self._count[d.category]}"
                obj = SemObject(oid, d.category, d.x, d.y, d.z, self.room_of(d.x, d.y),
                                confidence=d.confidence, last_seen=d.t)
                obj.colors[d.color] += 1
                self.objects[oid] = obj
                new.append(obj)
            else:
                n = best.n_obs
                best.x = (best.x * n + d.x) / (n + 1)
                best.y = (best.y * n + d.y) / (n + 1)
                best.n_obs = n + 1
                best.confidence = 1 - (1 - best.confidence) * (1 - d.confidence)
                best.last_seen = d.t
                best.colors[d.color] += 1
                best.room = self.room_of(best.x, best.y)
        return new

    def query(self, category: str | None = None, color: str | None = None,
              room: str | None = None) -> list[SemObject]:
        out = [o for o in self.objects.values()
               if (category is None or o.category == category)
               and (not color or o.color == color)
               and (room is None or o.room == room)]
        return sorted(out, key=lambda o: o.id)

    def get(self, oid: str) -> SemObject | None:
        return self.objects.get(oid)

    def summary(self) -> list[dict]:
        return [{"id": o.id, "category": o.category, "color": o.color, "room": o.room,
                 "x": round(o.x, 2), "y": round(o.y, 2), "seen": o.n_obs}
                for o in sorted(self.objects.values(), key=lambda o: o.id)]

    def copy(self) -> "SemanticMap":
        m = SemanticMap(self.room_of)
        for oid, o in self.objects.items():
            m.objects[oid] = SemObject(o.id, o.category, o.x, o.y, o.z, o.room, o.n_obs,
                                       o.confidence, o.last_seen, Counter(o.colors))
        m._count = Counter(self._count)
        return m
