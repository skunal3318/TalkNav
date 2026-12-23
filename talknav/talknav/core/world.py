"""World model: rooms, places, no-go areas, vocabulary, occupancy grid and path planning.

Everything here comes from config/world.yaml (generated from layout/building.yaml),
so the agent, the simulator and the Nav2 maps all agree on the same building.
"""
from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

GRID_RES = 0.1        # m per cell
LABELS: dict[str, str] = {}   # room name -> how to say it ("storage" -> "storage room")


def label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " "))
ROBOT_RADIUS = 0.22   # m
INFLATION = 0.30      # m: cells closer than this to an obstacle are not driveable


@dataclass
class Room:
    name: str
    rect: tuple[float, float, float, float]
    view: tuple[float, float]
    aliases: list[str]
    restricted: bool = False
    patrol: list[tuple[float, float]] = field(default_factory=list)

    def contains(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1

    @property
    def label(self) -> str:
        return label(self.name)


@dataclass
class Place:
    name: str
    x: float
    y: float
    yaw: float
    aliases: list[str]

    @property
    def label(self) -> str:
        return self.name.replace("_", " ")


@dataclass
class Target:
    """Where a navigation request resolved to."""
    kind: str        # room | place | keepout
    name: str
    x: float
    y: float
    yaw: float | None = None


def _norm(text: str) -> str:
    text = text.lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\b(the|a|an|to|my|our)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class WorldModel:
    def __init__(self, data: dict):
        self.data = data
        self.name = data["name"]
        self.width = float(data["size"]["width"])
        self.height = float(data["size"]["height"])
        self.rooms = {n: Room(n, tuple(r["rect"]), tuple(r["view"]), list(r["aliases"]),
                              bool(r.get("restricted", False)),
                              [tuple(p) for p in r.get("patrol", [])])
                      for n, r in data["rooms"].items()}
        for n, r in data["rooms"].items():
            LABELS[n] = r.get("label", n.replace("_", " "))
        self.keepouts = {n: Room(n, tuple(k["rect"]), (0.0, 0.0), list(k["aliases"]), True)
                         for n, k in data.get("keepouts", {}).items()}
        self.places = {n: Place(n, *p["pose"], list(p["aliases"])) for n, p in data["places"].items()}
        self.spawn = self.places[data["spawn"]]
        self.vocabulary: dict[str, list[str]] = data["vocabulary"]
        self.colors: list[str] = list(data["colors"])
        self.objects: list[dict] = list(data["objects"])  # ground truth (simulator, benchmark)
        self._alias: dict[str, tuple[str, str]] = {}
        for group, items in (("room", self.rooms), ("keepout", self.keepouts), ("place", self.places)):
            for n, item in items.items():
                for a in item.aliases + [n]:
                    self._alias[_norm(a)] = (group, n)
        self._category_words = sorted(
            ((_norm(w), cat) for cat, words in self.vocabulary.items() for w in words + [cat]),
            key=lambda p: -len(p[0]))
        self._build_grid(data["static_boxes"])

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WorldModel":
        with open(path) as f:
            return cls(yaml.safe_load(f))

    # ------------------------------------------------------------------ names
    def resolve_name(self, text: str) -> tuple[str, str] | None:
        """'conference room' -> ('room', 'meeting_room'); None if unknown."""
        return self._alias.get(_norm(text))

    def find_names_in(self, text: str) -> list[tuple[str, str]]:
        """All room/place/keepout names mentioned in free text, longest match first."""
        t = f" {_norm(text)} "
        found, used = [], []
        for alias in sorted(self._alias, key=len, reverse=True):
            if not alias or alias in ("me", "here"):  # pronouns: only valid as a whole target
                continue
            i = t.find(f" {alias} ")
            if i >= 0 and not any(a <= i < b for a, b in used):
                used.append((i, i + len(alias) + 1))
                found.append((i, self._alias[alias]))
        out = []
        for _, v in sorted(found):
            if v not in out:
                out.append(v)
        return out

    def strip_names(self, text: str) -> str:
        """Remove room/place names so 'server room' is not read as the object 'server'."""
        t = f" {_norm(text)} "
        for alias in sorted(self._alias, key=len, reverse=True):
            if alias and alias not in ("me", "here"):
                t = t.replace(f" {alias} ", " ")
        return t.strip()

    def canonical_category(self, word: str) -> str | None:
        w = _norm(word)
        for phrase, cat in self._category_words:
            if w == phrase:
                return cat
        return None

    def find_category_in(self, text: str) -> str | None:
        t = f" {_norm(text)} "
        for phrase, cat in self._category_words:
            if f" {phrase} " in t:
                return cat
        return None

    def find_color_in(self, text: str) -> str | None:
        t = f" {_norm(text)} "
        for c in self.colors:
            if f" {c} " in t:
                return c
        return None

    def room_of(self, x: float, y: float) -> str | None:
        for n, r in self.rooms.items():
            if r.contains(x, y):
                return n
        return None

    def forbidden_at(self, x: float, y: float) -> str | None:
        for n, r in list(self.keepouts.items()) + [(n, r) for n, r in self.rooms.items() if r.restricted]:
            if r.contains(x, y):
                return n
        return None

    def near_forbidden(self, x: float, y: float, margin: float = ROBOT_RADIUS) -> bool:
        """True if a robot centred at (x, y) would have any part of its body in a no-go area."""
        for r in list(self.keepouts.values()) + [r for r in self.rooms.values() if r.restricted]:
            x0, y0, x1, y1 = r.rect
            if math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)) < margin:
                return True
        return False

    def target_for(self, kind: str, name: str) -> Target:
        if kind == "room":
            r = self.rooms[name]
            return Target("room", name, r.view[0], r.view[1])
        if kind == "place":
            p = self.places[name]
            return Target("place", name, p.x, p.y, p.yaw)
        k = self.keepouts[name]
        x0, y0, x1, y1 = k.rect
        return Target("keepout", name, (x0 + x1) / 2, (y0 + y1) / 2)

    # ------------------------------------------------------------------ grid
    def _build_grid(self, static_boxes: list) -> None:
        self.nx = int(math.ceil(self.width / GRID_RES))
        self.ny = int(math.ceil(self.height / GRID_RES))
        occ = bytearray(self.nx * self.ny)
        self.occluder = bytearray(self.nx * self.ny)  # blocks the camera (walls, tall furniture)
        boxes = [(b[0], b[1], b[2], b[3], b[4]) for b in static_boxes]
        for o in self.objects:
            (x, y), (sx, sy, sz) = o["pos"], o["size"]
            boxes.append((x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2, o["z"] + sz))
        for x0, y0, x1, y1, h in boxes:
            for i in range(max(0, int(x0 / GRID_RES)), min(self.nx, int(math.ceil(x1 / GRID_RES)))):
                for j in range(max(0, int(y0 / GRID_RES)), min(self.ny, int(math.ceil(y1 / GRID_RES)))):
                    occ[j * self.nx + i] = 1
                    if h >= 1.2:
                        self.occluder[j * self.nx + i] = 1
        self.occ = occ
        r = int(math.ceil(INFLATION / GRID_RES))
        offsets = [(di, dj) for di in range(-r, r + 1) for dj in range(-r, r + 1)
                   if di * di + dj * dj <= r * r]
        blocked = bytearray(self.nx * self.ny)
        for j in range(self.ny):
            for i in range(self.nx):
                if occ[j * self.nx + i]:
                    for di, dj in offsets:
                        ii, jj = i + di, j + dj
                        if 0 <= ii < self.nx and 0 <= jj < self.ny:
                            blocked[jj * self.nx + ii] = 1
        self.blocked = blocked
        # No-go areas are grown by the robot radius, so the body stays out and not just the centre.
        # The half-cell diagonal makes that hold for every point of a free cell.
        margin = ROBOT_RADIUS + GRID_RES * math.sqrt(0.5)
        forbid = bytearray(self.nx * self.ny)
        for j in range(self.ny):
            for i in range(self.nx):
                if self.near_forbidden((i + 0.5) * GRID_RES, (j + 0.5) * GRID_RES, margin):
                    forbid[j * self.nx + i] = 1
        self.forbid = forbid

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return (min(self.nx - 1, max(0, int(x / GRID_RES))), min(self.ny - 1, max(0, int(y / GRID_RES))))

    def free(self, i: int, j: int, allow_forbidden: bool = False) -> bool:
        k = j * self.nx + i
        return not self.blocked[k] and (allow_forbidden or not self.forbid[k])

    def free_xy(self, x: float, y: float) -> bool:
        return self.free(*self.cell(x, y))

    def line_of_sight(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """Camera ray test against walls and tall furniture."""
        d = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(d / (GRID_RES / 2)))
        for s in range(1, n):
            t = s / n
            i, j = self.cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            if self.occluder[j * self.nx + i]:
                return False
        return True

    def plan_path(self, start: tuple[float, float], goal: tuple[float, float]) -> list[tuple[float, float]] | None:
        """A* on the inflated grid, never through no-go areas. Returns smoothed waypoints."""
        s, g = self.cell(*start), self.cell(*goal)
        if not self.free(*g):
            return None
        if not self.free(*s):  # robot slightly inside inflation: start from nearest free cell
            s = self._nearest_free(s)
            if s is None:
                return None
        nx = self.nx
        dist = {s: 0.0}
        prev = {}
        heap = [(0.0, s)]
        steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while heap:
            _, u = heapq.heappop(heap)
            if u == g:
                break
            du = dist[u]
            for di, dj, c in steps:
                v = (u[0] + di, u[1] + dj)
                if not (0 <= v[0] < nx and 0 <= v[1] < self.ny) or not self.free(*v):
                    continue
                if di and dj and not (self.free(u[0] + di, u[1]) and self.free(u[0], u[1] + dj)):
                    continue  # no diagonal corner-cutting past an obstacle
                nd = du + c
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    prev[v] = u
                    h = math.hypot(g[0] - v[0], g[1] - v[1])
                    heapq.heappush(heap, (nd + h, v))
        if g not in dist:
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(prev[cells[-1]])
        cells.reverse()
        pts = [((i + 0.5) * GRID_RES, (j + 0.5) * GRID_RES) for i, j in cells]
        pts[-1] = goal
        return self._smooth([start] + pts[1:])

    def path_length(self, start, goal) -> float:
        p = self.plan_path(start, goal)
        if p is None:
            return math.inf
        return sum(math.dist(a, b) for a, b in zip([start] + p, p))

    def approach_point(self, ox: float, oy: float, from_xy: tuple[float, float]) -> tuple[float, float, float] | None:
        """A free spot 0.7-1.3 m from an object (as close as possible), facing it, on the robot's side."""
        options = []
        for d in (0.7, 0.9, 1.1, 1.3):
            for k in range(24):
                a = 2 * math.pi * k / 24
                x, y = ox + d * math.cos(a), oy + d * math.sin(a)
                if 0 < x < self.width and 0 < y < self.height and self.free_xy(x, y):
                    options.append((3.0 * d + 0.3 * math.dist((x, y), from_xy), x, y))
        for _, x, y in sorted(options)[:8]:
            if self.plan_path(from_xy, (x, y)) is not None:
                return x, y, math.atan2(oy - y, ox - x)
        return None

    # ------------------------------------------------------------------ internals
    def _nearest_free(self, c):
        for r in range(1, 8):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    v = (c[0] + di, c[1] + dj)
                    if 0 <= v[0] < self.nx and 0 <= v[1] < self.ny and self.free(*v):
                        return v
        return None

    def _segment_free(self, a, b) -> bool:
        d = math.dist(a, b)
        n = max(1, int(d / (GRID_RES / 5)))  # fine sampling: never clip an inflated corner
        return all(self.free(*self.cell(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
                   for k in range(1, n + 1))

    def _smooth(self, pts):
        out, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self._segment_free(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return out[1:]
