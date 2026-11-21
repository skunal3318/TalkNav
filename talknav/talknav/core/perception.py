"""Simulated object detector, shared by SimBackend and the ROS `sim_detector` node.

Camera: 70 deg FOV, 0.3-5 m range, line of sight blocked by walls and tall furniture.
Detection probability falls with distance, positions get Gaussian noise that grows
with range, and colours are occasionally wrong -- the same kinds of error a real
detector makes, so the semantic map has to fuse and vote.
"""
from __future__ import annotations

import math
import random

from .semantic_map import Detection
from .world import WorldModel

FOV = math.radians(70)
RANGE = 5.0


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _line_of_sight_to(world: WorldModel, x: float, y: float, o: dict) -> bool:
    """Ray from the camera to the object's centre, blocked by walls and tall furniture,
    but not by the object's own footprint (a fridge or a rack must not hide itself)."""
    (ox, oy), (sx, sy, _) = o["pos"], o["size"]
    hx, hy = sx / 2 + 0.1, sy / 2 + 0.1
    d = math.hypot(ox - x, oy - y)
    n = max(1, int(d / 0.05))
    for k in range(1, n):
        px, py = x + (ox - x) * k / n, y + (oy - y) * k / n
        if abs(px - ox) <= hx and abs(py - oy) <= hy:
            return True          # reached the object before hitting anything
        i, j = world.cell(px, py)
        if world.occluder[j * world.nx + i]:
            return False
    return True


def visible_objects(world: WorldModel, x: float, y: float, yaw: float) -> list[tuple[dict, float]]:
    """Ground-truth objects in the camera's view from pose (x, y, yaw), with their distance."""
    out = []
    for o in world.objects:
        ox, oy = o["pos"]
        d = math.hypot(ox - x, oy - y)
        if d < 0.3 or d > RANGE:
            continue
        if abs(_wrap(math.atan2(oy - y, ox - x) - yaw)) > FOV / 2:
            continue
        if _line_of_sight_to(world, x, y, o):
            out.append((o, d))
    return out


def simulate_detections(world: WorldModel, true_pose, rng: random.Random, t: float,
                        p_near: float = 0.95, p_far: float = 0.75, color_error: float = 0.02,
                        report_pose=None) -> list[Detection]:
    """Detections as a real pipeline would report them.

    true_pose:   where the robot really is (decides what the camera sees)
    report_pose: where the robot THINKS it is (e.g. AMCL); detections are placed in the map
                 using this estimate, so localisation error shows up in the semantic map too.
    """
    x, y, yaw = true_pose
    ex, ey, eyaw = report_pose or true_pose
    out = []
    for o, d in visible_objects(world, x, y, yaw):
        if rng.random() > (p_near if d < 3.0 else p_far):
            continue
        ox, oy = o["pos"]
        # relative position in the robot frame (true), placed with the estimated pose
        dx, dy = ox - x, oy - y
        rx = math.cos(-yaw) * dx - math.sin(-yaw) * dy
        ry = math.sin(-yaw) * dx + math.cos(-yaw) * dy
        sigma = 0.04 + 0.02 * d
        rx, ry = rx + rng.gauss(0, sigma), ry + rng.gauss(0, sigma)
        mx = ex + math.cos(eyaw) * rx - math.sin(eyaw) * ry
        my = ey + math.sin(eyaw) * rx + math.cos(eyaw) * ry
        color = o["color"] if rng.random() >= color_error else rng.choice(world.colors)
        out.append(Detection(o["category"], color, mx, my, o["z"], round(0.9 - 0.05 * d, 2), t))
    return out
