"""Robot backends: the only thing skills talk to.

* SimBackend (this file): 2D kinematic robot + simulated camera/detector. Used by the
  tests, the benchmark and the no-ROS demo.
* Nav2Backend (talknav.nodes.agent_node): Nav2 actions, AMCL pose and the detector topic.

Both are asynchronous: start a motion, then poll status() every tick.
"""
from __future__ import annotations

import math
import random
from typing import Protocol

from .perception import simulate_detections
from .semantic_map import Detection
from .world import WorldModel

IDLE, RUNNING, SUCCEEDED, FAILED = "idle", "running", "succeeded", "failed"


class RobotBackend(Protocol):
    def pose(self) -> tuple[float, float, float]: ...
    def navigate(self, x: float, y: float, yaw: float | None = None) -> None: ...
    def spin(self, angle: float) -> None: ...
    def cancel(self) -> None: ...
    def status(self) -> str: ...
    def poll_detections(self) -> list[Detection]: ...


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class SimBackend:
    """Kinematic differential-drive robot with a simulated RGB-D object detector.

    The camera model lives in core/perception.py and is shared with the ROS
    sim_detector node, so benchmark results and Gazebo runs see the same perception.
    """

    SPEED = 0.5         # m/s
    TURN = 1.5          # rad/s
    DETECT_EVERY = 0.5  # s

    def __init__(self, world: WorldModel, seed: int = 0, pose: tuple[float, float, float] | None = None,
                 detect_prob_near: float = 0.95, detect_prob_far: float = 0.75,
                 color_error: float = 0.02, nav_fail_prob: float = 0.0):
        self.world = world
        self.rng = random.Random(seed)
        p = world.spawn
        self.x, self.y, self.yaw = pose or (p.x, p.y, p.yaw)
        self.t = 0.0
        self._status = IDLE
        self._path: list[tuple[float, float]] = []
        self._goal_yaw: float | None = None
        self._spin_left = 0.0
        self._det_buffer: list[Detection] = []
        self._next_detect = 0.0
        self.p_near, self.p_far = detect_prob_near, detect_prob_far
        self.color_error = color_error
        self.nav_fail_prob = nav_fail_prob
        self.odometer = 0.0
        self.trail: list[tuple[float, float]] = [(self.x, self.y)]

    # ------------------------------------------------------------------ RobotBackend
    def pose(self):
        return self.x, self.y, self.yaw

    def navigate(self, x, y, yaw=None):
        if self.world.near_forbidden(x, y):
            self._status = FAILED   # like Nav2 with a keepout filter: goal in or against a no-go zone
            return
        path = self.world.plan_path((self.x, self.y), (x, y))
        if path is None or self.rng.random() < self.nav_fail_prob:
            self._status = FAILED
            return
        self._path, self._goal_yaw, self._spin_left = path, yaw, 0.0
        self._status = RUNNING

    def spin(self, angle):
        self._path, self._goal_yaw = [], None
        self._spin_left = angle
        self._status = RUNNING

    def cancel(self):
        self._path, self._goal_yaw, self._spin_left = [], None, 0.0
        if self._status == RUNNING:
            self._status = IDLE

    def status(self):
        return self._status

    def poll_detections(self):
        out, self._det_buffer = self._det_buffer, []
        return out

    # ------------------------------------------------------------------ simulation
    def step(self, dt: float) -> None:
        self.t += dt
        if self._status == RUNNING:
            self._move(dt)
        if self.t >= self._next_detect:
            self._next_detect = self.t + self.DETECT_EVERY
            self._det_buffer.extend(self._detect())

    def _move(self, dt: float) -> None:
        if self._spin_left:
            d = min(abs(self._spin_left), self.TURN * dt)
            s = math.copysign(d, self._spin_left)
            self.yaw = wrap(self.yaw + s)
            self._spin_left -= s
            if abs(self._spin_left) < 1e-6:
                self._spin_left = 0.0
                self._status = SUCCEEDED
            return
        if self._path:
            tx, ty = self._path[0]
            dx, dy = tx - self.x, ty - self.y
            dist = math.hypot(dx, dy)
            if dist < 0.05:
                self._path.pop(0)
                return
            err = wrap(math.atan2(dy, dx) - self.yaw)
            turn = max(-self.TURN * dt, min(self.TURN * dt, err))
            self.yaw = wrap(self.yaw + turn)
            if abs(err) < 0.35:
                step = min(dist, self.SPEED * dt)
                self.x += step * math.cos(self.yaw)
                self.y += step * math.sin(self.yaw)
                self.odometer += step
                if len(self.trail) == 0 or math.dist(self.trail[-1], (self.x, self.y)) > 0.25:
                    self.trail.append((self.x, self.y))
            return
        if self._goal_yaw is not None:
            err = wrap(self._goal_yaw - self.yaw)
            if abs(err) > 0.05:
                self.yaw = wrap(self.yaw + max(-self.TURN * dt, min(self.TURN * dt, err)))
                return
        self._status = SUCCEEDED

    def _detect(self) -> list[Detection]:
        return simulate_detections(self.world, (self.x, self.y, self.yaw), self.rng, self.t,
                                   self.p_near, self.p_far, self.color_error)
