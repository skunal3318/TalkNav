"""sim_detector: simulated object detector for Gazebo runs (no GPU, no model download).

Uses the same camera model as the benchmark (talknav/core/perception.py):
  * what is visible is decided from the robot's TRUE pose (odometry from Gazebo's
    DiffDrive plugin, anchored at the spawn pose);
  * detections are placed in the map with the robot's ESTIMATED pose (/amcl_pose),
    so localisation error reaches the semantic map exactly as with a real detector.
Publishes talknav_interfaces/DetectionArray on /talknav/detections at 2 Hz.

For a real camera pipeline use yolo_detector instead (perception:=yolo).
"""
from __future__ import annotations

import math
import random

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from talknav_interfaces.msg import Detection as DetectionMsg
from talknav_interfaces.msg import DetectionArray

from talknav.core import WorldModel
from talknav.core.perception import simulate_detections
from talknav.paths import default_world


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SimDetector(Node):
    def __init__(self):
        super().__init__("sim_detector")
        self.declare_parameter("world_file", default_world())
        self.declare_parameter("rate", 2.0)
        self.declare_parameter("seed", 0)
        self.world = WorldModel.from_yaml(self.get_parameter("world_file").value)
        self.rng = random.Random(int(self.get_parameter("seed").value))
        s = self.world.spawn
        self.spawn = (s.x, s.y, s.yaw)
        self.true_pose = None
        self.est_pose = None
        self.pub = self.create_publisher(DetectionArray, "/talknav/detections", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_amcl, 10)
        self.create_timer(1.0 / float(self.get_parameter("rate").value), self._tick)

    def _on_odom(self, msg: Odometry):
        # DiffDrive odometry starts at (0, 0, 0) on the spawn pose: compose to get the map pose
        p = msg.pose.pose
        ox, oy, oyaw = p.position.x, p.position.y, yaw_of(p.orientation)
        sx, sy, syaw = self.spawn
        self.true_pose = (sx + math.cos(syaw) * ox - math.sin(syaw) * oy,
                          sy + math.sin(syaw) * ox + math.cos(syaw) * oy, syaw + oyaw)

    def _on_amcl(self, msg):
        p = msg.pose.pose
        self.est_pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    def _tick(self):
        if self.true_pose is None:
            return
        now = self.get_clock().now()
        dets = simulate_detections(self.world, self.true_pose, self.rng, now.nanoseconds * 1e-9,
                                   report_pose=self.est_pose or self.true_pose)
        msg = DetectionArray()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = "map"
        for d in dets:
            m = DetectionMsg(category=d.category, color=d.color, confidence=float(d.confidence))
            m.position.x, m.position.y, m.position.z = d.x, d.y, d.z
            msg.detections.append(m)
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = SimDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
