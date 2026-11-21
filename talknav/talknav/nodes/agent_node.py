"""talknav_agent: the TalkNav agent on a real (or Gazebo) robot through Nav2.

Interfaces
  /talknav/command      talknav_interfaces/srv/Command   text in -> outcome + reply
  /talknav/say          std_msgs/String                  everything the robot says
  /talknav/state        std_msgs/String (JSON, 2 Hz)     robot, plan steps, semantic map
  /talknav/detections   talknav_interfaces/msg/DetectionArray (subscribed)
  navigate_to_pose, spin                                  Nav2 actions (used)
  /amcl_pose                                              robot pose (subscribed)
  web chat UI on http://localhost:8090
"""
from __future__ import annotations

import json
import math
import threading

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose, Spin
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from talknav_interfaces.msg import DetectionArray
from talknav_interfaces.srv import Command

from talknav.core import Agent, WorldModel
from talknav.core.backend import FAILED, IDLE, RUNNING, SUCCEEDED
from talknav.core.planners import make_planner
from talknav.core.semantic_map import Detection
from talknav.paths import default_world
from talknav.web.server import ChatServer


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Nav2Backend:
    """RobotBackend on Nav2: NavigateToPose for driving, Spin for looking around."""

    def __init__(self, node: Node, world: WorldModel, group):
        self.node = node
        self._pose = (world.spawn.x, world.spawn.y, world.spawn.yaw)
        self._status = IDLE
        self._seq = 0
        self._handle = None
        self._dets: list[Detection] = []
        self._lock = threading.Lock()
        self.nav = ActionClient(node, NavigateToPose, "navigate_to_pose", callback_group=group)
        self.spin_client = ActionClient(node, Spin, "spin", callback_group=group)
        node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_pose, 10, callback_group=group)
        node.create_subscription(DetectionArray, "/talknav/detections", self._on_dets, 10, callback_group=group)

    # ---------------------------------------------------------------- inputs
    def _on_pose(self, msg):
        p = msg.pose.pose
        self._pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    def _on_dets(self, msg: DetectionArray):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self._lock:
            self._dets.extend(Detection(d.category, d.color, d.position.x, d.position.y, d.position.z,
                                        float(d.confidence), t) for d in msg.detections)

    # ---------------------------------------------------------------- RobotBackend
    def pose(self):
        return self._pose

    def status(self):
        return self._status

    def poll_detections(self):
        with self._lock:
            out, self._dets = self._dets, []
        return out

    def navigate(self, x, y, yaw=None):
        if yaw is None:
            px, py, _ = self._pose
            yaw = math.atan2(y - py, x - px)
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self._send(self.nav, goal)

    def spin(self, angle):
        goal = Spin.Goal()
        goal.target_yaw = float(angle)
        goal.time_allowance.sec = 30
        self._send(self.spin_client, goal)

    def cancel(self):
        self._seq += 1
        if self._handle is not None:
            self._handle.cancel_goal_async()
            self._handle = None
        if self._status == RUNNING:
            self._status = IDLE

    # ---------------------------------------------------------------- action plumbing
    def _send(self, client, goal):
        self._seq += 1
        seq = self._seq
        self._status = RUNNING
        if not client.wait_for_server(timeout_sec=2.0):
            self.node.get_logger().error(f"action server {client._action_name} not available")
            self._status = FAILED
            return
        client.send_goal_async(goal).add_done_callback(lambda f: self._on_accept(seq, f))

    def _on_accept(self, seq, future):
        handle = future.result()
        if seq != self._seq:
            return
        if handle is None or not handle.accepted:
            self._status = FAILED
            return
        self._handle = handle
        handle.get_result_async().add_done_callback(lambda f: self._on_result(seq, f))

    def _on_result(self, seq, future):
        if seq != self._seq:
            return
        res = future.result()
        self._handle = None
        self._status = SUCCEEDED if res is not None and res.status == GoalStatus.STATUS_SUCCEEDED else FAILED


class AgentNode(Node):
    def __init__(self):
        super().__init__("talknav_agent")
        self.declare_parameter("planner", "rules")
        self.declare_parameter("world_file", default_world())
        self.declare_parameter("web_port", 8090)
        group = ReentrantCallbackGroup()
        with open(self.get_parameter("world_file").value) as f:
            world_data = yaml.safe_load(f)
        self.world = WorldModel(world_data)
        self.backend = Nav2Backend(self, self.world, group)
        self.say_pub = self.create_publisher(String, "/talknav/say", 20)
        self.state_pub = self.create_publisher(String, "/talknav/state", 5)
        self.lock = threading.Lock()
        self.agent = Agent(self.world, self.backend, make_planner(self.get_parameter("planner").value),
                           clock=self._now, log=self._log)
        self.create_service(Command, "/talknav/command", self._on_command, callback_group=group)
        self.create_timer(0.1, self._tick, callback_group=group)
        self.create_timer(0.5, self._publish_state, callback_group=group)
        port = int(self.get_parameter("web_port").value)
        self.web = ChatServer(world_data, self._state, lambda text: self._command(text), port=port)
        self.web.start()
        self.get_logger().info(f"TalkNav ready (planner={self.agent.planner.name}); chat at http://localhost:{port}")

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _log(self, kind, text):
        if kind == "say":
            self.say_pub.publish(String(data=text))
            self.get_logger().info(f"robot: {text}")
        elif kind == "plan":
            self.get_logger().info(f"plan: {text}")

    def _command(self, text: str) -> dict:
        self.get_logger().info(f"user: {text}")
        with self.lock:
            turn = self.agent.handle(text)
        return {"ok": True, "outcome": turn.outcome, "reply": turn.reply,
                "plan": turn.plan.get("steps", []) if turn.plan else []}

    def _on_command(self, req, res):
        out = self._command(req.text)
        res.outcome, res.reply, res.plan_json = out["outcome"], out["reply"], json.dumps(out["plan"])
        return res

    def _tick(self):
        with self.lock:
            self.agent.tick()

    def _state(self) -> dict:
        with self.lock:
            return self.agent.state()

    def _publish_state(self):
        self.state_pub.publish(String(data=json.dumps(self._state())))


def main(args=None):
    rclpy.init(args=args)
    node = AgentNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.web.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
