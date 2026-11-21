"""yolo_detector (experimental): open-vocabulary detection from the RGB-D camera.

YOLO-World (ultralytics) is prompted with the category words from the world model,
each box is lifted to 3D with the depth image and the camera intrinsics, transformed
into the map frame with TF, and given a colour name from the HSV of its centre patch.
Publishes the same DetectionArray as sim_detector, so the agent cannot tell them apart.

    pip install ultralytics      # downloads yolov8s-worldv2.pt on first run
    ros2 launch talknav_bringup talknav.launch.py perception:=yolo

Note: Gazebo's untextured primitives are hard for any detector; this node is meant for
textured worlds and real cameras. sim_detector is the default for the simulated building.
"""
from __future__ import annotations

import colorsys

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from talknav_interfaces.msg import Detection as DetectionMsg
from talknav_interfaces.msg import DetectionArray
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformListener

from talknav.core import WorldModel
from talknav.paths import default_world

COLOR_HUES = [("red", 0), ("orange", 30), ("yellow", 55), ("green", 120), ("blue", 220), ("red", 360)]


def color_name(rgb_patch: np.ndarray) -> str:
    r, g, b = (rgb_patch.reshape(-1, 3).mean(axis=0) / 255.0).tolist()
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.2:
        return "black"
    if s < 0.18:
        return "white" if v > 0.75 else "gray"
    hue = h * 360
    return min(COLOR_HUES, key=lambda c: abs(c[1] - hue))[0]


class YoloDetector(Node):
    def __init__(self):
        super().__init__("yolo_detector")
        self.declare_parameter("world_file", default_world())
        self.declare_parameter("model", "yolov8s-worldv2.pt")
        self.declare_parameter("min_confidence", 0.25)
        from ultralytics import YOLOWorld  # heavy import, only when this node runs
        world = WorldModel.from_yaml(self.get_parameter("world_file").value)
        self.prompts, self.prompt_category = [], []
        for cat, words in world.vocabulary.items():
            self.prompts.append(words[0])
            self.prompt_category.append(cat)
        self.model = YOLOWorld(self.get_parameter("model").value)
        self.model.set_classes(self.prompts)
        self.min_conf = float(self.get_parameter("min_confidence").value)
        self.bridge = CvBridge()
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.K = None
        self.create_subscription(CameraInfo, "/camera/camera_info", self._on_info, 5)
        rgb, depth = Subscriber(self, Image, "/camera/image"), Subscriber(self, Image, "/camera/depth_image")
        self.sync = ApproximateTimeSynchronizer([rgb, depth], queue_size=5, slop=0.1)
        self.sync.registerCallback(self._on_frames)
        self.pub = self.create_publisher(DetectionArray, "/talknav/detections", 10)
        self.get_logger().info(f"YOLO-World ready with {len(self.prompts)} prompts")

    def _on_info(self, msg: CameraInfo):
        self.K = np.array(msg.k).reshape(3, 3)

    def _on_frames(self, rgb_msg: Image, depth_msg: Image):
        if self.K is None:
            return
        rgb = self.bridge.imgmsg_to_cv2(rgb_msg, "rgb8")
        depth = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough").astype(np.float32)
        if depth_msg.encoding == "16UC1":
            depth /= 1000.0
        try:
            tf = self.tf.lookup_transform("map", rgb_msg.header.frame_id, Time.from_msg(rgb_msg.header.stamp))
        except Exception:
            return
        out = DetectionArray()
        out.header.stamp, out.header.frame_id = rgb_msg.header.stamp, "map"
        result = self.model.predict(rgb, conf=self.min_conf, verbose=False)[0]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        for box, cls, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(),
                                  result.boxes.conf.cpu().numpy()):
            x0, y0, x1, y1 = box.astype(int)
            u, v = (x0 + x1) // 2, (y0 + y1) // 2
            pw, ph = max(2, (x1 - x0) // 6), max(2, (y1 - y0) // 6)
            patch = depth[max(0, v - ph):v + ph, max(0, u - pw):u + pw]
            z = float(np.nanmedian(patch[np.isfinite(patch) & (patch > 0.1)])) if patch.size else float("nan")
            if not np.isfinite(z):
                continue
            p = PointStamped()
            p.header = rgb_msg.header
            p.point.x, p.point.y, p.point.z = (u - cx) * z / fx, (v - cy) * z / fy, z
            m = do_transform_point(p, tf).point
            det = DetectionMsg(category=self.prompt_category[int(cls)],
                               color=color_name(rgb[max(0, v - ph):v + ph, max(0, u - pw):u + pw]),
                               confidence=float(conf))
            det.position = m
            out.detections.append(det)
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
