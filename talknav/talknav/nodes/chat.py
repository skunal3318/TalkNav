"""Terminal chat with the robot.

    ros2 run talknav chat                       # interactive
    ros2 run talknav chat "find the toolbox"    # one command
"""
from __future__ import annotations

import sys
import threading

import rclpy
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String
from talknav_interfaces.srv import Command


def main(argv=None):
    args = rclpy.utilities.remove_ros_args(argv or sys.argv)[1:]
    rclpy.init()
    node = rclpy.create_node("talknav_chat")
    client = node.create_client(Command, "/talknav/command")
    node.create_subscription(String, "/talknav/say", lambda m: print(f"\r  robot> {m.data}\n you> ", end="", flush=True), 20)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    if not client.wait_for_service(timeout_sec=10.0):
        print("TalkNav agent not running (/talknav/command not available)")
        return 1

    def send(text):
        done = threading.Event()
        fut = client.call_async(Command.Request(text=text))
        fut.add_done_callback(lambda _: done.set())
        done.wait(120)

    if args:
        send(" ".join(args))
        threading.Event().wait(1.0)
    else:
        print("Talk to the robot (Ctrl+C to quit). Try: find the toolbox and then come back to me")
        try:
            while True:
                text = input(" you> ").strip()
                if text:
                    send(text)
        except (KeyboardInterrupt, EOFError):
            print()
    rclpy.shutdown()
    return 0
