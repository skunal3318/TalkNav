"""One command for the whole TalkNav system.

    ros2 launch talknav_bringup talknav.launch.py                      # rule-based planner
    ros2 launch talknav_bringup talknav.launch.py planner:=claude      # needs ANTHROPIC_API_KEY
    ros2 launch talknav_bringup talknav.launch.py planner:=gemini:gemini-3.5-flash-lite
    ros2 launch talknav_bringup talknav.launch.py planner:=ollama:qwen2.5:7b-instruct
    ros2 launch talknav_bringup talknav.launch.py world:=simready   # NVIDIA SimReady assets
    # chat: http://localhost:8090   or   ros2 run talknav chat

Starts Gazebo (building + robot), Nav2 with the keepout filter, a detector
(perception:=sim | yolo), the TalkNav agent and, optionally, RViz.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def include(pkg, name, **args):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory(pkg), "launch", name)),
        launch_arguments={k: str(v) for k, v in args.items()}.items())


def launch_setup(context, *args, **kwargs):
    get = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    perception = get("perception")
    detector = "yolo_detector" if perception == "yolo" else "sim_detector"
    actions = [
        include("talknav_gazebo", "sim.launch.py", headless=get("headless"), world=get("world")),
        TimerAction(period=6.0, actions=[include("talknav_navigation", "nav.launch.py")]),
        TimerAction(period=8.0, actions=[
            Node(package="talknav", executable=detector, output="screen", parameters=[{"use_sim_time": True}])]),
        TimerAction(period=12.0, actions=[
            Node(package="talknav", executable="agent", output="screen",
                 parameters=[{"use_sim_time": True, "planner": get("planner"), "web_port": int(get("port"))}])]),
    ]
    if get("rviz").lower() in ("1", "true", "yes"):
        rviz = os.path.join(get_package_share_directory("talknav_description"), "rviz", "talknav.rviz")
        actions.append(Node(package="rviz2", executable="rviz2", arguments=["-d", rviz], output="log",
                            parameters=[{"use_sim_time": True}]))
    return actions


def dds_settings():
    if os.environ.get("CYCLONEDDS_URI"):
        return []
    xml = os.path.join(get_package_share_directory("talknav_bringup"), "config", "cyclonedds.xml")
    return [SetEnvironmentVariable("CYCLONEDDS_URI", "file://" + xml)]


def generate_launch_description():
    return LaunchDescription([
        *dds_settings(),
        DeclareLaunchArgument("planner", default_value="rules",
                              description="rules | claude[:model] | gemini[:model] | ollama[:model]"),
        DeclareLaunchArgument("world", default_value="auto",
                              description="auto (SimReady world if built, else basic) | basic | simready"),
        DeclareLaunchArgument("perception", default_value="sim", description="sim | yolo"),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("port", default_value="8090", description="web chat port"),
        OpaqueFunction(function=launch_setup),
    ])
