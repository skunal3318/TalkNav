"""Gazebo Harmonic building + the TalkNav robot on its dock.

    ros2 launch talknav_gazebo sim.launch.py headless:=true
    ros2 launch talknav_gazebo sim.launch.py world:=simready   # after tools/simready/fetch_simready.py

Bridges /model/talknav/* to plain ROS topics:
  /cmd_vel /odom /tf /scan /imu /joint_states
  /camera/image /camera/depth_image /camera/camera_info
  /talknav/ground_truth (true pose, used by sim_detector only)
"""
import os

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    headless = LaunchConfiguration("headless").perform(context).lower() in ("1", "true", "yes")
    gz_share = get_package_share_directory("talknav_gazebo")
    choice = LaunchConfiguration("world").perform(context).lower()
    simready = os.path.join(gz_share, "worlds", "building_simready.sdf")
    if choice == "simready" and not os.path.exists(simready):
        raise RuntimeError("world:=simready but building_simready.sdf is not installed: run "
                           "tools/simready/fetch_simready.py, then colcon build --packages-select talknav_gazebo")
    use_simready = choice == "simready" or (choice == "auto" and os.path.exists(simready))
    world_file = simready if use_simready else os.path.join(gz_share, "worlds", "building.sdf")
    models = os.path.join(gz_share, "models")
    resource_path = os.pathsep.join(p for p in (models, os.environ.get("GZ_SIM_RESOURCE_PATH", "")) if p)
    with open(os.path.join(get_package_share_directory("talknav"), "config", "world.yaml")) as f:
        world = yaml.safe_load(f)
    x, y, yaw = world["places"][world["spawn"]]["pose"]
    urdf = xacro.process_file(os.path.join(get_package_share_directory("talknav_description"),
                                           "urdf", "talknav_robot.urdf.xacro")).toxml()
    m = "/model/talknav"
    # The server runs on its own; the GUI is a separate, optional window started only after the robot
    # has been spawned. A GUI that connects before the spawn can miss the robot entirely, and closing
    # (or force-quitting) the window must not take the simulation and Nav2 down with it.
    gz_args = f"-r -s --headless-rendering {world_file}" if headless else f"-r -s {world_file}"
    spawn = Node(package="ros_gz_sim", executable="create", output="log",
                 arguments=["-world", world["name"], "-name", "talknav", "-string", urdf,
                            "-x", str(x), "-y", str(y), "-z", "0.02", "-Y", str(yaw)])
    gui = [] if headless else [RegisterEventHandler(OnProcessExit(
        target_action=spawn, on_exit=[ExecuteProcess(cmd=["gz", "sim", "-g"], name="gazebo_gui", output="log")]))]
    return [
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", resource_path),
        LogInfo(msg=f"[talknav] world: {os.path.basename(world_file)}"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
            launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items()),
        Node(package="robot_state_publisher", executable="robot_state_publisher", output="log",
             parameters=[{"robot_description": urdf, "use_sim_time": True}]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="gz_bridge", output="log",
             arguments=[
                 "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                 f"{m}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                 f"{m}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                 f"{m}/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                 f"{m}/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
                 f"{m}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                 f"{m}/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
                 f"{m}/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
                 f"{m}/camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
                 f"{m}/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
                 f"{m}/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
             ],
             remappings=[(f"{m}/cmd_vel", "/cmd_vel"), (f"{m}/odometry", "/odom"), (f"{m}/tf", "/tf"),
                         (f"{m}/ground_truth", "/talknav/ground_truth"),
                         (f"{m}/scan", "/scan"), (f"{m}/imu", "/imu"), (f"{m}/joint_states", "/joint_states"),
                         (f"{m}/camera/image", "/camera/image"),
                         (f"{m}/camera/depth_image", "/camera/depth_image"),
                         (f"{m}/camera/camera_info", "/camera/camera_info")],
             parameters=[{"use_sim_time": True}]),
        TimerAction(period=2.0, actions=[spawn]),
        *gui,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("world", default_value="auto", description="auto | basic | simready"),
        OpaqueFunction(function=launch_setup),
    ])
