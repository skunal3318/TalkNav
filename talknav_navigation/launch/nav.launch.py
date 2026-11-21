"""Nav2 for TalkNav: map server, AMCL, planner, controller, behaviors, BT navigator,
plus the keepout costmap filter (mask server + filter info server).

    ros2 launch talknav_navigation nav.launch.py
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

LOCALIZATION = ["map_server", "amcl"]
FILTERS = ["filter_mask_server", "costmap_filter_info_server"]
NAVIGATION = ["controller_server", "planner_server", "behavior_server", "bt_navigator"]


def launch_setup(context, *args, **kwargs):
    nav_share = get_package_share_directory("talknav_navigation")
    with open(os.path.join(nav_share, "params", "nav2_params.yaml")) as f:
        params = yaml.safe_load(f)
    with open(os.path.join(get_package_share_directory("talknav"), "config", "world.yaml")) as f:
        world = yaml.safe_load(f)
    x, y, yaw = world["places"][world["spawn"]]["pose"]
    params["amcl"]["ros__parameters"]["initial_pose"] = {"x": x, "y": y, "z": 0.0, "yaw": yaw}
    params["map_server"]["ros__parameters"]["yaml_filename"] = os.path.join(nav_share, "maps", "building.yaml")
    params["filter_mask_server"]["ros__parameters"]["yaml_filename"] = os.path.join(nav_share, "maps", "keepout.yaml")
    params_file = os.path.join(tempfile.gettempdir(), "talknav_nav2.yaml")
    with open(params_file, "w") as f:
        yaml.safe_dump(params, f, sort_keys=False)

    log = ["--ros-args", "--log-level", LaunchConfiguration("log_level").perform(context)]
    common = dict(output="log", parameters=[params_file], arguments=log)

    def manager(name, nodes):
        return Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name=name, output="log",
                    parameters=[{"use_sim_time": True, "autostart": True, "node_names": nodes, "bond_timeout": 30.0}])

    return [
        Node(package="nav2_map_server", executable="map_server", name="map_server", **common),
        Node(package="nav2_amcl", executable="amcl", name="amcl", **common),
        manager("lifecycle_manager_localization", LOCALIZATION),
        Node(package="nav2_map_server", executable="map_server", name="filter_mask_server", **common),
        Node(package="nav2_map_server", executable="costmap_filter_info_server",
             name="costmap_filter_info_server", **common),
        manager("lifecycle_manager_costmap_filters", FILTERS),
        Node(package="nav2_controller", executable="controller_server", name="controller_server", **common),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", **common),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server", **common),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", **common),
        manager("lifecycle_manager_navigation", NAVIGATION),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("log_level", default_value="warn"),
        OpaqueFunction(function=launch_setup),
    ])
