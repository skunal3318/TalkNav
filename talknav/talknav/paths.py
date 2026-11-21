"""Find package data whether running from a colcon install or straight from the repo."""
from __future__ import annotations

from pathlib import Path


def share_file(*parts: str) -> str:
    try:
        from ament_index_python.packages import get_package_share_directory
        p = Path(get_package_share_directory("talknav")).joinpath(*parts)
        if p.exists():
            return str(p)
    except Exception:  # not in a ROS environment
        pass
    return str(Path(__file__).resolve().parents[1].joinpath(*parts))


def default_world() -> str:
    return share_file("config", "world.yaml")
