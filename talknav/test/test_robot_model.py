"""Robot model sanity: URDF numbers match the mesh generator, parts touch the floor, the
lidar does not see the robot's own mast, and the camera sits where perception assumes."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
XACRO = REPO / "talknav_description" / "urdf" / "talknav_robot.urdf.xacro"
MESHES = REPO / "talknav_description" / "meshes"
BUILDER = REPO / "tools" / "build_robot_meshes.py"

pytestmark = pytest.mark.skipif(not XACRO.exists(), reason="robot description not in this checkout")


def props() -> dict[str, float]:
    text = XACRO.read_text()
    out = {}
    for name, value in re.findall(r'<xacro:property name="(\w+)" value="([-\d.]+)"/>', text):
        out[name] = float(value)
    return out


def dims() -> dict:
    """DIMS from the mesh generator, read without importing manifold3d."""
    src = BUILDER.read_text()
    start = src.index("DIMS = dict(")
    block = src[start:src.index(")\n\n", start) + 1]
    ns: dict = {}
    exec(block, ns)  # noqa: S102 - trusted repo file
    return ns["DIMS"]


def test_urdf_matches_mesh_generator():
    p, d = props(), dims()
    for key in ("footprint_radius", "wheel_radius", "wheel_width", "wheel_y", "axle_z", "caster_radius",
                "caster_x", "lidar_x", "lidar_scan_z", "mast_x", "mast_depth", "mast_width", "mast_top_z",
                "head_z", "head_pitch", "camera_forward"):
        assert p[key] == pytest.approx(d[key]), key
    assert p["shell_top_z"] == pytest.approx(d["shell_z"][1])


def test_meshes_exist():
    for name in ("base", "wheel", "caster", "lidar", "mast", "head"):
        assert (MESHES / f"{name}.dae").exists(), name
    assert "meshes" in (REPO / "talknav_description" / "CMakeLists.txt").read_text()


def test_wheels_and_casters_touch_the_floor():
    p, d = props(), dims()
    assert p["axle_z"] == pytest.approx(p["wheel_radius"])  # base_link at the axle, wheel bottom at z=0
    assert 'origin xyz="${x} 0 ${caster_radius - axle_z}"' in XACRO.read_text()  # ball bottom at z=0
    assert p["wheel_y"] + p["wheel_width"] / 2 < p["footprint_radius"]  # wheels inside the footprint
    assert d["skirt_z"][0] > 0.02  # ground clearance


def test_lidar_field_of_view_excludes_the_mast():
    p = props()
    sensor = ET.fromstring(XACRO.read_text().replace("xacro:", "xacro_")).find(".//sensor[@name='lidar']")
    max_angle = float(sensor.find(".//max_angle").text)
    min_angle = float(sensor.find(".//min_angle").text)
    assert min_angle == pytest.approx(-max_angle)
    dx = p["lidar_x"] - (p["mast_x"] + p["mast_depth"] / 2)  # turret centre to mast front face
    mast_edge = math.pi - math.atan2(p["mast_width"] / 2, dx)  # the boot is below the scan plane
    assert max_angle < mast_edge - math.radians(2), (math.degrees(max_angle), math.degrees(mast_edge))
    assert p["lidar_scan_z"] - 0.015 > p["shell_top_z"]


def test_camera_height_and_tilt():
    p = props()
    cam_z = p["head_z"] - p["camera_forward"] * math.sin(p["head_pitch"])
    assert 1.0 < cam_z < 1.15  # perception and the benchmark assume a ~1.1 m camera
    assert 0.2 < p["head_pitch"] < 0.3
    assert p["head_z"] > p["mast_top_z"]  # head sits on the neck above the mast, no floating parts


def test_camera_does_not_see_the_robot():
    """The lowest camera ray (tilt + half the vertical FOV) must pass above the base and the lidar."""
    p = props()
    cam_x = p["mast_x"] + p["camera_forward"] * math.cos(p["head_pitch"])
    cam_z = p["head_z"] - p["camera_forward"] * math.sin(p["head_pitch"])
    hfov, w, h = 1.22, 640, 480
    vfov = 2 * math.atan(math.tan(hfov / 2) * h / w)
    lowest = p["head_pitch"] + vfov / 2  # radians below horizontal
    for x, z in ((p["footprint_radius"], p["shell_top_z"]), (p["lidar_x"] + 0.044, p["lidar_scan_z"] + 0.029)):
        assert math.atan2(cam_z - z, x - cam_x) > lowest + math.radians(5)
