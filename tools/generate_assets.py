#!/usr/bin/env python3
"""Generate every layout-dependent asset from layout/building.yaml.

    python3 tools/generate_assets.py           # write assets
    python3 tools/generate_assets.py --check   # CI: fail if committed assets are stale
"""
from __future__ import annotations

import argparse
import io
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ROOT / "layout" / "building.yaml"
RES = 0.05
PAD = 1.0
KEEPOUT_MARGIN = 0.22   # m, robot radius (ROBOT_RADIUS in talknav/core/world.py): the mask is grown by it

OUT = {
    "world": ROOT / "talknav_gazebo" / "worlds" / "building.sdf",
    "map_pgm": ROOT / "talknav_navigation" / "maps" / "building.pgm",
    "map_yaml": ROOT / "talknav_navigation" / "maps" / "building.yaml",
    "mask_pgm": ROOT / "talknav_navigation" / "maps" / "keepout.pgm",
    "mask_yaml": ROOT / "talknav_navigation" / "maps" / "keepout.yaml",
    "world_model": ROOT / "talknav" / "config" / "world.yaml",
}

COLOR_RGB = {
    "red": "0.85 0.12 0.12", "blue": "0.15 0.35 0.85", "green": "0.15 0.65 0.25",
    "yellow": "0.95 0.80 0.10", "black": "0.08 0.08 0.08", "white": "0.95 0.95 0.95",
    "orange": "0.95 0.50 0.10", "brown": "0.45 0.30 0.15", "gray": "0.5 0.5 0.5",
}
FURNITURE_RGB = {"desk": "0.55 0.40 0.25", "counter": "0.7 0.7 0.7", "bench": "0.6 0.6 0.65",
                 "shelf": "0.5 0.35 0.2", "table": "0.55 0.40 0.25"}
ROUND = {"person", "plant", "bottle", "cup", "fire_extinguisher"}


def load() -> dict:
    with open(LAYOUT) as f:
        return yaml.safe_load(f)


def wall_boxes(layout: dict) -> list[list]:
    """Interior walls (minus door gaps) and the outer shell, as [x0, y0, x1, y1, h, 'wall']."""
    t, h = layout["wall_thickness"], layout["wall_height"]
    W, H = layout["size"]["width"], layout["size"]["height"]
    out = [[0, 0, W, t, h, "wall"], [0, H - t, W, H, h, "wall"],
           [0, 0, t, H, h, "wall"], [W - t, 0, W, H, h, "wall"]]
    for w in layout["walls"]:
        (x0, y0), (x1, y1) = w["from"], w["to"]
        horizontal = y0 == y1
        a, b = (x0, x1) if horizontal else (y0, y1)
        cuts = sorted(w.get("doors", []))
        segs, cur = [], a
        for d0, d1 in cuts:
            if d0 > cur:
                segs.append((cur, d0))
            cur = d1
        if cur < b:
            segs.append((cur, b))
        for s0, s1 in segs:
            if horizontal:
                out.append([s0, y0 - t / 2, s1, y0 + t / 2, h, "wall"])
            else:
                out.append([x0 - t / 2, s0, x0 + t / 2, s1, h, "wall"])
    return [[round(v, 4) if isinstance(v, float) else v for v in b] for b in out]


def object_box(o: dict) -> list:
    (x, y), (sx, sy, sz) = o["pos"], o["size"]
    return [x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2, o["z"] + sz, o["category"]]


# ----------------------------------------------------------------------------- SDF
# floor finish per room (visual only, 1 mm above the ground plane; the lidar never sees it)
FLOOR_RGB = {"office": "0.60 0.47 0.34", "kitchen": "0.86 0.86 0.83", "lab": "0.70 0.72 0.74",
             "server_room": "0.42 0.44 0.47", "hall": "0.80 0.78 0.74", "storage": "0.58 0.58 0.56",
             "meeting_room": "0.42 0.47 0.56", "lobby": "0.88 0.86 0.82"}
WALL_RGB = "0.93 0.92 0.89"


def _mat(rgb: str, spec: str = "0.1 0.1 0.1") -> str:
    return f"<material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse><specular>{spec} 1</specular></material>"


def _box_link(name: str, cx, cy, cz, sx, sy, sz, rgb: str, collide: bool = True) -> str:
    col = (f"\n        <collision name=\"c\"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
           "</collision>") if collide else ""
    return f"""      <link name="{name}">
        <pose>{cx:.3f} {cy:.3f} {cz:.4f} 0 0 0</pose>{col}
        <visual name="v"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.4f}</size></box></geometry>
          {_mat(rgb)}</visual>
      </link>"""


def furniture_name(i: int, kind: str) -> str:
    return f"{kind}_{i}"


def make_world(layout: dict, simready: dict | None = None) -> str:
    """The Gazebo world. `simready` maps object ids / furniture names to converted model names
    (tools/simready/fetch_simready.py); those are <include>d instead of drawn as primitives."""
    simready = simready or {}
    links = []
    for i, (x0, y0, x1, y1, h, kind) in enumerate(wall_boxes(layout)):
        links.append(_box_link(f"wall_{i}", (x0 + x1) / 2, (y0 + y1) / 2, h / 2, x1 - x0, y1 - y0, h, WALL_RGB))
    includes = []
    for i, (x0, y0, x1, y1, h, kind) in enumerate(layout["furniture"]):
        name = furniture_name(i, kind)
        if name in simready:
            includes.append(_include(simready[name], name, (x0 + x1) / 2, (y0 + y1) / 2, 0.0, 0.0))
            continue
        links.append(_box_link(name, (x0 + x1) / 2, (y0 + y1) / 2, h / 2, x1 - x0, y1 - y0, h,
                               FURNITURE_RGB.get(kind, "0.6 0.6 0.6")))
    for name, r in layout["rooms"].items():
        x0, y0, x1, y1 = r["rect"]
        links.append(_box_link(f"floor_{name}", (x0 + x1) / 2, (y0 + y1) / 2, 0.0005, x1 - x0, y1 - y0, 0.001,
                               FLOOR_RGB.get(name, "0.8 0.8 0.8"), collide=False))
    for name, k in layout["keepouts"].items():  # hazard-marked floor (stairs etc.)
        x0, y0, x1, y1 = k["rect"]
        links.append(_box_link(f"keepout_{name}", (x0 + x1) / 2, (y0 + y1) / 2, 0.0015, x1 - x0, y1 - y0, 0.001,
                               "0.95 0.75 0.10", collide=False))
    models = []
    for o in layout["objects"]:
        (x, y), (sx, sy, sz) = o["pos"], o["size"]
        if o["id"] in simready:
            includes.append(_include(simready[o["id"]], o["id"], x, y, o["z"], o.get("yaw", 0.0)))
            continue
        rgb = COLOR_RGB.get(o["color"], "0.5 0.5 0.5")
        if o["category"] in ROUND:
            geom = f"<cylinder><radius>{max(sx, sy) / 2:.3f}</radius><length>{sz:.3f}</length></cylinder>"
        else:
            geom = f"<box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box>"
        models.append(f"""    <model name="{o['id']}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {o['z'] + sz / 2:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry>{geom}</geometry></collision>
        <visual name="v"><geometry>{geom}</geometry>
          {_mat(rgb, "0.2 0.2 0.2")}</visual>
      </link>
    </model>""")
    W, H = layout["size"]["width"], layout["size"]["height"]
    variant = "NVIDIA SimReady assets (tools/simready/fetch_simready.py)" if simready else "primitives"
    return f"""<?xml version="1.0"?>
<!-- GENERATED by tools/generate_assets.py from layout/building.yaml ({variant}). Do not edit by hand. -->
<sdf version="1.9">
  <world name="{layout['name']}">
    <physics name="4ms" type="ignored">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <scene>
      <ambient>0.55 0.55 0.55 1</ambient>
      <background>0.72 0.78 0.85 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>{W / 2} {H / 2} 15 0 0 0</pose>
      <diffuse>0.85 0.84 0.80 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.35 0.25 -0.9</direction>
    </light>
    <light type="directional" name="fill">
      <cast_shadows>false</cast_shadows>
      <pose>{W / 2} {H / 2} 15 0 0 0</pose>
      <diffuse>0.25 0.26 0.30 1</diffuse>
      <specular>0 0 0 1</specular>
      <direction>0.4 -0.3 -0.85</direction>
    </light>
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <pose>{W / 2} {H / 2} 0 0 0 0</pose>
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>{W + 10} {H + 10}</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>{W + 10} {H + 10}</size></plane></geometry>
          {_mat("0.62 0.66 0.60")}</visual>
      </link>
    </model>
    <model name="building">
      <static>true</static>
{chr(10).join(links)}
    </model>
{chr(10).join(models)}
{chr(10).join(includes)}
  </world>
</sdf>
"""


def _include(model: str, name: str, x: float, y: float, z: float, yaw: float) -> str:
    uri = model if "://" in model else f"model://{model}"
    return f"""    <include>
      <uri>{uri}</uri>
      <name>{name}</name>
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>
      <static>true</static>
    </include>"""


# ----------------------------------------------------------------------------- maps
def make_pgm(layout: dict, boxes: list, value_inside: int, value_outside: int, value_pad: int) -> bytes:
    W, H = layout["size"]["width"], layout["size"]["height"]
    w_px, h_px = int(round((W + 2 * PAD) / RES)), int(round((H + 2 * PAD) / RES))
    grid = [[value_pad] * w_px for _ in range(h_px)]

    def fill(x0, y0, x1, y1, v):
        px0, py0 = int((x0 + PAD) / RES), int((y0 + PAD) / RES)
        px1, py1 = int(round((x1 + PAD) / RES)), int(round((y1 + PAD) / RES))
        for py in range(max(py0, 0), min(py1, h_px)):
            row = grid[h_px - 1 - py]
            for px in range(max(px0, 0), min(px1, w_px)):
                row[px] = v

    fill(0, 0, W, H, value_outside)
    for b in boxes:
        fill(b[0], b[1], b[2], b[3], value_inside)
    buf = io.BytesIO()
    buf.write(f"P5\n# generated by tools/generate_assets.py\n{w_px} {h_px}\n255\n".encode())
    for row in grid:
        buf.write(bytes(row))
    return buf.getvalue()


def map_yaml(image: str) -> str:
    return ("# GENERATED by tools/generate_assets.py. Do not edit by hand.\n"
            f"image: {image}\nmode: trinary\nresolution: {RES}\norigin: [{-PAD}, {-PAD}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")


# ----------------------------------------------------------------------------- checks
def validate(layout: dict) -> None:
    names = set(layout["rooms"])
    for o in layout["objects"]:
        if o["category"] not in layout["vocabulary"]:
            raise ValueError(f"object {o['id']}: category {o['category']} missing from vocabulary")
        if o["color"] not in layout["colors"]:
            raise ValueError(f"object {o['id']}: unknown color {o['color']}")
    if layout["spawn"] not in layout["places"]:
        raise ValueError("spawn must be a place")
    ids = [o["id"] for o in layout["objects"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate object ids")
    aliases = {}
    for group in ("rooms", "keepouts", "places"):
        for n, r in layout[group].items():
            for a in r["aliases"]:
                if a in aliases:
                    raise ValueError(f"alias '{a}' used by {aliases[a]} and {n}")
                aliases[a] = n
    assert names


def make_world_model(layout: dict) -> str:
    data = dict(layout)
    data["static_boxes"] = wall_boxes(layout) + [list(b) for b in layout["furniture"]]
    return "# GENERATED by tools/generate_assets.py. Do not edit by hand.\n" + yaml.safe_dump(
        data, sort_keys=False, default_flow_style=None, width=120)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    layout = load()
    validate(layout)
    static = wall_boxes(layout) + list(layout["furniture"])
    floor_objects = [object_box(o) for o in layout["objects"] if o["z"] < 0.3]
    keepout = [r["rect"] for r in layout["rooms"].values() if r.get("restricted")]
    keepout += [k["rect"] for k in layout["keepouts"].values()]
    # Nav2 does not inflate a keepout mask, so grow it here or the robot's body can overlap the area
    m = math.ceil(KEEPOUT_MARGIN / RES) * RES   # whole pixels, rounded up
    keepout = [(x0 - m, y0 - m, x1 + m, y1 + m) for x0, y0, x1, y1 in keepout]
    outputs = {
        OUT["world"]: make_world(layout).encode(),
        OUT["map_pgm"]: make_pgm(layout, static + floor_objects, 0, 254, 205),
        OUT["map_yaml"]: map_yaml("building.pgm").encode(),
        # keepout mask: black (lethal) inside restricted areas, white (no cost) elsewhere
        OUT["mask_pgm"]: make_pgm(layout, keepout, 0, 254, 254),
        OUT["mask_yaml"]: map_yaml("keepout.pgm").encode(),
        OUT["world_model"]: make_world_model(layout).encode(),
    }
    stale = []
    for path, data in outputs.items():
        if args.check:
            if not path.exists() or path.read_bytes() != data:
                stale.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            print(f"wrote {path.relative_to(ROOT)}")
    for p in stale:
        print(f"STALE: {p.relative_to(ROOT)} (run tools/generate_assets.py)")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
