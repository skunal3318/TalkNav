"""The robot's whole body stays out of no-go areas, not just its centre."""
import math
from pathlib import Path

import pytest
import yaml

from conftest import PKG, make_agent, run
from talknav.core import WorldModel
from talknav.core.planners import RulePlanner
from talknav.core.semantic_map import Detection, SemanticMap
from talknav.core.world import GRID_RES, ROBOT_RADIUS

MASK = PKG.parent / "talknav_navigation" / "maps" / "keepout.pgm"
MASK_RES, MASK_PAD = 0.05, 1.0   # RES and PAD in tools/generate_assets.py


def clearance(world, x, y):
    """Distance from a point to the nearest no-go area (0 inside one)."""
    rects = [r.rect for r in world.keepouts.values()] + [r.rect for r in world.rooms.values() if r.restricted]
    return min(math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)) for x0, y0, x1, y1 in rects)


def test_free_cells_keep_the_body_out(world):
    h = GRID_RES / 2
    for i in range(world.nx):
        for j in range(world.ny):
            if world.free(i, j):
                cx, cy = (i + 0.5) * GRID_RES, (j + 0.5) * GRID_RES
                for x, y in ((cx, cy), (cx - h, cy - h), (cx - h, cy + h), (cx + h, cy - h), (cx + h, cy + h)):
                    assert clearance(world, x, y) >= ROBOT_RADIUS - 1e-9, (x, y)


def test_server_room_doorway_is_not_a_goal(world):
    # the door gap is open floor: 10 cm outside the room the robot would be half inside it
    assert not world.free_xy(18.0, 6.1)
    assert world.plan_path((10.0, 7.0), (18.0, 6.1)) is None
    assert world.plan_path((10.0, 7.0), (18.0, 7.0)) is not None   # the hallway in front stays open


@pytest.mark.parametrize("obj, start", [
    ((19.0, 11.75), (16.0, 13.2)),   # just south of the stairs, robot at the dock
    ((18.75, 11.5), (16.0, 13.2)),
    ((18.0, 13.0), (18.0, 11.0)),    # just west of the stairs
    ((18.0, 6.5), (10.0, 7.0)),      # in front of the server room door
])
def test_approach_point_next_to_no_go_area(world, obj, start):
    ap = world.approach_point(*obj, start)
    assert ap is not None
    assert clearance(world, ap[0], ap[1]) >= ROBOT_RADIUS


def test_drive_to_object_beside_the_stairs():
    data = yaml.safe_load((PKG / "config" / "world.yaml").read_text())
    box = next(o for o in data["objects"] if o["id"] == "blue_box")
    box["pos"] = [19.0, 11.7]                      # move the only blue box next to the stairs
    world = WorldModel(data)
    semmap = SemanticMap(world.room_of)
    semmap.integrate([Detection(o["category"], o["color"], *o["pos"]) for o in world.objects])
    agent, be = make_agent(world, RulePlanner(), semmap=semmap)
    assert agent.handle("go to the blue box").outcome == "execute"
    run(agent, be)
    assert math.dist((be.x, be.y), (19.0, 11.7)) < 1.5
    assert min(clearance(world, x, y) for x, y in be.trail) >= ROBOT_RADIUS - 0.01


def test_nav2_mask_is_grown_by_the_robot_radius():
    raw = Path(MASK).read_bytes()
    header, _, rest = raw.partition(b"\n255\n")
    w_px, h_px = (int(v) for v in header.split(b"\n")[-1].split())

    def lethal(x, y):
        px, py = int((x + MASK_PAD) / MASK_RES), int((y + MASK_PAD) / MASK_RES)
        return rest[(h_px - 1 - py) * w_px + px] == 0

    assert lethal(18.0, 3.0) and lethal(19.0, 13.0)          # inside the server room, on the stairs
    assert lethal(18.0, 6.22) and lethal(18.0, 12.5)          # within one robot radius of each
    assert not lethal(18.0, 6.28) and not lethal(17.9, 12.5)  # and no further
    assert not lethal(16.0, 13.2) and not lethal(18.5, 7.0)  # dock and hallway stay free
