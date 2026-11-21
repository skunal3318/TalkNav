import math

from talknav.core.semantic_map import Detection, SemanticMap


def test_aliases_and_names(world):
    assert world.resolve_name("the Conference Room") == ("room", "meeting_room")
    assert world.resolve_name("stairwell") == ("keepout", "stairs")
    assert world.resolve_name("me") == ("place", "reception")
    assert world.resolve_name("roof") is None
    assert world.find_names_in("tell me about the kitchen") == [("room", "kitchen")]  # 'me' is not a place here
    assert world.find_category_in(world.strip_names("go to the server room")) is None
    assert world.find_category_in("the red tool box") == "toolbox"


def test_no_path_into_restricted_areas(world):
    assert world.plan_path((16.0, 13.2), (18.0, 3.0)) is None      # server room
    assert world.plan_path((16.0, 13.2), (19.0, 13.0)) is None     # stairs
    assert world.plan_path((16.0, 13.2), (3.0, 4.6)) is not None   # office


def test_path_is_collision_free(world):
    pts = [(16.0, 13.2)] + world.plan_path((16.0, 13.2), (3.5, 11.2))
    for a, b in zip(pts, pts[1:]):
        for k in range(21):
            x, y = a[0] + (b[0] - a[0]) * k / 20, a[1] + (b[1] - a[1]) * k / 20
            assert world.free_xy(x, y) or math.dist((x, y), pts[0]) < 0.3


def test_approach_point_faces_object(world):
    x, y, yaw = world.approach_point(2.2, 2.9, (3.0, 4.6))   # laptop on the desk
    assert 0.6 <= math.dist((x, y), (2.2, 2.9)) <= 1.4 and world.free_xy(x, y)
    assert abs(math.atan2(2.9 - y, 2.2 - x) - yaw) < 1e-6


def test_semantic_map_fuses_and_separates(world):
    m = SemanticMap(world.room_of)
    m.integrate([Detection("chair", "red", 9.3, 10.7), Detection("chair", "red", 10.7, 10.7)])
    m.integrate([Detection("chair", "red", 9.35, 10.65), Detection("chair", "blue", 9.3, 10.75)])
    chairs = m.query("chair")
    assert len(chairs) == 2                      # 1.4 m apart: two chairs, not one
    left = min(chairs, key=lambda o: o.x)
    assert left.n_obs == 3 and left.color == "red"   # colour vote beats one wrong reading
    assert left.room == "meeting_room"
    assert m.query("chair", room="kitchen") == []


def test_perception_sees_through_doors_not_walls(world):
    import random
    from talknav.core.perception import simulate_detections, visible_objects
    seen = {o["id"] for o, _ in visible_objects(world, 13.5, 3.2, 0.0)}           # in the lab, facing east
    assert "server_rack_a" not in seen                                            # the wall hides the server room
    seen = {o["id"] for o, _ in visible_objects(world, 18.0, 7.0, -1.5708)}       # hall, looking through its door
    assert "server_rack_a" in seen or "server_rack_b" in seen
    rng = random.Random(0)
    true = (13.5, 3.2, 1.0)
    shifted = (13.8, 3.2, 1.0)                                                    # localisation off by 0.3 m in x
    a = simulate_detections(world, true, random.Random(1), 0.0, p_near=1, p_far=1, color_error=0)
    b = simulate_detections(world, true, random.Random(1), 0.0, p_near=1, p_far=1, color_error=0,
                            report_pose=shifted)
    assert len(a) == len(b) > 0
    assert all(abs((db.x - da.x) - 0.3) < 1e-9 for da, db in zip(a, b))          # error carried into the map
    assert rng
