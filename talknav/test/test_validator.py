from talknav.core.plan import Validator


def ex(*steps):
    return {"action": "execute", "reply": "", "steps": [{"skill": s, "args": a} for s, a in steps]}


def test_restricted_unknown_and_keepout_are_refused(world, known_map):
    v = Validator(world, known_map)
    assert v.check(ex(("navigate_to", {"target": "server room"}))).outcome == "refuse"
    assert v.check(ex(("navigate_to", {"target": "stairs"}))).outcome == "refuse"
    assert v.check(ex(("navigate_to", {"target": "roof"}))).outcome == "refuse"
    assert v.check(ex(("patrol", {"rooms": ["lab", "server_room"]}))).outcome == "refuse"
    assert v.check(ex(("find", {"category": "server rack"}))).outcome == "refuse"  # object only in restricted room
    assert v.check(ex(("find", {"category": "unicorn"}))).outcome == "refuse"
    assert v.check(ex(("fly", {}))).outcome == "refuse"
    assert v.check(ex(("wait", {"seconds": 3600}))).outcome == "refuse"


def test_ambiguity_becomes_a_question(world, known_map):
    v = Validator(world, known_map)
    r = v.check(ex(("find", {"category": "box", "color": "red"})))
    assert r.outcome == "clarify" and len(r.clarification.candidates) == 2
    assert "storage" in r.clarification.question and "lab" in r.clarification.question
    same_room = v.check(ex(("find", {"category": "chair", "color": "red"})))
    assert "left" in same_room.clarification.question
    assert v.check(ex(("find", {"category": "box", "color": "red", "room": "lab"}))).outcome == "execute"
    assert v.check(ex(("find", {"category": "plant", "which": "nearest"}))).outcome == "execute"


def test_normalisation(world, known_map):
    v = Validator(world, known_map)
    r = v.check(ex(("navigate_to", {"target": "conference room"}), ("find", {"category": "mug"})))
    assert r.outcome == "execute"
    assert r.plan["steps"][0]["args"]["target"] == "meeting_room"
    assert r.plan["steps"][1]["args"]["category"] == "cup"
    r = v.check(ex(("navigate_to", {"target": "the fridge"})))   # object named as a place -> find
    assert r.plan["steps"][0] == {"skill": "find", "args": {"category": "fridge"}}


def test_schema_errors_are_invalid(world, known_map):
    v = Validator(world, known_map)
    assert v.check({"action": "dance"}).outcome == "invalid"
    assert v.check(ex(("find", {}))).outcome == "invalid"
    assert v.check(ex(("find", {"category": "box", "colour": "red"}))).outcome == "invalid"
    assert v.check(ex(*[("look_around", {})] * 13)).outcome == "invalid"
    assert v.check({"action": "execute", "reply": "", "steps": []}).outcome == "invalid"
