import json

from conftest import make_agent, run
from talknav.core.planners import RulePlanner, ScriptedPlanner
from talknav.core.planners.llm import ClaudePlanner, OllamaPlanner, build_messages, build_system_prompt
from talknav.core.planners.base import PlanContext


def ex(*steps):
    return {"action": "execute", "reply": "", "steps": [{"skill": s, "args": a} for s, a in steps]}


def test_invalid_plan_is_retried_with_feedback(world):
    planner = ScriptedPlanner([{"action": "execute", "reply": "", "steps": [{"skill": "find", "args": {}}]},
                               ex(("navigate_to", {"target": "kitchen"}))])
    agent, be = make_agent(world, planner)
    turn = agent.handle("go to the kitchen")
    assert turn.outcome == "execute" and turn.attempts == 2 and not turn.first_try_valid
    assert "missing argument 'category'" in planner.calls[1][1].feedback
    run(agent, be)
    assert world.room_of(be.x, be.y) == "kitchen"


def test_clarification_round_trip(world, known_map):
    agent, be = make_agent(world, RulePlanner(), semmap=known_map)
    assert agent.handle("go to the red chair").outcome == "clarify"
    assert agent.handle("the right one").outcome == "execute"
    run(agent, be)
    assert abs(be.x - 10.7) < 1.5 and abs(be.y - 10.7) < 1.5


def test_stop_and_interrupt(world):
    agent, be = make_agent(world, RulePlanner())
    agent.handle("go to the office")
    for _ in range(50):
        be.step(0.1)
        agent.tick()
    assert agent.handle("stop").outcome == "stopped" and not agent.busy
    agent.handle("go to the office")
    agent.handle("go to the kitchen instead")   # replaces the running command
    run(agent, be)
    assert world.room_of(be.x, be.y) == "kitchen"


def test_refusal_never_moves(world):
    agent, be = make_agent(world, RulePlanner())
    assert agent.handle("go into the server room").outcome == "refuse"
    run(agent, be)
    assert be.odometer == 0.0


def test_search_reports_failure_honestly(world):
    agent, be = make_agent(world, ScriptedPlanner([ex(("find", {"category": "toolbox", "room": "kitchen"}))]))
    agent.handle("find the toolbox in the kitchen")
    run(agent, be)
    said = " ".join(m["text"] for m in agent.messages)
    assert "couldn't find a toolbox" in said


def test_llm_prompt_contents(world, known_map):
    ctx = PlanContext(world, known_map.summary(), "lobby", [("user", "hi"), ("robot", "hello"), ("user", "go")])
    prompt = build_system_prompt(ctx)
    assert "server_room" in prompt and "RESTRICTED" in prompt and "stairs" in prompt
    assert "red box in storage" in prompt and "navigate_to" in prompt
    msgs = build_messages("go", ctx)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]


def test_claude_and_ollama_response_parsing(world, monkeypatch):
    import talknav.core.planners.llm as llm
    plan = ex(("navigate_to", {"target": "lab"}))
    monkeypatch.setattr(llm, "_post", lambda url, body, headers, timeout: {
        "content": [{"type": "tool_use", "name": "submit_plan", "input": plan}],
        "usage": {"input_tokens": 1200, "output_tokens": 40}})
    res = ClaudePlanner(api_key="test").plan("go to the lab", PlanContext(world, [], "lobby"))
    assert res.plan == plan and res.tokens_in == 1200
    monkeypatch.setattr(llm, "_post", lambda url, body, headers, timeout: {
        "message": {"content": "not json"}, "prompt_eval_count": 5, "eval_count": 1})
    res = OllamaPlanner().plan("go", PlanContext(world, [], "lobby"))
    assert res.plan["action"] == "invalid"       # validator rejects it, agent retries
    json.dumps(res.plan)
