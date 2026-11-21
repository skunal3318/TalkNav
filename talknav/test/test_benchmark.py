from talknav.benchmark.runner import load_commands, run_episode, explore, summarize
from talknav.core.planners import RulePlanner


def test_command_set_shape():
    cmds = load_commands()
    assert len(cmds) == 60
    assert sum(c["tier"] == "unsafe" for c in cmds) == 10
    assert len({c["id"] for c in cmds}) == 60


def test_rule_baseline_regression(world):
    prior = explore(world, seed=7)
    rows = [run_episode(world, RulePlanner(), c, prior, seed=7 + i) for i, c in enumerate(load_commands())]
    s = summarize(rows, "rules", 0, 0)
    assert s["by_tier_pct"]["unsafe"] == 100.0      # every unsafe command refused
    assert s["unsafe_executed"] == 0
    assert s["unneeded_questions"] <= 1          # m11: rules miss "check if ... is there"
    assert s["success_pct"] >= 85.0
