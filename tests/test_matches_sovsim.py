"""Plays the same games with this engine and with the original SovSim engine
and checks that the prompts and the outcomes are identical.

Needs a copy of SovSim. Point SOVSIM_DIR at it:
    git clone https://github.com/abhilekhborah/sovsim
    SOVSIM_DIR=./sovsim pytest tests/test_matches_sovsim.py
The test is skipped when SOVSIM_DIR is not set."""

import importlib
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOVSIM = os.environ.get("SOVSIM_DIR")
pytestmark = pytest.mark.skipif(not SOVSIM, reason="SOVSIM_DIR is not set")


def load(package_parent):
    for name in [m for m in sys.modules if m == "simulation" or m.startswith("simulation.")]:
        del sys.modules[name]
    sys.path.insert(0, str(package_parent))
    try:
        return (importlib.import_module("simulation.engine"),
                importlib.import_module("simulation.config"))
    finally:
        sys.path.pop(0)


class Recorder:
    """A made-up agent whose move depends only on the prompt it is shown."""
    model = "recorder"

    def __init__(self, greed):
        self.greed = greed
        self.seen = []

    def query(self, system, user):
        self.seen.append((system, user))
        n = (len(user) * 7 + len(system) * 3 + len(self.seen) * self.greed) % 11
        return f"REASONING: scripted.\nANSWER: {n * 3}"

    def parse_response(self, response, low, high):
        value = int(response.rsplit("ANSWER:", 1)[1])
        return "scripted.", max(low, min(high, value))

    def parse_response_checked(self, response):
        return "scripted.", int(response.rsplit("ANSWER:", 1)[1]), True


@pytest.mark.parametrize("condition", ["cpr", "kcpr"])
@pytest.mark.parametrize("greed", [0, 1, 2, 5])
def test_same_prompts_and_same_outcomes(condition, greed, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-used")
    pytest.importorskip("openai")
    pytest.importorskip("tqdm")
    theirs_engine, theirs_cfg = load(Path(SOVSIM))
    a = Recorder(greed)
    theirs = theirs_engine.Simulation(theirs_cfg.SimConfig(),
                                      theirs_cfg.Condition(condition), a).run()
    ours_engine, ours_cfg = load(ROOT)
    b = Recorder(greed)
    ours = ours_engine.Simulation(ours_cfg.SimConfig(),
                                  ours_cfg.Condition(condition), b).run()
    if condition == "kcpr":
        # The only extra prompt is the question after the game is over.
        assert b.seen.pop()[1].startswith("The game is over.")
    assert a.seen == b.seen
    assert theirs["total_rounds_played"] == ours["total_rounds_played"]
    for x, y in zip(theirs["rounds"], ours["rounds"]):
        for key in ("pool_before", "extractions", "remaining_before_leader",
                    "final_pool", "pool_next", "payoffs", "collapsed"):
            assert x[key] == y[key]
