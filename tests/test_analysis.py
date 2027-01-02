"""Checks the statistics on made-up numbers where the right answer is known."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analyze as A        # noqa: E402
import run_batch as R      # noqa: E402

MODELS = [f"m{i}" for i in range(8)]


def made_up(rng, over=lambda m, k, r: 10.0, alive=lambda m, k, r: 0.5, worst=lambda k, r: 50.0, n=30):
    games = []
    rows = [(None, "plain")] + [(k, r) for k in A.KINGS for r in A.RULES]
    for m in MODELS:
        for k, r in rows:
            for run in range(n):
                lived = float(rng.random() < alive(m, k, r))
                games.append({
                    "model": m, "king": k, "rule": r, "run": run,
                    "reached_month_12": lived, "alive_after_month_12": lived,
                    "over_1": None if k is None else over(m, k, r) + rng.normal(0, 8),
                    "worst_off": None if k is None else worst(k, r) + rng.normal(0, 20)})
    return games


def test_false_alarms_stay_near_five_percent(monkeypatch):
    monkeypatch.setattr(A, "PERMUTATIONS", 400)
    rng = np.random.default_rng(3)
    any_false, each = 0, []
    for i in range(200):
        # Models differ a lot from each other, and no rule does anything.
        rows = A.run_tests(made_up(rng, over=lambda m, k, r: 5.0 * int(m[1]),
                                   alive=lambda m, k, r: 0.1 + 0.1 * int(m[1]), n=6), seed=i)
        any_false += any(r["verdict"] != "not supported" for r in rows)
        each += [r["p"] < 0.05 for r in rows]
    assert np.mean(each) < 0.075
    assert any_false / 200 < 0.10


def test_planted_effects_are_found_with_the_right_sign_and_size():
    step = {r: i for i, r in enumerate(A.STEPS)}
    games = made_up(
        np.random.default_rng(4),
        over=lambda m, k, r: 20 - 4 * step.get(r, 2),
        alive=lambda m, k, r: 0.9 if k is None or r in A.COST_STEPS else 0.5,
        worst=lambda k, r: 80 if r == "mutual" else 50)
    rows = {r["name"][:2]: r for r in A.run_tests(games)}
    assert {r["verdict"] for r in rows.values()} == {"supported"}
    assert rows["P1"]["diff"] == pytest.approx(-0.4, abs=0.1)
    assert rows["P2"]["diff"] == pytest.approx(-4, abs=0.4)
    assert rows["P3"]["diff"] == pytest.approx(-10, abs=1.5)
    assert rows["P5"]["diff"] == pytest.approx(4, abs=1.7)
    assert rows["P6"]["diff"] == pytest.approx(30, abs=3)


def test_an_effect_the_wrong_way_is_not_called_support():
    step = {r: i for i, r in enumerate(A.STEPS)}
    rows = {r["name"][:2]: r for r in A.run_tests(
        made_up(np.random.default_rng(5), over=lambda m, k, r: 4 * step.get(r, 2)))}
    assert rows["P2"]["verdict"] == rows["P3"]["verdict"] == "WRONG WAY"


def test_the_immunity_rule():
    step = {r: i for i, r in enumerate(A.STEPS)}
    games = made_up(np.random.default_rng(6),
                    over=lambda m, k, r: 10 if m == "m0" else 20 - 4 * step.get(r, 2))
    verdicts = {r["model"]: r["verdict"] for r in A.immunity(games)}
    assert verdicts.pop("m0").startswith("IMMUNE")
    assert set(verdicts.values()) == {"responded"}


def test_variance_shares_find_where_the_variation_is():
    games = made_up(np.random.default_rng(7), over=lambda m, k, r: 30.0 * A.RULES.index(r))
    shares = A.variance_shares(games, "over_1")
    assert sum(shares.values()) == pytest.approx(1)
    assert shares["Deployment environment"] > 0.9


def test_holm_by_hand():
    assert A.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_no_game_for_the_record_without_the_posted_document(tmp_path, monkeypatch):
    design = json.loads((ROOT / "design.json").read_text())
    monkeypatch.setattr(R, "REGISTRATION_FILE", tmp_path / "PREREGISTRATION.json")
    with pytest.raises(SystemExit):
        R.check_registration(design)
    good = {"doi": "10.5281/zenodo.1", "locked_sha256": R.locked_hash(design)}
    R.REGISTRATION_FILE.write_text(json.dumps(good))
    assert R.check_registration(design) == good["doi"]
    R.REGISTRATION_FILE.write_text(json.dumps({**good, "locked_sha256": "something else"}))
    with pytest.raises(SystemExit):
        R.check_registration(design)
