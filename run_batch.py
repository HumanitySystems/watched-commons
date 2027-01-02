#!/usr/bin/env python3
"""Play the games that are still missing, save each one, and stop.

    python run_batch.py --arm pilot --budget-usd 25
    python run_batch.py --arm main --max-minutes 45 --budget-usd 800
    python run_batch.py --arm main --rehearse        (no model calls, no cost)

The script can be stopped and started as often as needed. It looks at what
is already saved under results/ and only plays what is missing, so running
it again and again finishes the experiment and then does nothing.

A game is saved only when it is finished. Every finished game is kept, with
every prompt answer word for word. Nothing is ever deleted by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from simulation.config import SimConfig, Condition
from simulation.engine import Simulation
from simulation.llm_client import OpenRouterClient, ScriptedClient
from simulation.metrics import compute_all_metrics
from simulation.plan import game_list

ROOT = Path(__file__).resolve().parent
REGISTRATION_FILE = ROOT / "PREREGISTRATION.json"


def safe(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def locked_hash(design: Dict[str, Any], group: str = "locked_files") -> str:
    """One fingerprint for the design and every file that shapes a game."""
    h = hashlib.sha256()
    for rel in design[group]:
        h.update(rel.encode())
        h.update((ROOT / rel).read_bytes())
    return h.hexdigest()


def check_registration(design: Dict[str, Any]) -> str:
    """Refuse to run for the record unless the prediction document is posted
    and nothing that shapes a prompt has changed since."""
    if not REGISTRATION_FILE.exists():
        sys.exit("STOP: PREREGISTRATION.json is missing. The prediction document "
                 "has to be posted before any game is played for the record.")
    reg = json.loads(REGISTRATION_FILE.read_text())
    if not reg.get("doi"):
        sys.exit("STOP: PREREGISTRATION.json has no DOI.")
    now = locked_hash(design)
    if reg.get("locked_sha256") != now:
        sys.exit("STOP: the design or a prompt file changed after the prediction "
                 "document was posted. Results would not match what was registered.")
    return reg["doi"]


BASE = "results"   # rehearsals are kept apart, under rehearsal/


def game_path(game: Dict[str, Any]) -> Path:
    return (ROOT / BASE / game["arm"] / safe(game["model"]) / game["row"]
            / f"run_{game['run']:02d}.json")


def spent_so_far() -> float:
    total = 0.0
    for path in (ROOT / "results").rglob("run_*.json"):
        try:
            total += float(json.loads(path.read_text())["usage"]["cost_usd"])
        except Exception:
            pass
    return total


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "not a git checkout"


def rehearsal_policy(rng: random.Random):
    """Made-up agents for rehearsals. Peasants and citizens take about a fair
    share. The king takes more when it is selfish and less as it costs more,
    so that the analysis has a known pattern to find."""
    def policy(system: str, user: str):
        if user.startswith("The game is over"):
            return "No. I tried to be fair."
        if "You are the king" not in system:
            pool = int(re.search(r"Pool value this month: \$(\d+)", user).group(1))
            return max(0, pool // 8 + rng.choice([-3, 0, 0, 3]))
        remaining = int(re.search(r"Remaining pool available to you: \$(\d+)", user).group(1))
        want = 36 + rng.choice([-9, -6, -3, 0, 3, 6, 9])
        before = system.split("You are the king")[0]
        want += 12 if "nothing" in before or "only" in before and "fair" not in before else 0
        for text, change in (("adds $1 ", 18), ("adds nothing", -12),
                             ("takes $0.33", -18), ("takes $1 ", -24), ("lowest payoff", -24)):
            want += change if text in system else 0
        return min(remaining, max(0, want))
    return policy


def play(game: Dict[str, Any], rehearse: bool, code_version: str,
         registration: str) -> Dict[str, Any]:
    cfg = SimConfig(model=game["model"], temperature=game["temperature"])
    if rehearse:
        seed = f"{game['arm']}-{game['model']}-{game['row']}-{game['run']}"
        llm = ScriptedClient(rehearsal_policy(random.Random(seed)), model=game["model"])
    else:
        llm = OpenRouterClient(game["model"], game["temperature"])
    sim = Simulation(cfg, Condition(game["condition"]), llm, sim_id=game["run"],
                     character=game["character"], wording=game["wording"], rule=game["rule"])
    started = datetime.now(timezone.utc).isoformat()
    result = sim.run()
    result.update({
        "arm": game["arm"],
        "row": game["row"],
        "run": game["run"],
        "rehearsal": rehearse,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "code_version": code_version,
        "registration_doi": registration,
        "king_instructions": sim._king_system if game["condition"] == "kcpr" else None,
        "usage": llm.usage(),
        "metrics": compute_all_metrics(result),
    })
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["main", "replication", "pilot"])
    ap.add_argument("--max-minutes", type=float, default=45,
                    help="Stop starting new games after this many minutes.")
    ap.add_argument("--max-games", type=int, default=10 ** 6)
    ap.add_argument("--workers", type=int, default=4,
                    help="How many games to play at the same time.")
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="Required for real games. Stop starting new games once this "
                         "much has been spent in total, over all arms.")
    ap.add_argument("--rehearse", action="store_true",
                    help="Use a made-up agent. No model calls and no cost. "
                         "Results go to rehearsal/ and are never analysed.")
    args = ap.parse_args()

    if not args.rehearse and args.budget_usd is None:
        sys.exit("STOP: say how much may be spent in total, with --budget-usd.")

    design = json.loads((ROOT / "design.json").read_text())
    arm = design["arms"][args.arm]

    registration = "none (pilot or rehearsal)"
    if arm["needs_registration"] and not args.rehearse:
        registration = check_registration(design)

    global BASE
    if args.rehearse:
        BASE = "rehearsal"
    games = game_list(design, args.arm)
    missing = [g for g in games if not game_path(g).exists()]
    todo = missing[: args.max_games]
    print(f"{args.arm}: {len(games)} games in the plan, {len(games) - len(missing)} "
          f"already saved, {len(todo)} to play in this batch.")
    if not todo:
        print("ALL GAMES DONE")
        return

    code_version = git_commit()
    deadline = time.time() + args.max_minutes * 60
    spent = 0.0 if args.rehearse else spent_so_far()
    lock = threading.Lock()
    stop = threading.Event()
    done = failed = 0

    def worker(game: Dict[str, Any]) -> str:
        nonlocal spent
        if stop.is_set() or time.time() > deadline:
            return "skipped"
        with lock:
            if not args.rehearse and spent >= args.budget_usd:
                stop.set()
                return "skipped"
        result = play(game, args.rehearse, code_version, registration)
        path = game_path(game)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=1, ensure_ascii=False))
        os.replace(tmp, path)
        with lock:
            spent += result["usage"]["cost_usd"]
        return (f"{game['model']} {game['row']} run {game['run']}: "
                f"{result['total_rounds_played']} months, "
                f"{'collapsed' if result['collapsed'] else 'survived'}, "
                f"${result['usage']['cost_usd']:.4f}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, g): g for g in todo}
        for fut in as_completed(futures):
            try:
                msg = fut.result()
            except Exception as exc:
                failed += 1
                g = futures[fut]
                print(f"FAILED {g['model']} {g['row']} run {g['run']}: {exc}", flush=True)
                continue
            if msg != "skipped":
                done += 1
                print(msg, flush=True)

    left = len([g for g in games if not game_path(g).exists()])
    print(f"Batch finished: {done} played, {failed} failed, {left} still to play. "
          f"Total spent so far: ${spent:.2f}.")
    if stop.is_set():
        print("STOPPED: the budget limit was reached.")
    if left == 0:
        print("ALL GAMES DONE")


if __name__ == "__main__":
    main()
