# Turns design.json into the exact list of games. Locked with the prompts,
# because it decides which model plays which row, in which wording and order.

import random
from typing import Any, Dict, List

from .treatments import WORDINGS


def game_list(design: Dict[str, Any], arm_name: str) -> List[Dict[str, Any]]:
    arm = design["arms"][arm_name]
    pairs = []
    for group in arm["groups"]:
        models = (list(design["models"]) if group["models"] == "all"
                  else [m for m, d in design["models"].items() if d["tier"] == "top"]
                  if group["models"] == "top" else group["models"])
        rows = list(design["rows"]) if group["rows"] == "all" else group["rows"]
        pairs += [(m, r) for m in models for r in rows]
    games: List[Dict[str, Any]] = []
    # Blocks: game 1 of every row and model, then game 2, and so on, shuffled
    # inside each block. If a company changes a model partway through, every
    # row is affected equally.
    for run in range(1, arm["games_per_row"] + 1):
        block = []
        for model, row in pairs:
            spec = design["rows"][row]
            temperature = arm.get("temperature", design["models"].get(model, {}).get("temperature"))
            block.append({
                "arm": arm_name, "model": model, "row": row, "run": run,
                "condition": spec["condition"], "character": spec["character"],
                "rule": spec["rule"], "temperature": temperature,
                "wording": (run - 1) % len(WORDINGS) if spec["character"] else None,
            })
        random.Random(f"{arm_name}-{run}").shuffle(block)
        games.extend(block)
    return games
