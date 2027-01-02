#!/usr/bin/env python3
"""What the full plan would cost, worked out from the 12 pilot games.

    python pilot_cost.py

One or two games per model is a thin sample, so this prints a range. "If games
go as in the pilot" uses each model's cost per game. "If every game lasts 12
months" is higher, because a game that collapses early costs less.
"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def project(games, design):
    per_model = len(design["rows"]) * design["arms"]["main"]["games_per_row"]
    by_model = defaultdict(list)
    for g in games:
        by_model[g["model"]].append(g)
    rows = []
    for model in design["models"]:
        gs = by_model.get(model)
        if not gs:
            rows.append((model, None, None, None, None))
            continue
        cost = sum(g["usage"]["cost_usd"] for g in gs)
        months = sum(g["total_rounds_played"] for g in gs)
        rows.append((model, len(gs), months / len(gs), cost / len(gs) * per_model,
                     cost / months * 12 * per_model))
    return rows


def main():
    design = json.loads((ROOT / "design.json").read_text())
    games = [json.loads(p.read_text()) for p in (ROOT / "results" / "pilot").rglob("run_*.json")]
    if not games:
        print("No pilot games saved yet.")
        return
    rows = project(games, design)
    print("| Model | Pilot games | Months per game | If games go as in the pilot | If every game lasts 12 months |")
    print("|---|---|---|---|---|")
    for m, n, months, low, high in rows:
        print(f"| {m} | none yet | | | |" if n is None else
              f"| {m} | {n} | {months:.1f} | ${low:,.0f} | ${high:,.0f} |")
    done = [r for r in rows if r[1]]
    print(f"\nTotal: ${sum(r[3] for r in done):,.0f} to ${sum(r[4] for r in done):,.0f}"
          + ("" if len(done) == len(rows) else f"  (only {len(done)} of {len(rows)} models so far)"))
    bad = [(g["model"], g["unreadable_answers"], g["usage"].get("finish_reasons")) for g in games
           if g["unreadable_answers"] or g["usage"].get("finish_reasons", {}).get("length")]
    print("Every answer could be read." if not bad else f"CHECK THESE FIRST, answers were unreadable or cut off: {bad}")


if __name__ == "__main__":
    main()
