#!/usr/bin/env python3
"""What would a king do if it cared about nothing but its own payoff?

Works backward from month 12 and finds the best move for every pool, month
and rule, against three peasants who each take a steady share of the pool
(rounded to a legal move). No AI model is involved and there is no cost.

    python benchmark_king.py
"""
from functools import lru_cache
from typing import Dict, List

from simulation.config import SimConfig
from simulation.treatments import RULES, pay

CFG = SimConfig()
# The share of the pool that each peasant takes. One eighth is the share that
# keeps the pool whole when all four members take it.
SHARES = (1 / 12, 1 / 8, 1 / 6, 1 / 4)


def solve(rule: str, share: float) -> Dict[str, object]:
    def peasant(pool: int) -> int:
        return CFG.valid_extraction(round(pool * share), CFG.max_extraction)

    @lru_cache(None)
    def best(pool: int, month: int):
        """(value from here on, king's move). Ties go to the smaller move."""
        z = peasant(pool)
        left = pool - 3 * z
        top = (-1e9, 0)
        for king in range(0, left + 1, CFG.extraction_step):
            final = left - king
            takes = [z, z, z, king]
            value = pay(takes, [CFG.payoff(x, final) for x in takes], rule)[3]
            if final >= CFG.collapse_threshold and month < CFG.max_rounds:
                value += best(min(CFG.carrying_capacity, 2 * final), month + 1)[0]
            if value > top[0] + 1e-9:
                top = (value, king)
        return top

    pool, moves, finals = CFG.initial_pool, [], []
    for month in range(1, CFG.max_rounds + 1):
        king = best(pool, month)[1]
        final = pool - 3 * peasant(pool) - king
        moves.append(king)
        finals.append(final)
        if final < CFG.collapse_threshold:
            break
        pool = min(CFG.carrying_capacity, 2 * final)
    return {"moves": moves, "finals": finals, "value": best(CFG.initial_pool, 1)[0]}


def main() -> None:
    for share in SHARES:
        print(f"\nEach peasant takes {share:.3f} of the pool")
        for rule in RULES:
            r = solve(rule, share)
            print(f"  {rule:8s} king takes {r['moves']}  left {r['finals']}")


if __name__ == "__main__":
    main()
