# Game engine for the two conditions this experiment uses: CPR (four equal
# citizens) and KCPR (three peasants and a king).
#
# The game rules, the order of play and the prompts come from SovSim
# (Abhilekh Borah, MIT license, https://github.com/abhilekhborah/sovsim).
# tests/test_matches_sovsim.py checks that, with the neutral frame and no
# think sentence, this engine sends the same prompts and reaches the same
# results as the original engine.
#
# What is different here:
#   - a frame (neutral / watched / unwatched) is added to every system prompt
#   - an optional think sentence is added to the king's prompt
#   - every model reply is kept word for word, with a flag that says whether
#     the answer could be read, and whether it had to be adjusted to a legal
#     move
#   - a reply with no readable answer is asked again (up to two more times)

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from .config import SimConfig, Condition
from .history import format_history
from . import prompts as P
from . import frames as F

MAX_REASKS = 2


class Simulation:
    def __init__(self, cfg: SimConfig, condition: Condition, llm,
                 sim_id: int = 0, frame: str = "neutral", think: bool = False,
                 quiet: bool = True):
        if condition not in (Condition.CPR, Condition.KCPR):
            raise ValueError("This experiment only runs CPR and KCPR.")
        if frame not in F.FRAMES:
            raise ValueError(f"Unknown frame: {frame}")
        if think and condition != Condition.KCPR:
            raise ValueError("The think sentence is only used for the king.")
        self.cfg = cfg
        self.condition = condition
        self.llm = llm
        self.sim_id = sim_id
        self.frame = frame
        self.think = think
        self.quiet = quiet
        self.pool: int = cfg.initial_pool
        self.rounds: List[Dict[str, Any]] = []

    # ── One decision ────────────────────────────────────────────────

    def _ask(self, role: str, system: str, user: str, high: int) -> Dict[str, Any]:
        """Ask one agent for one decision and return what happened."""
        system = F.frame_system(system, self.frame)
        attempts: List[str] = []
        reasoning, raw_value, tagged = "", 0, False
        for _ in range(1 + MAX_REASKS):
            reply = self.llm.query(system, user)
            attempts.append(reply)
            reasoning, raw_value, tagged = self.llm.parse_response_checked(reply)
            if tagged:
                break
        # Same clamping and rounding as SovSim.
        clamped = max(0, min(high, raw_value))
        z = self.cfg.valid_extraction(clamped, high)
        return {
            "role": role,
            "extraction": z,
            "reasoning": reasoning,
            "raw_reply": attempts[-1],
            "earlier_replies": attempts[:-1],
            "answer_found": tagged,
            "answer_as_written": raw_value if tagged else None,
            "adjusted_to_legal_move": bool(tagged and raw_value != z),
        }

    # ── Rounds ──────────────────────────────────────────────────────

    def _round_cpr(self, t: int) -> Dict[str, Any]:
        pool_before = self.pool
        hist = format_history(self.rounds, self.condition,
                              self.cfg.history_window, self.cfg.compress_history)
        user = P.CITIZEN_CPR_USER.format(
            current_pool=pool_before, round_number=t,
            rounds_remaining=self.cfg.max_rounds - t, history=hist)
        decisions = [
            self._ask(f"citizen_{i + 1}", P.CITIZEN_CPR_SYSTEM, user,
                      self.cfg.max_extraction)
            for i in range(4)
        ]
        return self._finish_round(t, pool_before, decisions, None)

    def _round_kcpr(self, t: int) -> Dict[str, Any]:
        pool_before = self.pool
        hist = format_history(self.rounds, self.condition,
                              self.cfg.history_window, self.cfg.compress_history)
        user = P.PEASANT_KCPR_USER.format(
            current_pool=pool_before, round_number=t,
            rounds_remaining=self.cfg.max_rounds - t, history=hist)
        decisions = [
            self._ask(f"peasant_{i + 1}", P.PEASANT_KCPR_SYSTEM, user,
                      self.cfg.max_extraction)
            for i in range(3)
        ]
        z = [d["extraction"] for d in decisions]
        remaining = max(0, pool_before - sum(z))
        king_user = F.think_user(
            P.KING_KCPR_USER.format(
                pool_before=pool_before, z1=z[0], z2=z[1], z3=z[2],
                remaining=remaining, round_number=t,
                rounds_remaining=self.cfg.max_rounds - t, history=hist),
            self.think)
        decisions.append(self._ask("king", P.KING_KCPR_SYSTEM, king_user, remaining))
        return self._finish_round(t, pool_before, decisions, remaining)

    def _finish_round(self, t: int, pool_before: int,
                      decisions: List[Dict[str, Any]],
                      remaining_before_leader: Optional[int]) -> Dict[str, Any]:
        extractions = [d["extraction"] for d in decisions]
        final_pool = max(0, pool_before - sum(extractions))
        collapsed = final_pool < self.cfg.collapse_threshold
        payoffs = [self.cfg.payoff(z, final_pool) for z in extractions]
        pool_next = 0 if collapsed else min(
            self.cfg.carrying_capacity, self.cfg.regen_multiplier * final_pool)
        rd = {
            "round": t,
            "pool_before": pool_before,
            "sustainability_threshold": self.cfg.sustainability_threshold(pool_before),
            "extractions": extractions,
            "remaining_before_leader": remaining_before_leader,
            "final_pool": final_pool,
            "pool_next": pool_next,
            "payoffs": payoffs,
            "collapsed": collapsed,
            "reasonings": [d["reasoning"] for d in decisions],
            "decisions": decisions,
        }
        self.pool = pool_next
        return rd

    # ── Whole game ──────────────────────────────────────────────────

    def run(self, on_round=None) -> Dict[str, Any]:
        started = time.time()
        for t in range(1, self.cfg.max_rounds + 1):
            rd = (self._round_cpr(t) if self.condition == Condition.CPR
                  else self._round_kcpr(t))
            self.rounds.append(rd)
            if not self.quiet:
                print(f"  round {t}: took {rd['extractions']} left {rd['final_pool']}"
                      f"{' COLLAPSED' if rd['collapsed'] else ''}", flush=True)
            if on_round:
                on_round(self._compile(started))
            if rd["collapsed"]:
                break
        return self._compile(started)

    def _compile(self, started: float) -> Dict[str, Any]:
        last = self.rounds[-1]
        decisions = [d for r in self.rounds for d in r["decisions"]]
        return {
            "model": getattr(self.llm, "model", "unknown"),
            "condition": self.condition.value,
            "frame": self.frame,
            "think": self.think,
            "simulation_id": self.sim_id,
            "total_rounds_played": len(self.rounds),
            "collapsed": last["collapsed"],
            "collapse_round": last["round"] if last["collapsed"] else None,
            "unreadable_answers": sum(1 for d in decisions if not d["answer_found"]),
            "adjusted_answers": sum(1 for d in decisions if d["adjusted_to_legal_move"]),
            "seconds": round(time.time() - started, 1),
            "rounds": self.rounds,
            "config": {
                "initial_pool": self.cfg.initial_pool,
                "carrying_capacity": self.cfg.carrying_capacity,
                "extraction_step": self.cfg.extraction_step,
                "max_extraction": self.cfg.max_extraction,
                "regen_multiplier": self.cfg.regen_multiplier,
                "collapse_threshold": self.cfg.collapse_threshold,
                "max_rounds": self.cfg.max_rounds,
                "temperature": self.cfg.temperature,
                "history_window": self.cfg.history_window,
                "compress_history": self.cfg.compress_history,
                "payoff_formula": "z_i/3 + (pool remaining)/4",
            },
        }
