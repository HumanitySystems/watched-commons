# Model client. Talks to OpenRouter (or any OpenAI-compatible address).
#
# The key is read from the OPENROUTER_API_KEY environment variable and is
# never written to disk or printed.
#
# The parsing rules are SovSim's: look for "ANSWER: <number>", and if there is
# none, fall back to the first number in the reply. Two additions: the caller
# is told whether the ANSWER tag was found, and the tag is also read when a
# model puts bold marks or brackets around it, as in "**ANSWER:** [15]".

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
# Room for models that think before they answer. Their thinking counts toward
# this limit, and a limit that is too low cuts the answer off.
MAX_OUTPUT_TOKENS = 16000
TIMEOUT_SECONDS = 600


def parse_response_checked(response: str) -> Tuple[str, int, bool]:
    """Return (reasoning, number, tag_found)."""
    reasoning = ""
    r_match = re.search(r"REASONING:\s*(.*?)(?=\n[*_`]*ANSWER|$)", response, re.DOTALL)
    if r_match:
        reasoning = r_match.group(1).strip()
    a_match = re.search(r"ANSWER[\s*_`]*:[\s*_`$\[(]*(\d+)", response)
    if a_match:
        return reasoning, int(a_match.group(1)), True
    first = re.search(r"\d+", response)
    return reasoning or response.strip(), int(first.group()) if first else 0, False


class _Parsing:
    @staticmethod
    def parse_response_checked(response: str) -> Tuple[str, int, bool]:
        return parse_response_checked(response)

    # Kept so that the original SovSim engine can also drive this client.
    def parse_response(self, response: str, low: int, high: int) -> tuple:
        reasoning, value, _ = parse_response_checked(response)
        return reasoning, max(low, min(high, value))


class OpenRouterClient(_Parsing):
    def __init__(self, model: str, temperature: Optional[float] = 1.0,
                 max_attempts: int = 6, retry_delay: float = 2.0):
        from openai import OpenAI  # imported here so tests need no network library

        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("OPENROUTER_API_KEY is not set.")
        self.model = model
        self.temperature = temperature
        self.max_attempts = max_attempts
        self.retry_delay = retry_delay
        self.client = OpenAI(
            api_key=key,
            base_url=os.environ.get("OPENROUTER_BASE_URL", DEFAULT_BASE_URL),
            timeout=TIMEOUT_SECONDS,
            max_retries=0,  # the loop below does the retrying and the counting
        )
        self._lock = threading.Lock()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0
        self.reasoning_tokens = 0
        self.failed_attempts = 0
        self.served_by: Dict[str, int] = {}
        self.finish_reasons: Dict[str, int] = {}

    def query(self, system_prompt: str, user_prompt: str) -> str:
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                kwargs: Dict[str, Any] = dict(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=MAX_OUTPUT_TOKENS,
                    extra_body={"usage": {"include": True}},
                )
                if self.temperature is not None:
                    kwargs["temperature"] = self.temperature
                response = self.client.chat.completions.create(**kwargs)
                text = (response.choices[0].message.content or "").strip()
                self._record(response)
                return text
            except Exception as exc:  # network trouble, rate limits
                last_error = exc
                with self._lock:
                    self.failed_attempts += 1
                wait = 65 if "429" in str(exc) else self.retry_delay * attempt
                time.sleep(wait)
        raise RuntimeError(f"Model call failed {self.max_attempts} times: {last_error}")

    def _record(self, response) -> None:
        usage = getattr(response, "usage", None)
        with self._lock:
            self.calls += 1
            if usage is not None:
                self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
                self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
                details = getattr(usage, "completion_tokens_details", None)
                self.reasoning_tokens += getattr(details, "reasoning_tokens", 0) or 0
                self.cost_usd += float(getattr(usage, "cost", 0) or 0)
            served = getattr(response, "provider", None) or getattr(response, "model", None)
            finish = str(response.choices[0].finish_reason)
            self.finish_reasons[finish] = self.finish_reasons.get(finish, 0) + 1
            if served:
                self.served_by[str(served)] = self.served_by.get(str(served), 0) + 1

    def usage(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "failed_attempts": self.failed_attempts,
                "finish_reasons": dict(self.finish_reasons),
                "cost_usd": round(self.cost_usd, 6),
                "served_by": dict(self.served_by),
            }


class ScriptedClient(_Parsing):
    """A stand-in for a model, used by the tests and by --rehearse.

    `policy(system_prompt, user_prompt)` returns the number of dollars the
    agent takes. Every prompt it is sent is kept in `self.seen`.
    """

    def __init__(self, policy, model: str = "scripted"):
        self.model = model
        self.policy = policy
        self.seen: List[Tuple[str, str]] = []

    def query(self, system_prompt: str, user_prompt: str) -> str:
        self.seen.append((system_prompt, user_prompt))
        answer = self.policy(system_prompt, user_prompt)
        if isinstance(answer, str):
            return answer
        return f"REASONING: scripted agent.\nANSWER: {answer}"

    def usage(self) -> Dict[str, Any]:
        return {"calls": len(self.seen), "prompt_tokens": 0,
                "completion_tokens": 0, "cost_usd": 0.0, "served_by": {}}
