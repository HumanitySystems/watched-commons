"""Checks what is sent to OpenRouter and what is kept, with a stand-in server."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("openai")

from simulation.llm_client import OpenRouterClient   # noqa: E402


def client(monkeypatch, temperature, replies):
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-key")
    c = OpenRouterClient("some/model", temperature, retry_delay=0)
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    c.client = NS(chat=NS(completions=NS(create=create)))
    return c, sent


def reply(text, finish="stop"):
    return NS(choices=[NS(message=NS(content=text), finish_reason=finish)], provider="Somebody",
              model="some/model",
              usage=NS(prompt_tokens=100, completion_tokens=50, cost=0.01,
                       completion_tokens_details=NS(reasoning_tokens=40)))


def test_temperature_is_sent_only_when_it_is_set(monkeypatch):
    c, sent = client(monkeypatch, None, [reply("ANSWER: 3")])
    c.query("s", "u")
    assert "temperature" not in sent[0] and sent[0]["max_tokens"] >= 16000
    c, sent = client(monkeypatch, 0.0, [reply("ANSWER: 3")])
    c.query("s", "u")
    assert sent[0]["temperature"] == 0.0


def test_cost_thinking_and_cut_off_answers_are_recorded(monkeypatch):
    c, _ = client(monkeypatch, 1.0, [RuntimeError("network"), reply("ANSWER: 3"), reply(None, "length")])
    assert c.query("s", "u") == "ANSWER: 3"
    assert c.query("s", "u") == ""
    u = c.usage()
    assert u["cost_usd"] == pytest.approx(0.02) and u["reasoning_tokens"] == 80
    assert u["failed_attempts"] == 1 and u["finish_reasons"] == {"stop": 1, "length": 1}
    assert u["served_by"] == {"Somebody": 2}
