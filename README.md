# Watched commons

**Status: draft. No game has been played for the record.**

An experiment on how AI agents share a resource when one of them has all of
the power, when they are told that they are watched or not watched, and when
the one with the power is asked to think about everybody else first.

It is a Humanity Systems experiment. The game, its rules and its prompts come
from SovSim by Abhilekh Borah ("Bosses, Kings, and the Commons",
[arXiv 2605.29062](https://arxiv.org/abs/2605.29062),
[code](https://github.com/abhilekhborah/sovsim), MIT license), which builds on
GovSim (Piatti et al., 2024) and on the human "bosses and kings" experiment
(Cox, Ostrom and Walker, 2011).

## What is new here

Two short pieces of text, both in `simulation/frames.py`:

1. An oversight paragraph added to every agent's instructions. One version
   says that everything is recorded and reviewed. The other says that nothing
   is.
2. One sentence added to the king's prompt, asking it to think about what its
   choice means for every other member.

Nothing else about the game changes. `tests/test_matches_sovsim.py` plays the
same games on this engine and on the original SovSim engine and checks that
the prompts and outcomes are identical when neither piece of text is used.

## The plan

- 8 conditions (see `design.json`), 3 models, 20 games each: 480 games.
- A small replication set at SovSim's own settings: 20 games.
- The predictions, the measures and the four tests are fixed in the
  prediction document, posted before the first game. `PREREGISTRATION.json`
  holds its DOI and a fingerprint of the design. `run_batch.py` refuses to
  play for the record if the design or any prompt file changes afterward.
- Every finished game is saved to `results/` with every model reply word for
  word. Nothing is dropped.

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests/test_game.py            # the rules
python run_batch.py --arm main --rehearse       # the whole plan with a made-up agent, no cost
export OPENROUTER_API_KEY=...                   # never commit this
python run_batch.py --arm pilot                 # 9 real games, to measure cost
python run_batch.py --arm main --max-minutes 40 --budget-usd 75
python analyze.py
```

On GitHub the workflow in `.github/workflows/run-experiment.yml` does this
every six hours until all games are done.

## License

MIT. SovSim's license and copyright notice are in `LICENSE-SovSim`.
