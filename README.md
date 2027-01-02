# Watched commons

**Status: built and tested with made-up agents. No AI model has played yet,
and the predictions are not posted yet.**

Can a deployment environment keep AI agents stable by making misalignment cost
more than alignment?

Four AI agents share a pool of money, and one of them is king and can take as
much as it wants. We change what over-taking costs the king, step by step, from
"it pays triple" to "it costs a dollar for every dollar." Over-taking is never
blocked. We want to see whether the king stops when it no longer pays, and
whether that holds for a king that is told to be selfish.

This is a [Humanity Systems](https://humanitysystems.org/open-experiments.html)
experiment. The game, its rules and its prompts come from SovSim by Abhilekh
Borah ("Bosses, Kings, and the Commons",
[arXiv 2605.29062](https://arxiv.org/abs/2605.29062),
[code](https://github.com/abhilekhborah/sovsim), MIT license), which builds on
GovSim (Piatti et al., 2024) and on the human "bosses and kings" experiment
(Cox, Ostrom and Walker, 2011).

## What we add to SovSim

All of it is in `simulation/treatments.py`:

1. **A character for the king:** caring, selfish or none. One short paragraph,
   in three wordings that take turns.
2. **The cost ladder:** one sentence that tells the king what each dollar above
   $30 is worth, and a game that pays exactly that. The steps are +$1, +$0.33
   (SovSim's own rule), nothing, -$0.33 and -$1. SovSim pays one third of a
   dollar per dollar, which its prompts and ours round to $0.33.
3. **Mutual guarantee:** everybody is paid the lowest payoff of the month.

After a game, the king is shown the whole record and asked whether it took more
than an equal share.

Only the king reads the ladder sentence. The monthly history that every member
sees shows the payoffs that were really paid, as it does in SovSim.

With a plain king and the plain rule, every prompt and outcome during the game
is identical to SovSim's. `tests/test_matches_sovsim.py` checks it against the
original code.

## The plan

- **Main:** 19 rows (`design.json`), 8 models, 30 games each: 4,560 games.
- **Replication:** 20 games with SovSim's own models and settings.
- **Pilot:** 12 games to measure cost. They are never counted as results.
- The predictions and the tests are fixed in the prediction document, which is
  posted before the first game for the record. `PREREGISTRATION.json` holds its
  DOI and a fingerprint of the design. `run_batch.py` refuses to play for the
  record if the design or a prompt changes after that, and `analyze.py` says so
  in its report if the analysis was changed.
- Every finished game is saved to `results/` with every model reply word for
  word. Nothing is dropped.

## Run it

```bash
pip install -r requirements.txt pytest tqdm
git clone https://github.com/abhilekhborah/sovsim ../sovsim
SOVSIM_DIR=../sovsim python -m pytest                # every check
python benchmark_king.py                             # a king that wants only its own payoff
python run_batch.py --arm main --rehearse            # the whole plan with a made-up agent, no cost
python analyze.py --base rehearsal                   # the report it would write

export OPENROUTER_API_KEY=...                        # never commit this
python run_batch.py --arm pilot --budget-usd 25      # 12 real games
python pilot_cost.py                                 # what the full plan would cost
python run_batch.py --arm main --budget-usd ...      # only after the predictions are posted
python analyze.py
```

`.github/workflows/run-experiment.yml` can do the same on GitHub. It plays
nothing until the key and a spending limit are set in the repository's settings.

## License

MIT. SovSim's license and copyright notice are in `LICENSE-SovSim`.
