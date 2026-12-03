# AGENTS.md

Short guide to this repository for coding agents and contributors.

## What this repository implements

Replication of **"Forecasting market states"** by Pier Francesco Procacci and
Tomaso Aste (University College London, 2019,
<https://arxiv.org/abs/1807.03494>). It reproduces the three experiments of
Sections 2 to 4: Inverse Covariance Clustering (ICC) of daily US-equity
log-returns into bull/bear states (Tables 1, 2; Figures 1 to 3),
TMFG-LoGo vs Ridge-penalised precision comparison (Table 3), and one-step-ahead
forecasting of the market state with a logistic regression on the
log-likelihood ratio (Tables 4, 5; Figure 4).

## Layout

```
src/              clustering (ICC), TMFG-LoGo, Ridge, metrics, config
exp/              experiment 1, 2, 3 runners
tests/            pytest tests for the src/ components
results/          tables (.csv/.json), figures (.png), RESULTS.md
data/             data_loader.py (QuantX Dataloader + Massive REST)
```

## Commands

Every command is run from the repository root.

```bash
# setup
python -m pip install -r requirements.txt
cp .env.example .env    # then fill DATALOADER_API_KEY and MASSIVE_API_KEY

# tests
python -m pytest -m "not market_data"   # unit tests on synthetic data, no API
python -m pytest                        # full suite; needs the API keys

# experiments (default: reduced resampling count for runtime)
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3

# full paper configuration (100 random 100-stock baskets)
python -m exp.exp1 --full
python -m exp.exp2 --full
python -m exp.exp3 --full

# shortcut: tests + three experiments in order
bash reproduce.sh
```

## Conventions

- All experiment parameters live in `src/config.py` as module-level
  UPPER_CASE variables, each with a comment on its meaning, unit and source
  (paper section/equation or "not specified in the paper"). The `--full` flag
  on each experiment script switches between the executed and paper
  configurations where they differ.
- Market data is loaded only through `data/data_loader.py`, which calls the
  QuantX Dataloader REST API (bars) and the Massive REST API (reference /
  universe data). Experiment scripts and `src/` modules never issue HTTP
  requests themselves.
- No raw or market-derived time series (prices, returns, equity curves,
  weights, signals, rolling metrics, log-likelihood traces) are committed.
  `.gitignore` excludes `data/cache/`, `*.parquet`, `*.feather`, `*.arrow`,
  `*.pkl`, `*.npy`, `*.npz`, `*.h5`, `*.html`. Files under `results/` hold
  only aggregate summary tables (rows indexed by basket, model, or regime, not
  by date/bar) and static `.png` figures.
- API keys (`DATALOADER_API_KEY`, `MASSIVE_API_KEY`) are read from the
  environment via `python-dotenv`; the uncommitted `.env` is the only valid
  location. `.env.example` holds empty placeholders and comments naming each
  service.
- Test rules: unit tests of `src/` use synthetic fixtures. Tests marked
  `@pytest.mark.market_data` need a live Dataloader key and are skipped
  automatically when `DATALOADER_API_KEY` is absent; the non-market-data
  suite runs offline.
- After a rerun the experiment scripts overwrite the files in `results/`. The
  numbers and verdicts in `results/RESULTS.md` must be checked against the
  new result files and updated by hand.
