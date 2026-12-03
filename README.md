# Forecasting market states

Replication of **"Forecasting market states"** by Pier Francesco Procacci and
Tomaso Aste (University College London, 2019,
<https://arxiv.org/abs/1807.03494>).

The paper segments daily US-equity log-returns into two market states ("bull"
and "bear") with Inverse Covariance Clustering (ICC), uses a sparse
TMFG-LoGo precision matrix in the Mahalanobis distance, and forecasts the
next-day state with a logistic regression on the log-likelihood ratio of the
two cluster models. This repository reproduces the three experiments of
Sections 2 to 4 (Tables 1, 2, 3, 4, 5 and Figures 1 to 4).

## Layout

```
src/              clustering, TMFG-LoGo, Ridge, metrics, config
exp/              experiment 1, 2, 3 runners
tests/            pytest tests for src components
results/          tables (.csv/.json), figures (.png), RESULTS.md
data/             data_loader.py (QuantX Dataloader + Massive REST)
```

## Setup

```bash
python -m pip install -r requirements.txt
cp .env.example .env    # then fill DATALOADER_API_KEY and MASSIVE_API_KEY
```

## Running

Every command is run from the repository root.

```bash
python -m pytest -m "not market_data"   # unit tests on synthetic data (no API)
python -m pytest                        # full suite, needs the API keys

python -m exp.exp1                      # Section 2: ICC segmentation, Tables 1 and 2
python -m exp.exp2                      # Section 3: TMFG-LoGo vs Ridge, Table 3
python -m exp.exp3                      # Section 4: forecasting, Tables 4 and 5
```

The paper configuration (100 random baskets of 100 stocks, full Russell 1000
window) is selected by `--full` on every experiment; without it the scripts use
the reduced resampling counts in `src/config.py`. Each script overwrites its
output files in `results/`. After a rerun, the numbers and verdicts in
`results/RESULTS.md` must be checked against the new files and updated by hand.

One top-level shortcut runs the tests and the three experiments in order:

```bash
bash reproduce.sh
```

## Notes

- Market data: QuantX Dataloader at <https://quantx.limex.pro/>. Key names and
  only valid locations are listed in `.env.example`. Keys never go into the
  repository.
- Historical Russell 1000 membership is not available through the APIs used
  here; the candidate pool is a large-cap US stocks list, filtered to names
  continuously traded over 1995-01-02 to 2015-12-31. The substitution is
  recorded in `results/RESULTS.md`.
