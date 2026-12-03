"""Experiment 2 - TMFG-LoGo vs Ridge penalised inverse covariance.

Reproduces Section 3 of Procacci and Aste (2019): fit a single precision
matrix from the last ``q = 500`` training observations before 31/12/2007 with
TMFG-LoGo and with a cross-validated Ridge L2 estimator, then compute
observation-wise Gaussian log-likelihoods on train and test. Reports mean, 5th
and 95th percentile per set (Table 3) and a train/test log-likelihood plot.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import returns_panel
from src import config
from src.metrics import log_likelihood_obs
from src.ridge import fit_ridge_precision
from src.tmfg import tmfg_logo

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _split(rets: pd.DataFrame, q: int) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, pd.DatetimeIndex]:
    """Return (X_train, X_test, dates_train, dates_test). Train = q last obs before TRAIN_END."""
    train_mask = rets.index <= config.TRAIN_END
    test_mask = rets.index >= config.TEST_SET_START
    train_dates = rets.index[train_mask][-q:]
    test_dates = rets.index[test_mask]
    X_train = rets.loc[train_dates].to_numpy(dtype=float)
    X_test = rets.loc[test_dates].to_numpy(dtype=float)
    return X_train, X_test, train_dates, test_dates


def _ll_stats(ll: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(ll)),
        "p5": float(np.percentile(ll, 5)),
        "p95": float(np.percentile(ll, 95)),
        "min": float(np.min(ll)),
        "max": float(np.max(ll)),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="paper configuration")
    parser.add_argument("--q", type=int, default=config.TRAIN_WINDOW_Q)
    args = parser.parse_args(argv)

    print(f"Loading returns panel {config.START_DATE} .. {config.END_DATE}")
    t0 = time.time()
    rets, meta = returns_panel(config.START_DATE, config.END_DATE)
    print(
        f"  survivors={meta['n_survivors']} dates={meta['n_dates']} "
        f"({time.time()-t0:.1f}s)"
    )

    rng = np.random.default_rng(config.SEED)
    cols = list(rets.columns)
    if len(cols) > config.BASKET_SIZE:
        idx = rng.choice(len(cols), size=config.BASKET_SIZE, replace=False)
        chosen = [cols[i] for i in idx]
    else:
        chosen = cols
    panel = rets[chosen]
    X_train, X_test, dates_train, dates_test = _split(panel, args.q)
    p = X_train.shape[1]
    mu = X_train.mean(axis=0)
    print(f"  train obs={X_train.shape[0]}, test obs={X_test.shape[0]}, p={p}")

    # TMFG-LoGo precision
    t_tmfg = time.time()
    J_tmfg, _, _ = tmfg_logo(X_train)
    print(f"  TMFG-LoGo fit: {time.time()-t_tmfg:.2f}s")

    # Ridge precision with CV
    t_rid = time.time()
    J_ridge, lam_best, lam_grid, cv_ll = fit_ridge_precision(
        X_train, n_folds=config.RIDGE_N_FOLDS, rng=np.random.default_rng(config.SEED),
    )
    print(f"  Ridge CV: best lambda = {lam_best:.4g}, {time.time()-t_rid:.2f}s")

    ll_tr_tmfg = log_likelihood_obs(X_train, mu, J_tmfg)
    ll_te_tmfg = log_likelihood_obs(X_test, mu, J_tmfg)
    ll_tr_ridge = log_likelihood_obs(X_train, mu, J_ridge)
    ll_te_ridge = log_likelihood_obs(X_test, mu, J_ridge)

    table3 = pd.DataFrame([
        {"method": "TMFG-LoGo", "set": "train", **_ll_stats(ll_tr_tmfg)},
        {"method": "TMFG-LoGo", "set": "test", **_ll_stats(ll_te_tmfg)},
        {"method": "Ridge",     "set": "train", **_ll_stats(ll_tr_ridge)},
        {"method": "Ridge",     "set": "test", **_ll_stats(ll_te_ridge)},
    ])
    table3.to_csv(RESULTS_DIR / "exp2_table3.csv", index=False)
    print("\nTable 3 (log-likelihood summary):")
    print(table3.to_string(index=False))

    # Figure: observation-wise log-likelihood vs time (train | test)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(dates_train, ll_tr_tmfg, color="tab:blue", linewidth=0.9, label="TMFG-LoGo")
    ax.plot(dates_test, ll_te_tmfg, color="tab:blue", linewidth=0.9)
    ax.plot(dates_train, ll_tr_ridge, color="tab:orange", linewidth=0.9, label="Ridge")
    ax.plot(dates_test, ll_te_ridge, color="tab:orange", linewidth=0.9)
    ax.axvline(dates_train[-1], color="black", linestyle="--", linewidth=0.8,
               label="train/test split")
    ax.set_xlabel("date")
    ax.set_ylabel("observation log-likelihood")
    ax.set_title(f"Experiment 2 - train (q={args.q}) and test log-likelihoods")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2_fig_likelihoods.png", dpi=130)
    plt.close(fig)

    (RESULTS_DIR / "exp2_meta.json").write_text(json.dumps({
        "q": args.q,
        "p": p,
        "basket_size": config.BASKET_SIZE,
        "train_obs": int(X_train.shape[0]),
        "test_obs": int(X_test.shape[0]),
        "train_first": str(dates_train[0].date()),
        "train_last": str(dates_train[-1].date()),
        "test_first": str(dates_test[0].date()),
        "test_last": str(dates_test[-1].date()),
        "ridge_best_lambda": lam_best,
        "ridge_grid": lam_grid.tolist(),
        "ridge_cv_mean_ll": cv_ll.tolist(),
    }, indent=2))
    print(f"\nTotal time: {time.time()-t0:.1f}s. Results written to {RESULTS_DIR}.")


if __name__ == "__main__":
    main()
