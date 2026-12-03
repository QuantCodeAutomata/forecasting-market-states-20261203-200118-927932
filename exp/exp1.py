"""Experiment 1 - ICC Clustering and Segmentation of Market States.

Reproduces Section 2 of Procacci and Aste (2019): segment daily log-returns
of 100 US stocks into two market states with five variants of the method,
and compare them on the Sharpe-ratio and temporal-consistency metrics of
Tables 1 and 2.

Model variants:
    a) ICC Sparse (TMFG-LoGo) + temporal consistency (gamma = 16)
    b) ICC Full   (sample inverse) + temporal consistency (gamma = 14.7)
    c) ICC Sparse (gamma = 0)
    d) ICC Full   (gamma = 0)
    e) Gaussian Mixture Model, full covariance (sklearn baseline)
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
from sklearn.mixture import GaussianMixture

from data.data_loader import returns_panel
from src import config
from src.icc import ICCResult, icc_cluster
from src.metrics import (
    avg_segment_length,
    classify_bull_bear,
    common_nnz,
    count_switches,
    nnz_precision,
    segment_lengths_by_cluster,
    sharpe_per_stock,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


MODEL_SPECS: list[tuple[str, str]] = [
    ("ICC_Sparse_g16", "a"),
    ("ICC_Full_g14.7", "b"),
    ("ICC_Sparse_g0", "c"),
    ("ICC_Full_g0", "d"),
    ("GMM_full", "e"),
]


def _fit_model(name: str, X: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Fit a model and return (labels, means per cluster, precisions per cluster)."""
    icc_n_init = config.ICC_N_INIT
    if name == "ICC_Sparse_g16":
        r = icc_cluster(
            X, K=config.K_CLUSTERS, gamma=config.GAMMA_SPARSE, method="sparse",
            max_iter=config.MAX_ITER_ICC, tol_switch=config.TOL_SWITCH, rng=rng, n_init=icc_n_init,
        )
    elif name == "ICC_Full_g14.7":
        r = icc_cluster(
            X, K=config.K_CLUSTERS, gamma=config.GAMMA_FULL, method="full",
            max_iter=config.MAX_ITER_ICC, tol_switch=config.TOL_SWITCH, rng=rng, n_init=icc_n_init,
        )
    elif name == "ICC_Sparse_g0":
        r = icc_cluster(
            X, K=config.K_CLUSTERS, gamma=config.GAMMA_ZERO, method="sparse",
            max_iter=config.MAX_ITER_ICC, tol_switch=config.TOL_SWITCH, rng=rng, n_init=icc_n_init,
        )
    elif name == "ICC_Full_g0":
        r = icc_cluster(
            X, K=config.K_CLUSTERS, gamma=config.GAMMA_ZERO, method="full",
            max_iter=config.MAX_ITER_ICC, tol_switch=config.TOL_SWITCH, rng=rng, n_init=icc_n_init,
        )
    elif name == "GMM_full":
        seed = int(rng.integers(0, 2 ** 31 - 1))
        gmm = GaussianMixture(
            n_components=config.K_CLUSTERS, covariance_type="full",
            n_init=4, random_state=seed, max_iter=200, reg_covar=1e-6,
        )
        labels = gmm.fit_predict(X)
        means = [gmm.means_[k] for k in range(config.K_CLUSTERS)]
        precisions = [np.linalg.inv(gmm.covariances_[k]) for k in range(config.K_CLUSTERS)]
        return np.asarray(labels, dtype=int), means, precisions
    else:
        raise ValueError(name)
    return r.labels, r.means, r.precisions


def _metrics_for_fit(
    labels: np.ndarray,
    X: np.ndarray,
    precisions: list[np.ndarray],
    model_name: str,
) -> dict:
    """Per-basket metrics for one model (Tables 1 and 2)."""
    mean_ret_per_cluster = np.array([X[labels == k].mean() for k in (0, 1)])
    bull, bear = classify_bull_bear(mean_ret_per_cluster)
    sr_bull = sharpe_per_stock(X, labels, bull)
    sr_bear = sharpe_per_stock(X, labels, bear)
    pos_sr_in_bull = int(np.sum(sr_bull > 0))
    neg_sr_in_bear = int(np.sum(sr_bear < 0))
    n_bull = int(np.sum(labels == bull))
    n_bear = int(np.sum(labels == bear))
    out = {
        "model": model_name,
        "bull_cluster": bull,
        "bear_cluster": bear,
        "n_bull_days": n_bull,
        "n_bear_days": n_bear,
        "mean_sr_bull": float(np.nanmean(sr_bull)),
        "mean_sr_bear": float(np.nanmean(sr_bear)),
        "pos_sr_in_bull": pos_sr_in_bull,
        "neg_sr_in_bear": neg_sr_in_bear,
        "switches": count_switches(labels),
        "avg_segment_bull": float(np.mean(segment_lengths_by_cluster(labels, bull)) or 0.0),
        "avg_segment_bear": float(np.mean(segment_lengths_by_cluster(labels, bear)) or 0.0),
        "nnz_J_bull": nnz_precision(precisions[bull]),
        "nnz_J_bear": nnz_precision(precisions[bear]),
        "nnz_common": common_nnz(precisions[bull], precisions[bear]),
    }
    return out


def _random_basket(
    rets: pd.DataFrame, size: int, rng: np.random.Generator,
) -> tuple[np.ndarray, list[str]]:
    cols = list(rets.columns)
    if len(cols) <= size:
        chosen = cols
    else:
        idx = rng.choice(len(cols), size=size, replace=False)
        chosen = [cols[i] for i in idx]
    X = rets[chosen].to_numpy(dtype=float)
    return X, chosen


def _save_single_basket_figure(labels_by_model: dict, dates: pd.DatetimeIndex) -> None:
    """Figure 1-like plot: cluster assignments over time for each model."""
    fig, axes = plt.subplots(len(labels_by_model), 1, figsize=(10, 7), sharex=True)
    if len(labels_by_model) == 1:
        axes = [axes]
    for ax, (name, labels) in zip(axes, labels_by_model.items()):
        ax.plot(dates, labels, drawstyle="steps-post", linewidth=0.7)
        ax.set_ylabel(name, fontsize=8)
        ax.set_ylim(-0.3, config.K_CLUSTERS - 0.7)
        ax.set_yticks(range(config.K_CLUSTERS))
    axes[-1].set_xlabel("date")
    fig.suptitle("Cluster assignment over time, 100-stock basket (Experiment 1)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp1_fig1_cluster_timeline.png", dpi=130)
    plt.close(fig)


def _save_summary_table(rows: list[dict]) -> pd.DataFrame:
    """Robustness summary of Tables 1 and 2 across resamplings."""
    df = pd.DataFrame(rows)
    cols = [
        "pos_sr_in_bull", "neg_sr_in_bear",
        "switches", "avg_segment_bull", "avg_segment_bear",
        "mean_sr_bull", "mean_sr_bear",
        "nnz_J_bull", "nnz_J_bear", "nnz_common",
        "n_bull_days", "n_bear_days",
    ]
    summary_rows = []
    for name, group in df.groupby("model", sort=False):
        row: dict = {"model": name, "n_resamples": int(group.shape[0])}
        for c in cols:
            vals = group[c].to_numpy(dtype=float)
            row[f"{c}_median"] = float(np.nanmedian(vals))
            row[f"{c}_p5"] = float(np.nanpercentile(vals, 5))
            row[f"{c}_p95"] = float(np.nanpercentile(vals, 95))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS_DIR / "exp1_summary.csv", index=False)
    df.to_csv(RESULTS_DIR / "exp1_per_basket.csv", index=False)
    # Compact Tables 1/2 view
    table12 = summary[[
        "model",
        "pos_sr_in_bull_median", "pos_sr_in_bull_p5", "pos_sr_in_bull_p95",
        "neg_sr_in_bear_median", "neg_sr_in_bear_p5", "neg_sr_in_bear_p95",
        "switches_median", "switches_p5", "switches_p95",
        "avg_segment_bull_median", "avg_segment_bull_p5", "avg_segment_bull_p95",
    ]]
    table12.to_csv(RESULTS_DIR / "exp1_tables_1_2.csv", index=False)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the paper's 100 resamplings")
    args = parser.parse_args(argv)
    n_resamples = config.N_RESAMPLES_PAPER if args.full else config.N_RESAMPLES_RUN

    print(f"Loading returns panel {config.START_DATE} .. {config.END_DATE}")
    t0 = time.time()
    rets, meta = returns_panel(config.START_DATE, config.END_DATE)
    print(
        f"  survivors={meta['n_survivors']} dates={meta['n_dates']} "
        f"first={meta['first_date']} last={meta['last_date']} ({time.time()-t0:.1f}s)"
    )
    non_mass = meta.get("non_massive_source", {})
    if non_mass:
        print(f"  non-Massive data sources: {sorted(set(non_mass.values()))} "
              f"for {len(non_mass)} tickers")

    rng = np.random.default_rng(config.SEED)
    rows: list[dict] = []
    first_basket_labels: dict[str, np.ndarray] | None = None

    for b in range(n_resamples):
        t_b = time.time()
        X, tickers = _random_basket(rets, config.BASKET_SIZE, rng)
        if first_basket_labels is None:
            first_basket_labels = {}
        for name, _ in MODEL_SPECS:
            child_rng = np.random.default_rng(rng.integers(0, 2 ** 31 - 1))
            try:
                labels, means, precisions = _fit_model(name, X, child_rng)
            except (np.linalg.LinAlgError, ValueError) as exc:
                print(f"  basket {b} model {name}: skipped ({exc})")
                continue
            row = _metrics_for_fit(labels, X, precisions, name)
            row["basket"] = b
            row["n_tickers"] = len(tickers)
            rows.append(row)
            if b == 0:
                first_basket_labels[name] = labels
        print(f"basket {b+1}/{n_resamples} done in {time.time()-t_b:.1f}s")

    summary = _save_summary_table(rows)
    print("\nTables 1 and 2 (medians):")
    print(summary[[
        "model",
        "pos_sr_in_bull_median", "neg_sr_in_bear_median",
        "switches_median", "avg_segment_bull_median",
    ]].to_string(index=False))

    if first_basket_labels is not None:
        _save_single_basket_figure(first_basket_labels, rets.index)

    (RESULTS_DIR / "exp1_meta.json").write_text(json.dumps({
        "n_resamples": n_resamples,
        "basket_size": config.BASKET_SIZE,
        "survivors": meta["n_survivors"],
        "n_dates": meta["n_dates"],
        "first_date": meta["first_date"],
        "last_date": meta["last_date"],
        "non_massive_source_count": len(non_mass),
        "total_time_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"\nTotal time: {time.time()-t0:.1f}s. Results written to {RESULTS_DIR}.")


if __name__ == "__main__":
    main()
