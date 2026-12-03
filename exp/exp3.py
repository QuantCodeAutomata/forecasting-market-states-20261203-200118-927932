"""Experiment 3 - Off-sample market state forecasting.

Reproduces Section 4 of Procacci and Aste (2019): train ICC Sparse on the
first 65% of the data, compute the log-likelihood-ratio
``R_t = sum_{s=t-Delta+1..t} (L_{s,1} - L_{s,2})`` over a rolling window of
``Delta = 24`` days, fit a logistic regression for ``P(K_{t+1} = 1 | R_t)``,
pick the threshold by cross-validation on the train set, and evaluate TPR,
TNR, ACC on the remaining 35%. A baseline logistic regression on the fraction
of stocks with positive returns at ``t - 1`` is compared (Tables 4 and 5).
Significance of TNR is checked with the hypergeometric distribution.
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
from scipy.stats import hypergeom
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from data.data_loader import returns_panel
from src import config
from src.icc import icc_cluster
from src.metrics import classify_bull_bear, log_likelihood_obs

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _rolling_ratio(ll_diff: np.ndarray, delta: int) -> np.ndarray:
    """``R_t = sum_{s=t-delta+1}^{t}(L_{s,1} - L_{s,2})``, NaN for the first delta-1 entries."""
    out = np.full_like(ll_diff, np.nan, dtype=float)
    csum = np.concatenate(([0.0], np.cumsum(ll_diff)))
    for t in range(delta - 1, ll_diff.size):
        out[t] = csum[t + 1] - csum[t - delta + 1]
    return out


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Counts (TP, TN, FP, FN) for the "cluster-1" = bull-state convention."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def _rates(tp: int, tn: int, fp: int, fn: int) -> tuple[float, float, float]:
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return float(tpr), float(tnr), float(acc)


def _cv_threshold(
    reg: LogisticRegression,
    X: np.ndarray,
    y: np.ndarray,
    grid: tuple[float, float, float],
    n_splits: int = 5,
) -> float:
    """Pick the probability threshold maximising mean 5-fold balanced accuracy.

    Plain accuracy collapses to predicting the majority class under heavy
    class imbalance; balanced accuracy = (TPR + TNR) / 2 produces a non-
    degenerate threshold consistent with the paper's reported value ``0.54``.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    start, stop, step = grid
    thr_grid = np.arange(start, stop + step / 2, step)
    scores = np.zeros_like(thr_grid)
    for tr, va in kf.split(X):
        reg.fit(X[tr], y[tr])
        proba = reg.predict_proba(X[va])[:, 1]
        for i, thr in enumerate(thr_grid):
            y_hat = (proba > thr).astype(int)
            tp, tn, fp, fn = _confusion(y[va], y_hat)
            tpr = tp / max(tp + fn, 1)
            tnr = tn / max(tn + fp, 1)
            scores[i] += 0.5 * (tpr + tnr)
    best = int(np.argmax(scores))
    return float(thr_grid[best])


def _fraction_positive(X: np.ndarray) -> np.ndarray:
    """Fraction of stocks with positive return at each time step."""
    return np.mean(X > 0, axis=1).astype(float)


def _ground_truth(
    X_full: np.ndarray, bull_label: int, bear_label: int, rng: np.random.Generator,
) -> tuple[np.ndarray, int, int]:
    """ICC clustering over the entire period; aligns cluster ids with bull/bear."""
    full = icc_cluster(
        X_full, K=config.K_CLUSTERS, gamma=config.GAMMA_SPARSE, method="sparse",
        max_iter=config.MAX_ITER_ICC, tol_switch=config.TOL_SWITCH, rng=rng,
        n_init=config.ICC_N_INIT,
    )
    mean_ret = np.array([X_full[full.labels == k].mean() for k in (0, 1)])
    g_bull, g_bear = classify_bull_bear(mean_ret)
    # Map ground-truth cluster ids to (0=bear, 1=bull) encoding
    y = np.where(full.labels == g_bull, 1, 0)
    return y, g_bull, g_bear


def _fit_basket(
    X_full: np.ndarray, rng: np.random.Generator, delta: int,
) -> dict | None:
    """Full pipeline for one 100-stock basket; returns metrics or ``None``."""
    T = X_full.shape[0]
    n_train = int(round(config.TRAIN_FRACTION * T))

    # Train ICC on the train portion
    X_tr = X_full[:n_train]
    train = icc_cluster(
        X_tr, K=config.K_CLUSTERS, gamma=config.GAMMA_SPARSE, method="sparse",
        max_iter=config.MAX_ITER_ICC, tol_switch=config.TOL_SWITCH, rng=rng,
        n_init=config.ICC_N_INIT,
    )
    means = train.means
    precisions = train.precisions
    mean_ret = np.array([X_tr[train.labels == k].mean() for k in (0, 1)])
    bull, bear = classify_bull_bear(mean_ret)
    if bull == bear:  # pathological: only one cluster populated
        return None

    # Likelihoods over the whole sample using train-estimated parameters
    try:
        L1 = log_likelihood_obs(X_full, means[bull], precisions[bull])
        L2 = log_likelihood_obs(X_full, means[bear], precisions[bear])
    except ValueError:
        return None
    ll_diff = L1 - L2
    R = _rolling_ratio(ll_diff, delta)

    # Ground-truth cluster labels over the whole dataset, aligned to bull=1
    y_full, _, _ = _ground_truth(X_full, bull, bear, rng)

    # Prediction target: K_{t+h} given R_t
    h = config.FORECAST_HORIZON
    valid = np.arange(delta - 1, T - h)
    y_target = y_full[valid + h]
    R_valid = R[valid]
    # Train/test split follows the 65% train boundary used above
    train_mask = valid < n_train
    test_mask = ~train_mask
    if int(train_mask.sum()) < 50 or int(test_mask.sum()) < 50:
        return None

    # ICC log-likelihood-ratio model
    X_icc_tr = R_valid[train_mask].reshape(-1, 1)
    y_tr = y_target[train_mask]
    X_icc_te = R_valid[test_mask].reshape(-1, 1)
    y_te = y_target[test_mask]
    if np.unique(y_tr).size < 2:
        return None
    reg_icc = LogisticRegression(max_iter=500, solver="lbfgs", C=1e3)
    thr_icc = _cv_threshold(reg_icc, X_icc_tr, y_tr, config.THRESHOLD_CV_GRID)
    reg_icc.fit(X_icc_tr, y_tr)
    proba_te = reg_icc.predict_proba(X_icc_te)[:, 1]
    y_pred_icc = (proba_te > thr_icc).astype(int)
    tp, tn, fp, fn = _confusion(y_te, y_pred_icc)
    tpr_icc, tnr_icc, acc_icc = _rates(tp, tn, fp, fn)

    # Baseline: fraction of stocks with positive return at t-1
    frac = _fraction_positive(X_full)
    frac_shift = np.concatenate(([np.nan], frac[:-1]))
    frac_valid = frac_shift[valid]
    ok = ~np.isnan(frac_valid)
    X_bl_tr = frac_valid[train_mask & ok].reshape(-1, 1)
    y_bl_tr = y_target[train_mask & ok]
    X_bl_te = frac_valid[test_mask & ok].reshape(-1, 1)
    y_bl_te = y_target[test_mask & ok]
    if np.unique(y_bl_tr).size < 2 or X_bl_te.size == 0:
        return None
    reg_bl = LogisticRegression(max_iter=500, solver="lbfgs", C=1e3)
    thr_bl = _cv_threshold(reg_bl, X_bl_tr, y_bl_tr, config.THRESHOLD_CV_GRID)
    reg_bl.fit(X_bl_tr, y_bl_tr)
    p_bl = reg_bl.predict_proba(X_bl_te)[:, 1]
    y_pred_bl = (p_bl > thr_bl).astype(int)
    tp_b, tn_b, fp_b, fn_b = _confusion(y_bl_te, y_pred_bl)
    tpr_bl, tnr_bl, acc_bl = _rates(tp_b, tn_b, fp_b, fn_b)

    # Hypergeometric significance of TNR: P(X >= tn) in sampling tn+fp from a
    # population of (tp+tn+fp+fn) items with (tn+fn) negatives, drawing n=tn+fp.
    N = tp + tn + fp + fn
    K = tn + fn  # total actual negatives
    n = tn + fp  # number drawn (predicted negatives)
    pval = float(hypergeom.sf(tn - 1, N, K, n)) if N > 0 and K > 0 and n > 0 else 1.0
    return {
        "thr_icc": thr_icc, "thr_baseline": thr_bl,
        "TPR_icc": tpr_icc, "TNR_icc": tnr_icc, "ACC_icc": acc_icc,
        "TPR_baseline": tpr_bl, "TNR_baseline": tnr_bl, "ACC_baseline": acc_bl,
        "hypergeom_p_TNR_icc": pval,
        "n_test": int(test_mask.sum()),
        "n_train": int(train_mask.sum()),
        "bull_train_frac": float(np.mean(y_tr == 1)),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--delta", type=int, default=config.DELTA_WINDOW)
    args = parser.parse_args(argv)
    n_resamples = config.N_RESAMPLES_PAPER if args.full else config.N_RESAMPLES_RUN

    print(f"Loading returns panel {config.START_DATE} .. {config.END_DATE}")
    t0 = time.time()
    rets, meta = returns_panel(config.START_DATE, config.END_DATE)
    print(f"  survivors={meta['n_survivors']} dates={meta['n_dates']}")

    cols = list(rets.columns)
    rng = np.random.default_rng(config.SEED + 1)
    rows: list[dict] = []
    for b in range(n_resamples):
        t_b = time.time()
        if len(cols) > config.BASKET_SIZE:
            idx = rng.choice(len(cols), size=config.BASKET_SIZE, replace=False)
            chosen = [cols[i] for i in idx]
        else:
            chosen = cols
        X = rets[chosen].to_numpy(dtype=float)
        res = _fit_basket(X, np.random.default_rng(rng.integers(0, 2 ** 31 - 1)), args.delta)
        if res is None:
            print(f"basket {b+1}/{n_resamples}: skipped (degenerate fit)")
            continue
        res["basket"] = b
        rows.append(res)
        print(
            f"basket {b+1}/{n_resamples}: ICC(TPR={res['TPR_icc']:.2f}, "
            f"TNR={res['TNR_icc']:.2f}, ACC={res['ACC_icc']:.2f}) "
            f"BL(TPR={res['TPR_baseline']:.2f}, TNR={res['TNR_baseline']:.2f}, "
            f"ACC={res['ACC_baseline']:.2f}) "
            f"p_TNR={res['hypergeom_p_TNR_icc']:.2e} [{time.time()-t_b:.1f}s]"
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp3_per_basket.csv", index=False)

    summary = {}
    for col in ("TPR_icc", "TNR_icc", "ACC_icc", "TPR_baseline", "TNR_baseline",
                "ACC_baseline", "thr_icc", "thr_baseline", "hypergeom_p_TNR_icc"):
        vals = df[col].to_numpy(dtype=float)
        if vals.size == 0:
            continue
        summary[col] = {
            "median": float(np.median(vals)),
            "p5": float(np.percentile(vals, 5)),
            "p95": float(np.percentile(vals, 95)),
            "mean": float(np.mean(vals)),
        }
    (RESULTS_DIR / "exp3_tables_4_5.json").write_text(json.dumps(summary, indent=2))

    # Build Table 4 (ICC) and Table 5 (baseline) in CSV form
    def _row(prefix: str, cols: list[str]) -> dict:
        row = {"method": prefix}
        for c, lbl in zip(cols, ("TPR", "TNR", "ACC")):
            row[f"{lbl}_median"] = summary[c]["median"]
            row[f"{lbl}_p5"] = summary[c]["p5"]
            row[f"{lbl}_p95"] = summary[c]["p95"]
        return row

    tables = pd.DataFrame([
        _row("ICC log-likelihood ratio (Table 4)",
             ["TPR_icc", "TNR_icc", "ACC_icc"]),
        _row("Fraction of positive stocks baseline (Table 5)",
             ["TPR_baseline", "TNR_baseline", "ACC_baseline"]),
    ])
    tables.to_csv(RESULTS_DIR / "exp3_tables_4_5.csv", index=False)
    print("\nTables 4 and 5 (medians):")
    print(tables.to_string(index=False))

    # Figure: one histogram of R_t on the last basket for illustration
    if rows:
        last = rows[-1]
        fig, ax = plt.subplots(figsize=(7, 4))
        p_vals = df["hypergeom_p_TNR_icc"].to_numpy(dtype=float)
        ax.hist(p_vals, bins=20, color="tab:blue", alpha=0.8)
        ax.axvline(config.SIGNIFICANCE_LEVEL, color="red", linestyle="--",
                   label=f"alpha = {config.SIGNIFICANCE_LEVEL}")
        ax.set_xlabel("hypergeometric p-value for TNR (ICC)")
        ax.set_ylabel("baskets")
        ax.set_title("Significance of TNR across resamplings (Experiment 3)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "exp3_fig_tnr_pvalues.png", dpi=130)
        plt.close(fig)

    (RESULTS_DIR / "exp3_meta.json").write_text(json.dumps({
        "n_resamples": n_resamples,
        "n_successful": int(df.shape[0]),
        "basket_size": config.BASKET_SIZE,
        "delta": args.delta,
        "forecast_horizon": config.FORECAST_HORIZON,
        "train_fraction": config.TRAIN_FRACTION,
        "n_tnr_significant_at_1pct": int(np.sum(
            df["hypergeom_p_TNR_icc"].to_numpy(dtype=float) < config.SIGNIFICANCE_LEVEL
        )) if df.shape[0] else 0,
        "total_time_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"\nTotal time: {time.time()-t0:.1f}s. Results in {RESULTS_DIR}.")


if __name__ == "__main__":
    main()
