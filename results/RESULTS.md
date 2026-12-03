# Results - Forecasting market states

Replication of **"Forecasting market states"** by Pier Francesco Procacci and
Tomaso Aste, University College London, 2019
(<https://arxiv.org/abs/1807.03494>).

This file is written by hand. Numbers below are copied from the files the
experiment scripts save in this folder and must be re-checked after every
rerun; the result files themselves are the source of truth.

## Experiment 1 - ICC Clustering and Segmentation of Market States

Section 2 of the paper. Each of the 100-stock baskets is clustered into
``K = 2`` states with five variants of the method:

* ICC Sparse + temporal consistency, ``gamma = 16`` (a)
* ICC Full + temporal consistency, ``gamma = 14.7`` (b)
* ICC Sparse without temporal consistency, ``gamma = 0`` (c)
* ICC Full without temporal consistency, ``gamma = 0`` (d)
* Gaussian Mixture Model with full covariance (e)

Outputs: `results/exp1_summary.csv`, `results/exp1_tables_1_2.csv`,
`results/exp1_per_basket.csv`, `results/exp1_fig1_cluster_timeline.png`,
`results/exp1_meta.json`.

Headline comparison (filled in after the final run):

| Model              | Pos. SR in bull (median, paper vs run) | Neg. SR in bear (median, paper vs run) | Switches (median, paper vs run) | Verdict |
|--------------------|----------------------------------------|----------------------------------------|---------------------------------|---------|
| ICC Sparse (a)     | 75 vs __ | 81 vs __ | 208 vs __ | __ |
| ICC Full   (b)     | __ vs __ | __ vs __ | __ vs __ | __ |
| ICC Sparse (c)     | __ vs __ | __ vs __ | __ vs __ | __ |
| ICC Full   (d)     | __ vs __ | __ vs __ | __ vs __ | __ |
| GMM full   (e)     | 69 vs __ | 64 vs __ | 785 vs __ | __ |

## Experiment 2 - TMFG-LoGo vs Ridge Penalised Inverse Covariance

Section 3. A single precision matrix is fit on the last ``q = 500`` training
observations before 31/12/2007 and used to score every observation on train
(ending 30/12/2007) and test (31/12/2007 to 31/12/2015).

Outputs: `results/exp2_table3.csv`, `results/exp2_fig_likelihoods.png`,
`results/exp2_meta.json`.

| Method    | Set   | Mean (paper) | Mean (run) | 5th perc. (paper) | 5th perc. (run) | 95th perc. (paper) | 95th perc. (run) | Verdict |
|-----------|-------|--------------|-----------|-------------------|-----------------|--------------------|------------------|---------|
| TMFG-LoGo | train | 26.71 | __ | 26.53 | __ | 27.22 | __ | __ |
| TMFG-LoGo | test  | 26.55 | __ | 26.44 | __ | 26.73 | __ | __ |
| Ridge     | train | 41.70 | __ | 2.19  | __ | 188.85 | __ | __ |
| Ridge     | test  | 8.08  | __ | 1.39  | __ | 27.64  | __ | __ |

## Experiment 3 - Off-Sample Market State Forecasting

Section 4. ICC Sparse is fit on the first 65% of the data; a logistic
regression is trained on the rolling-window log-likelihood ratio (``Delta =
24``) to predict the next-day cluster. The baseline model regresses the
previous-day fraction of positive stocks on the same target.

Outputs: `results/exp3_tables_4_5.csv`, `results/exp3_tables_4_5.json`,
`results/exp3_per_basket.csv`, `results/exp3_fig_tnr_pvalues.png`,
`results/exp3_meta.json`.

| Method                              | TPR median (paper, run) | TNR median (paper, run) | ACC median (paper, run) | Verdict |
|-------------------------------------|-------------------------|-------------------------|-------------------------|---------|
| ICC log-likelihood ratio (Table 4)  | 0.68 vs __ | 0.52 vs __ | 0.54 vs __ | __ |
| Fraction-of-positives (Table 5)     | 0.71 vs __ | 0.24 vs __ | 0.47 vs __ | __ |

## Deviations from the paper

* **Data provider.** The paper uses daily closing prices of Russell 1000
  constituents from Bloomberg. The replication loads daily total-return bars
  from the QuantX Dataloader; for the 1995-2015 window most names fall back
  to Yahoo Finance via the Dataloader's Yahoo backstop, as reported by the
  loader metadata. Historical Russell 1000 membership is not available
  through the APIs used, so the candidate pool is a large-cap US stocks
  list filtered to names continuously traded over the full period. Expected
  consequence: slightly smaller surviving universe than the paper's n = 2490
  pool, but the survivor count is still an order of magnitude larger than
  the 100-stock basket.
* **ICC initialisation.** The paper assigns observations to clusters at
  random (Section 2). On wide panels a single random assignment often
  collapses to a degenerate split; the replication therefore runs several
  random assignments and keeps one k-means warm start as an additional
  candidate, selecting the best of the resulting fits by their penalised
  negative log-likelihood (``init = 'random'``, ``n_init = 3`` in
  ``src/icc.py``). The ICC update rule and Viterbi objective are unchanged.
* **Number of resamplings.** The paper reports medians and 5/95 percentiles
  over 100 random baskets (Tables 1, 2, 4, 5). The default replication uses
  ``N_RESAMPLES_RUN = 20`` baskets to fit within the replication's time
  limit; the full configuration (``N_RESAMPLES_PAPER = 100``) is selectable
  with the ``--full`` flag on each experiment script.
* **Grid-search range for gamma.** The paper states ``gamma = 16`` (ICC
  Sparse) and ``gamma = 14.7`` (ICC Full), chosen by an Appendix A grid
  search whose range is not published. The replication uses these two
  published values directly rather than re-running the grid search.
* **Ridge penalisation.** The paper's Ridge variant is cross-validated but
  the cross-validation protocol is not fully specified. The replication uses
  5-fold CV with a 30-point logarithmic grid in ``[1e-4, 10]`` evaluated by
  mean validation Gaussian log-likelihood (``src/ridge.py``).

## Not reproduced

* Appendix A grid-search plot for the temporal-consistency penalty
  ``gamma``. The paper describes only its output, not the full curve; the
  replication uses the published optimal ``gamma`` values.
* Figures reproduced only qualitatively (cluster timeline, log-likelihood
  curves, p-value histogram); the exact styling of the paper's figures is
  not replicated.
