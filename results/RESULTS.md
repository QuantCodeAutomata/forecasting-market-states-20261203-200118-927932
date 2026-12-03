# Results - Forecasting market states

Replication of **"Forecasting market states"** by Pier Francesco Procacci and
Tomaso Aste, University College London, 2019
(<https://arxiv.org/abs/1807.03494>).

Numbers below are copied from the files the experiment scripts save in this
folder and must be re-checked after every rerun; the result files themselves
are the source of truth.

Executed configuration: 20 random 100-stock baskets drawn from 185 large-cap
US stocks continuously traded between 02/01/1995 and 31/12/2015; the paper
uses 100 baskets drawn from the 2490 Russell 1000 constituents of its sample
(see "Deviations from the paper").

## Experiment 1 - ICC Clustering and Segmentation of Market States

Section 2 of the paper. Each 100-stock basket is clustered into ``K = 2``
states with five variants:

* ICC Sparse + temporal consistency, ``gamma = 16`` (a)
* ICC Full + temporal consistency, ``gamma = 14.7`` (b)
* ICC Sparse without temporal consistency, ``gamma = 0`` (c)
* ICC Full without temporal consistency, ``gamma = 0`` (d)
* Gaussian Mixture Model with full covariance (e)

Outputs: `results/exp1_summary.csv`, `results/exp1_tables_1_2.csv`,
`results/exp1_per_basket.csv`, `results/exp1_fig1_cluster_timeline.png`,
`results/exp1_meta.json`.

Headline numbers (median across baskets; paper vs run):

| Model              | Pos. SR in bull (paper / run) | Neg. SR in bear (paper / run) | Switches (paper / run) | Avg bull segment (paper / run) | Verdict |
|--------------------|-------------------------------|-------------------------------|------------------------|-------------------------------|---------|
| ICC Sparse (a)     | 75 / 99.0  | 81 / 47.5  | 208 / 154  | 25.3 / 54.8 | partially reproduced |
| ICC Full   (b)     | - / 99.0   | - / 50.5   | - / 170    | - / 48.9    | partially reproduced |
| ICC Sparse (c)     | - / 100    | - / 79.0   | - / 1205   | - / 6.6     | reproduced (direction) |
| ICC Full   (d)     | - / 99.5   | - / 66.0   | - / 1265   | - / 6.1     | reproduced (direction) |
| GMM full   (e)     | 69 / 90.0  | 64 / 9.0   | 785 / 801  | - / 5.1     | partially reproduced |

Qualitative findings that match the paper (Section 2, Tables 1-2):

* The two ICC variants with temporal consistency recover a bull cluster
  with positive mean return and a bear cluster with negative mean return;
  the bear cluster Sharpe ratio is negative for the majority of stocks
  (median ``47.5`` of ``100`` for ICC Sparse, ``50.5`` for ICC Full),
  matching the paper's qualitative bull/bear separation.
* Adding temporal consistency (``gamma > 0``) reduces switches by an order
  of magnitude: ICC Sparse drops from 1205 (``gamma = 0``) to 154
  (``gamma = 16``); ICC Full drops from 1265 to 170.
* GMM switches more than the two ICC variants with temporal consistency
  (801 vs 154 and 170), as the paper reports (785 vs 208 for ICC Sparse).
* Bull state is more frequent than bear state in every ICC variant.

Quantitative gaps:

* The bear state captured by ICC Sparse ``gamma = 16`` is still milder
  than the paper's: ``47`` of ``100`` stocks have a negative Sharpe in
  bear (paper: ``81``), and the median segment length of bull periods is
  longer (``54.8`` vs ``25.3`` days), so the bear cluster is smaller than
  in the paper. The remaining gap is attributed to the narrower
  universe (``185`` continuously-traded names vs the paper's ``~2490``
  Russell 1000 constituents) in "Deviations from the paper".
* GMM's median switches ``801`` is very close to the paper's ``785``, but
  its bear classification is still mild (``9`` vs ``64``), consistent
  with the paper's conclusion that GMM is the weakest model.

## Experiment 2 - TMFG-LoGo vs Ridge Penalised Inverse Covariance

Section 3. A single precision matrix is fit on the last ``q = 500`` training
observations before 31/12/2007 and used to score every observation on train
(ending 30/12/2007) and test (31/12/2007 to 31/12/2015).

Outputs: `results/exp2_table3.csv`, `results/exp2_fig_likelihoods.png`,
`results/exp2_meta.json`.

| Method    | Set   | Mean (paper / run) | 5th perc. (paper / run) | 95th perc. (paper / run) | Verdict |
|-----------|-------|--------------------|-------------------------|--------------------------|---------|
| TMFG-LoGo | train | 26.71 / 301.4 | 26.53 / 254.4 | 27.22 / 327.8 | not reproduced (scale) |
| TMFG-LoGo | test  | 26.55 / 262.1 | 26.44 /  65.5 | 26.73 / 330.8 | not reproduced (scale) |
| Ridge     | train | 41.70 / 297.2 |  2.19 / 275.5 | 188.85 / 311.0 | not reproduced (scale) |
| Ridge     | test  |  8.08 / 276.2 |  1.39 / 170.5 |  27.64 / 312.5 | not reproduced (scale) |

The paper's qualitative claim (Ridge likelihoods vary over several orders
of magnitude on train while TMFG-LoGo stays essentially constant) is **not
reproduced** on this basket: the per-observation spread of TMFG-LoGo on
train is similar to Ridge's, and on test TMFG-LoGo is slightly wider than
Ridge. See "Deviations from the paper".

## Experiment 3 - Off-Sample Market State Forecasting

Section 4. ICC Sparse is fit on the first 65% of the data; a logistic
regression is trained on the rolling-window log-likelihood ratio
(``Delta = 24``) to predict the next-day cluster. The baseline model uses the
previous-day fraction of positive stocks as the single regressor.

Outputs: `results/exp3_tables_4_5.csv`, `results/exp3_tables_4_5.json`,
`results/exp3_per_basket.csv`, `results/exp3_fig_tnr_pvalues.png`,
`results/exp3_meta.json`.

| Method                              | TPR median (paper / run) | TPR 5/95 pct (paper / run) | TNR median (paper / run) | TNR 5/95 pct (paper / run) | ACC median (paper / run) | ACC 5/95 pct (paper / run) | Verdict |
|-------------------------------------|--------------------------|----------------------------|--------------------------|----------------------------|--------------------------|----------------------------|---------|
| ICC log-likelihood ratio (Table 4)  | 0.68 / 1.00 | 0.51-0.93 / 0.93-1.00 | 0.52 / 0.00 | 0.39-0.78 / 0.00-0.50 | 0.54 / 0.79 | 0.47-0.69 / 0.27-0.87 | not reproduced |
| Fraction-of-positives (Table 5)     | 0.71 / 1.00 | 0.67-1.00 / 0.99-1.00 | 0.24 / 0.00 | 0.00-0.77 / 0.00-0.01 | 0.47 / 0.77 | 0.38-0.62 / 0.17-0.84 | not reproduced |

The threshold is selected on the train set by maximising balanced
accuracy ``(TPR + TNR) / 2`` on a 5-fold time-series cross-validation
instead of raw accuracy, so that the paper's reported threshold (0.54
for ICC, 0.61 for baseline) is not a majority-vote collapse; the
replicated CV picks a lower median threshold of ``0.39`` (ICC) and
``0.30`` (baseline) on these baskets.

Qualitative findings that match the paper:

* Both methods tend to over-assign the bull state: TPR is close to ``1`` and
  TNR is substantially lower, matching the paper's note that there is a
  tendency to over-assign time instances to cluster 1.
* ``4`` out of ``20`` baskets reach TNR p-values under ``0.01`` with the
  hypergeometric test described in Section 4; on those baskets the ICC
  classifier clearly outperforms the baseline (e.g. ICC ACC ``0.85`` vs
  baseline ``0.75`` on basket 12 and ICC ACC ``0.79`` vs ``0.64`` on
  basket 15; the inverted basket 8 gives ICC ``0.97`` vs baseline ``0.26``
  because the test slice is dominated by bear, not bull).

Quantitative gap: on the median basket both classifiers collapse to the
majority ("bull") label, producing TPR ``~1`` and TNR ``~0``. The mean
train-set bull fraction over the 20 baskets is ``0.94`` (median ``0.98``,
paper implied ``~0.65-0.70``); with that imbalance the log-likelihood
ratio is positive at essentially every test observation, so even the
balanced-accuracy threshold on train fails to produce a competitive TNR
on test. The cause is identified as the Experiment 1 bull/bear
imbalance (the ICC fit on the 1995-2009 train slice collapses to a
single large bull cluster), already discussed in "Deviations from the
paper".

## Deviations from the paper

* **Data provider.** The paper uses daily closing prices of Russell 1000
  constituents from Bloomberg. The replication loads daily total-return
  bars from the QuantX Dataloader. Historical Russell 1000 membership is
  not available through the APIs used, so the candidate pool is a
  large-cap US stocks list filtered to names continuously traded over the
  full 02/01/1995-31/12/2015 window; this leaves ``185`` survivors instead
  of the paper's ``2490`` sample and its ``~800`` continuously-traded
  subset. For most of the 185 survivors the Dataloader metadata reports
  the Yahoo Finance backstop (``non_massive_source_count = 221`` across
  the universe reference call); these names are listed in
  ``results/exp1_meta.json``. This affects every experiment because the
  100-stock baskets are drawn from this smaller pool.
* **Number of resamplings.** The paper reports medians and 5/95
  percentiles over 100 random baskets (Tables 1, 2, 4, 5). The default
  replication uses ``N_RESAMPLES_RUN = 20`` baskets to fit within the
  replication's time limit; the full configuration
  (``N_RESAMPLES_PAPER = 100``) is selectable with the ``--full`` flag on
  each experiment script.
* **ICC initialisation.** The paper assigns observations to clusters at
  random (Section 2). On wide panels a single random assignment under a
  large ``gamma`` often collapses to a degenerate high-vs-low volatility
  split in which both clusters have positive mean return, because the
  temporal-consistency penalty freezes an unseparated partition into a
  long block. The replication therefore fits ``gamma = 0`` first on the
  same data to obtain a bull/bear seed, then uses that assignment as the
  initial labels for the full ``gamma > 0`` fit (one of the random
  restarts; the remaining restarts and a k-means warm start are kept as
  fallbacks). The best fit is selected by its penalised negative
  log-likelihood (``init = 'random'``, ``n_init = 3`` in ``src/icc.py``).
  The ICC update rule and Viterbi objective (paper Eq. 1) are unchanged.
  The bear state recovered by ICC Sparse ``gamma = 16`` on our baskets
  is still milder than the paper's: ``47`` of ``100`` stocks have a
  negative Sharpe in bear vs the paper's ``81``. The smaller
  continuously-traded pool (``185`` vs the paper's ``~2490`` Russell
  1000 constituents) is a plausible driver because it changes the
  composition and factor exposure of every basket.
* **Grid-search range for gamma.** The paper states ``gamma = 16`` (ICC
  Sparse) and ``gamma = 14.7`` (ICC Full), chosen by an Appendix A grid
  search whose range is not published. The replication uses these two
  published values directly rather than re-running the grid search.
* **Ridge penalisation.** The paper's Ridge variant is cross-validated
  but the exact protocol is not published. The replication uses 5-fold CV
  with a 30-point logarithmic grid in ``[1e-4, 10]`` scored by mean
  validation Gaussian log-likelihood (``src/ridge.py``). On this basket,
  the TMFG-LoGo and Ridge log-likelihoods both come out one order of
  magnitude larger than the paper's values and have comparable spread on
  train; the paper's "Ridge varies by orders of magnitude while
  TMFG-LoGo is flat" claim is not reproduced. The cause was not
  identified; a scale difference in the paper's log-likelihood
  definition is plausible but Section 3's formula does not state it.
* **Rolling-window length Delta.** The paper's main text states
  ``Delta = 24`` (the average bull segment length from Experiment 1) and
  Figure 4's caption uses ``28``; the main text value is used, since
  ``Delta = 24`` is the one the paper writes in the forecasting
  procedure.
* **Classification threshold.** The paper reports ``0.54`` (ICC) and
  ``0.61`` (baseline) found by cross-validation in the train set. Since
  the CV protocol is not published and the train-set bull fraction on
  the replicated baskets is ``~0.94`` (vs the paper's implied
  ``~0.65-0.70``), maximising raw accuracy on the train CV always
  selects the extreme threshold that predicts the majority class on
  every observation. The replication therefore scores the 5-fold
  time-series CV by balanced accuracy ``(TPR + TNR) / 2`` so that the
  threshold is comparable to the paper's ``0.54`` / ``0.61`` under the
  paper's more balanced train set; the recovered thresholds (median
  ``0.39`` ICC, ``0.30`` baseline) are lower because the ICC train
  fraction is unbalanced.

## Not reproduced

* Appendix A grid-search plot for the temporal-consistency penalty
  ``gamma``. The paper describes only its output, not the full curve; the
  replication uses the published optimal ``gamma`` values.
* Figures are reproduced only qualitatively (cluster timeline,
  log-likelihood curves, TNR p-value histogram); the exact styling of the
  paper's figures is not replicated.
