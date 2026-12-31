# DraftLatch data guide

The current manuscript uses the single104 controller. At a reached depth
`m = 1, …, 13`, one logistic predictor reads the confidence history and
estimates acceptance through position `m + 2`. Its raw probability must
exceed 0.40 to continue under the default policy. The 13 predictors have
104 learned weights and biases in total.

## Reproducing the figures

Run the following commands from the repository root. Figures 2(e), 2(f),
4 and 5 use Matplotlib. The manuscript includes the prebuilt vector PDFs,
so rebuilding the figures is optional.

```sh
pdflatex -output-directory=figures figures/draftlatch.tex
python3 figures/fig2/plot_ef.py
python3 figures/fig4/plot_tau.py
python3 figures/appendix/plot_decisions.py
latexmk -pdf example_paper.tex
```

| Manuscript location | Source and interpretation |
| --- | --- |
| Figure 2(e), Table 5 | [Out-of-fold predictions](../figures/fig2/cf_oof.csv). The figure uses the 52 history-based AUROCs. The two-fold predictors measure the effect of confidence history separately from the frozen controller used for throughput. |
| Figure 2(f), Table 6 | [Matched costs](../figures/fig2/cost.csv). The same 256 pairs give 16 point estimates and paired 95% intervals. Divide microseconds by 1,000 for milliseconds per verification. |
| Figure 4, Table 7 | [Nine-point sweep](../figures/fig4/aggregate.csv). Figure 4 uses the four-benchmark decoding ratios on RTX 4090 D. The two-stage RTX 4090 sweep appears separately in [Tables 8 and 9](../sections/fixed_appendix.tex). |
| Figure 5, Table 4 | [Replay counts](../figures/appendix/p1_actions.csv). The archived `reassess` field marks the Continue branch. At depth 13, that branch selects 15 without another prediction. |

The formal measurements come from the experiment archive
`draftlatch_single104_20261229_2330`. The additional penalty screen and
retest come from `draftlatch_local_tau_20261231_133441`. The main comparisons
and ablations are in [Experiments](../sections/experiments.tex). The
[diagnostics](../sections/diagnostics.tex) distinguish online throughput,
fixed-depth readback cost and offline prediction accuracy.

## Earlier analyses

The CSV files directly in this directory remain at their original paths for
historical reproducibility. They include earlier controller timings and
fixed-target, five-token diagnostics. The current paper and figure scripts
do not load those CSV files. Use the inputs linked above when regenerating
the current plots.
