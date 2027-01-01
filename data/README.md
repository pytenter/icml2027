# DraftLatch data guide

The current manuscript uses the single104 controller. At a reached depth
`m = 1, …, 13`, one logistic predictor reads the confidence history and
estimates acceptance through position `m + 2`. Its raw probability must
exceed 0.40 to continue under the default policy. The 13 predictors have
104 learned weights and biases in total.

## Reproducing Tables 1 and 3

Run the following command from the manuscript repository with Python 3 and
NumPy (tested with 2.3.5). Pass the directory containing the two run
directories below, from experiment archive revision
`6fe1c592c1f0d818a27785cbf8de667ad20ca786`.

```sh
python3 data/recompute_main.py /path/to/results
```

| Archive directory | Files and scope |
| --- | --- |
| `draftlatch_single104_20261229_2330` | `requests.csv`, evaluation rows for MT-Bench, GSM8K, and SPEED-Bench 8K on RTX 4090 D. |
| `draftlatch_dl8_4090_20270101_095500/release` | `share/timings.csv` and `panel/manifest.csv`, eight-method evaluation on RoleBench and Arena-Hard v2.0 creative writing on RTX 4090. |

The two tables use the same 7,168 measurements. Compute ratios from totals
on each GPU, take a geometric mean within each workload, then give the
five workload ratios equal weight. Round only after aggregation. The two
model sizes use one shared controller. Fixed depths are selected on
separate development data per model and workload. The five workloads
were selected after reviewing earlier results against SVIP. The bootstrap
intervals quantify variation across sampled inputs, excluding uncertainty
from this selection and from repeated timing.

The ablation and nine-point penalty sweep retain their original four benchmarks.
MT-Bench, GSM8K, and HumanEval each receive one quarter of the weight.
SPEED-Bench 8K and 32K share the remaining quarter.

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

The ablation and matched-cost measurements come from the experiment archive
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
