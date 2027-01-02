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
`9b9fc517e8c4fc01995e1458c97028cf7d78ae8b`.

```sh
python3 data/recompute_main.py /path/to/results
```

| Archive directory | Files and scope |
| --- | --- |
| `draftlatch_single104_20261229_2330` | `requests.csv`, 7,168 evaluation records for MT-Bench, GSM8K, HumanEval, and SPEED-Bench 8K and 32K on RTX 4090 D. |
| `draftlatch_dl8_4090_20270101_095500/release` | `share/timings.csv` and `panel/manifest.csv`, 2,560 evaluation records for RoleBench and Arena-Hard v2.0 creative writing on RTX 4090. |

Tables 1 and 3 use the same 9,728 measurements. Compute ratios from
totals on each GPU and take the geometric mean across GPUs within each
workload. Each of the six benchmarks receives equal weight. SPEED-Bench
8K and 32K each receive 1/12, and the other five workloads each receive
1/6. Round only after aggregation. Table 1 reports ratios to Aligned AR.
The percentage rows compare DraftLatch with Best Fixed, whose depth is
selected separately for each model and workload on development inputs.

RoleBench and Arena CW were selected following an earlier comparison
with SVIP. Bootstrap intervals capture input sampling, excluding task
selection and repeated timing. The script reports Bonferroni-adjusted
intervals for 14 comparisons with Best Fixed, pointwise 95% intervals
for overall decoding gains, end-to-end point estimates, and sensitivity
to omitting SPEED-Bench or grouping identical RoleBench prompts.

## Reproducing Table 2

Use the GDN-KDA_quantization experiment archive at revision
`9b9fc517e8c4fc01995e1458c97028cf7d78ae8b`. From its repository root, run

```sh
cd results/draftlatch_table2_4090_20270101_171938/received/DL1536_Results
python3 -B verify.py
```

The CPU verifier checks the file digests, the assignment of methods to
inputs, and the six aggregate and 30 workload-specific contrasts. It
regenerates the 50,000 paired bootstrap draws and the sensitivity analyses.
Table 2 uses the Step / S5 and DL / Step rows in `table2.csv`, rounded
to two decimal places. Depth is the number of proposals per round.
Output and time are measured per round, and predictor calls are normalized
per 1,000 decoded tokens. The intervals apply to decoding throughput,
excluding the first response packet and its latency. Appendix B reports
the cumulative DL / S5 gains and end-to-end changes including prefill.

The 3,584 requests cover Aligned AR, Static-5, Stepwise and DraftLatch.
Static-5 retains four predictor calls and readbacks per round. Best Fixed
in Tables 1 and 3 is a separate development-selected baseline. Stepwise
predicts acceptance through position `m + 1` and can stop at depth one.
DraftLatch predicts through `m + 2` and can lock the depth at `m + 1`.
DL / Step changes the forecast horizon, minimum depth and stopping rule.
Table 6 separately measures the final decision cost at fixed depths.

| Input file | Evaluation workloads | Hardware | Requests |
| --- | --- | --- | ---: |
| `reuse.csv` | MT-Bench and GSM8K | RTX 4090 D | 2,048 |
| `timings.csv` | SPEED-Bench 8K, RoleBench and Arena-Hard CW | RTX 4090 | 1,536 |

The five ablation workloads have equal weight. Form ratios within each run and
GPU, average log ratios across GPUs for each workload, then average over
workloads. Resample paired inputs within GPU, workload and stratum, keeping
both MT-Bench turns together. Intervals are pointwise and cover input
sampling only. The 555 records from the interrupted attempt are excluded.
All 1,152 new speculative outputs passed the same-run AR check on the server.
The archive contains the resulting checks and timings without token sequences.

The same 32 SPEED-Bench evaluation prompts per model were timed separately
for Table 2. Comparing DraftLatch between Tables 1 and 2, 50 of 64 output
lengths differ. The remaining 14 pairs differ in drafting counts. The
cause is unresolved. See `cross_run.csv` for changed fields,
`by_workload.csv` for the task breakdown and `sensitivity.csv` for
`without_8K`, other omissions and the RoleBench cluster check.

## Penalty sweeps

Figure 4 and Tables 7–9 retain the original four-benchmark weighting.
MT-Bench, GSM8K and HumanEval each receive one quarter of the weight.
SPEED-Bench 8K and 32K share the remaining quarter. In the separate
RTX 4090 sweep, telemetry detected GPU sharing during 403 of 1,728
speculative screening requests and 153 of 512 retest requests on 4B.
Those timings remain in Tables 8 and 9.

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

The reused ablation runs and matched-cost measurements come from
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
