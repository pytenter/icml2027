"""Reproduce the six-benchmark comparisons in Tables 1 and 3."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["ar", "fixed_dev", "dv", "specpp", "svip-tuned", "owo", "ucbspec", "single104"]
TASKS = ["MT", "GSM", "HE", "8K", "32K", "RB", "AH"]
DRAWS = 50_000
FIXED, SVIP, DL = map(ARMS.index, ["fixed_dev", "svip-tuned", "single104"])


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def collect(results):
    original = results / "draftlatch_single104_20261229_2330"
    followup = results / "draftlatch_dl8_4090_20270101_095500" / "release"
    strata = {r["id"]: r["stratum"] for r in read(followup / "panel/manifest.csv")
              if r["split"] == "holdout"}
    panels = defaultdict(list)
    for r in read(original / "requests.csv"):
        if r["phase"] == "02_eval" and r["dataset"] in TASKS[:5] and r["arm"] in ARMS:
            panels[r["model"], r["dataset"], r["gpu"]].append(r)
    for r in read(followup / "share/timings.csv"):
        if r["phase"] == "02_holdout":
            r["stratum"] = strata[r["unit"]]
            panels[r["model"], r["dataset"], "local"].append(r)
    assert sum(map(len, panels.values())) == 9728
    return panels


def measure(rows, seed, cluster=False):
    # Keep both turns of each MT-Bench dialogue in the same resampling unit.
    units = sorted({(r["stratum"], r["unit"]) for r in rows})
    position = {u: i for i, (_, u) in enumerate(units)}
    values = np.zeros((len(units), len(ARMS), 6))
    seen = set()
    for r in rows:
        key = (r["unit"], r.get("turn"), r["arm"])
        assert key not in seen and r["ids_equal"] == "1"
        seen.add(key)
        values[position[r["unit"]], ARMS.index(r["arm"])] += [
            float(r[k] or 0) for k in ("decode_seconds", "decode_tokens", "rounds", "proposed", "seconds", "output_tokens")
        ]
    assert len(seen) == len(units) * len(ARMS) * (2 if rows[0]["dataset"] == "MT" else 1)
    assert (values[:, :, 0] > 0).all() and (values[:, :, 1] == values[:, :1, 1]).all()
    assert (values[:, :, 4] > 0).all() and (values[:, :, 5] == values[:, :1, 5]).all()
    if cluster:
        # Two source records have identical inputs after template rendering.
        i, j = position["RB-00-0932"], position["RB-00-2255"]
        assert units[i][0] == units[j][0]
        values[i] += values[j]
        values = np.delete(values, j, axis=0)
        units.pop(j)
    weights = np.ones((DRAWS + 1, len(units)))
    rng = np.random.default_rng(seed)
    for stratum in sorted({s for s, _ in units}):
        ids = [i for i, (s, _) in enumerate(units) if s == stratum]
        n = len(ids)
        weights[1:, ids] = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    # Matched token counts cancel from within-device throughput ratios.
    times = weights @ values[:, :, 0]
    speed = np.log(times[:, :1] / times)
    seconds, tokens, rounds, proposals = values.sum(axis=0)[[FIXED, DL], :4].T
    per_round = np.array([proposals, tokens, seconds]) / rounds
    assert np.isclose(proposals[0] / rounds[0], round(proposals[0] / rounds[0]))
    breakdown = np.log(per_round[:, 1] / per_round[:, 0])
    assert np.isclose(breakdown[1] - breakdown[2], speed[0, DL] - speed[0, FIXED])
    wall = values[:, :, 4].sum(axis=0)
    return speed, breakdown, round(proposals[0] / rounds[0]), np.log(wall[0] / wall)


def effect(speed, control, alpha):
    gain = 100 * np.expm1(speed[:, DL] - speed[:, control])
    lo, hi = np.quantile(gain[1:], [alpha / 2, 1 - alpha / 2])
    return f"{gain[0]:+.6f} [{lo:+.6f}, {hi:+.6f}]"


def main(results):
    panels = collect(results)
    aggregates = {
        "overall": [2, 2, 2, 1, 1, 2, 2],
        "without_SPEED": [1, 1, 1, 0, 0, 1, 1],
    }
    print("Each row gives ratios vs. Aligned AR in order", *ARMS)
    for model in ["9B", "4B"]:
        print(model)
        tasks, e2e = [], []
        for i, task in enumerate(TASKS):
            cards = ({"local": 4461 + (task == "AH")} if task in ("RB", "AH") else
                     {str(g): 446 + 2*i + g for g in (0, 1)})
            by_card = [measure(panels[model, task, g], seed) for g, seed in cards.items()]
            speed = np.mean([x[0] for x in by_card], axis=0)
            changes = np.mean([x[1] for x in by_card], axis=0)
            depths = {x[2] for x in by_card}
            assert len(depths) == 1
            tasks.append(speed)
            e2e.append(np.mean([x[3] for x in by_card], axis=0))
            print(task, np.exp(speed[0]).round(6), "k", depths.pop())
            print("  depth/output/time (%)", (100 * np.expm1(changes)).round(6))
            print("  vs Fixed (Bonferroni, 14)", effect(speed, FIXED, .05 / 14))
            print("  vs SVIP (95%)", effect(speed, SVIP, .05))
            if task == "RB":
                clustered = measure(panels[model, task, "local"], 4463, cluster=True)[0]
                print("  vs Fixed, clustered (Bonferroni, 14)", effect(clustered, FIXED, .05 / 14))
        for label, weights in aggregates.items():
            overall = np.average(tasks, axis=0, weights=weights)
            wall = np.average(e2e, axis=0, weights=weights)
            print(label, "decode", np.exp(overall[0]).round(6))
            print(label, "end-to-end", np.exp(wall).round(6))
            for control in (FIXED, SVIP):
                print("  vs", ARMS[control], "(95%)", effect(overall, control, .05))
                print("  end-to-end vs", ARMS[control], 100*np.expm1(wall[DL]-wall[control]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="parent directory of both archived runs")
    main(parser.parse_args().results)
