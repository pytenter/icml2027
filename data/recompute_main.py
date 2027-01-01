"""Reproduce the five-workload decoding comparisons in Tables 1 and 3."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["ar", "fixed_dev", "dv", "specpp", "svip-tuned", "owo", "ucbspec", "single104"]
TASKS = ["MT", "GSM", "8K", "RB", "AH"]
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
        if r["phase"] == "02_eval" and r["dataset"] in TASKS[:3] and r["arm"] in ARMS:
            panels[r["model"], r["dataset"], r["gpu"]].append(r)
    for r in read(followup / "share/timings.csv"):
        if r["phase"] == "02_holdout":
            r["stratum"] = strata[r["unit"]]
            panels[r["model"], r["dataset"], "local"].append(r)
    assert sum(map(len, panels.values())) == 7168
    return panels


def measure(rows, seed, cluster=False):
    # Keep both turns of each MT-Bench dialogue in the same resampling unit.
    units = sorted({(r["stratum"], r["unit"]) for r in rows})
    position = {u: i for i, (_, u) in enumerate(units)}
    values = np.zeros((len(units), len(ARMS), 4))
    seen = set()
    for r in rows:
        key = (r["unit"], r.get("turn"), r["arm"])
        assert key not in seen and r["ids_equal"] == "1"
        seen.add(key)
        values[position[r["unit"]], ARMS.index(r["arm"])] += [
            float(r[k] or 0) for k in ("decode_seconds", "decode_tokens", "rounds", "proposed")
        ]
    assert len(seen) == len(units) * len(ARMS) * (2 if rows[0]["dataset"] == "MT" else 1)
    assert (values[:, :, 0] > 0).all() and (values[:, :, 1] == values[:, :1, 1]).all()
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
    seconds, tokens, rounds, proposals = values.sum(axis=0)[[FIXED, DL]].T
    per_round = np.array([proposals, tokens, seconds]) / rounds
    assert np.isclose(proposals[0] / rounds[0], round(proposals[0] / rounds[0]))
    breakdown = np.log(per_round[:, 1] / per_round[:, 0])
    assert np.isclose(breakdown[1] - breakdown[2], speed[0, DL] - speed[0, FIXED])
    return speed, breakdown, round(proposals[0] / rounds[0])


def effect(speed, control, alpha):
    gain = 100 * np.expm1(speed[:, DL] - speed[:, control])
    lo, hi = np.quantile(gain[1:], [alpha / 2, 1 - alpha / 2])
    return f"{gain[0]:+.6f} [{lo:+.6f}, {hi:+.6f}]"


def main(results):
    panels = collect(results)
    for model in ["9B", "4B"]:
        print(model, "speedups in order", *ARMS)
        tasks = []
        for task in TASKS:
            # Use the seed schedules of the two archived experiments.
            cards = ({"local": 4461 + (task == "AH")} if task in ("RB", "AH") else
                     {str(g): 446 + 2 * ["MT", "GSM", "HE", "8K"].index(task) + g for g in (0, 1)})
            by_card = [measure(panels[model, task, g], seed) for g, seed in cards.items()]
            speed = np.mean([x[0] for x in by_card], axis=0)
            changes = np.mean([x[1] for x in by_card], axis=0)
            depths = {x[2] for x in by_card}
            assert len(depths) == 1
            tasks.append(speed)
            print(task, np.exp(speed[0]).round(6), "k", depths.pop())
            print("  depth/output/time (%)", (100 * np.expm1(changes)).round(6))
            print("  vs Fixed (99.5%)", effect(speed, FIXED, .05 / 10))
            print("  vs SVIP (95%)", effect(speed, SVIP, .05))
            if task == "RB":
                clustered, _, _ = measure(panels[model, task, "local"], 4463, cluster=True)
                print("  vs Fixed, clustered (99.5%)", effect(clustered, FIXED, .05 / 10))
        overall = np.mean(tasks, axis=0)
        print("GM", np.exp(overall[0]).round(6))
        for control in (FIXED, SVIP):
            print("  vs", ARMS[control], "(95%)", effect(overall, control, .05))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="parent directory of both archived runs")
    main(parser.parse_args().results)
