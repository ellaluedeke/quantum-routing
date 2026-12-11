"""Summarize matched adaptive-minus-oblivious results by noise condition."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read_pairs(path):
    raw = path.read_bytes()
    # Windows PowerShell redirection can produce UTF-16 CSV.
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    pairs = defaultdict(dict)
    for row in csv.DictReader(raw.decode(encoding).splitlines()):
        key = tuple(row[field] for field in (
            "workload", "topology", "distance", "rounds", "experiment_seed",
            "clean_link_p", "hot_link_p", "map_id",
        ))
        router = row["router"]
        if router in pairs[key]:
            raise ValueError(f"Duplicate router {router} for {key}")
        pairs[key][router] = row

    for key, pair in sorted(pairs.items()):
        if set(pair) != {"oblivious", "adaptive"}:
            raise ValueError(f"Incomplete router pair for {key}")
        baseline, adaptive = pair["oblivious"], pair["adaptive"]
        for field in ("hot_edges", "shots"):
            if baseline[field] != adaptive[field]:
                raise ValueError(f"Mismatched {field} for {key}")
        yield key[:-1], baseline, adaptive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    by_condition = defaultdict(list)
    for key, baseline, adaptive in read_pairs(args.csv):
        shots = int(baseline["shots"])
        baseline_rate = int(baseline["failures"]) / shots
        delta = int(adaptive["failures"]) / shots - baseline_rate
        cx_delta = int(adaptive["native_cx"]) - int(baseline["native_cx"])
        proxy_delta = float(adaptive["no_fault_log_cost"]) - float(baseline["no_fault_log_cost"])
        if key[-2] == key[-1] and (delta != 0 or cx_delta != 0):
            raise ValueError(f"Uniform-noise control failed for {key}")
        by_condition[key].append((baseline_rate, delta, cx_delta, proxy_delta))
    if not by_condition:
        parser.error("The CSV contains no result pairs.")

    print("Changes are adaptive minus oblivious. Logical failure changes are percentage points.")
    print("Workload   Graph      d rounds seed  Clean%   Hot%   Base%  Delta pp    Map range pp   W/T/L   CX delta  Proxy down")
    for (workload, graph, distance, rounds, seed, clean, hot), results in by_condition.items():
        baseline_rates, deltas, cx_deltas, proxy_deltas = zip(*results)
        wins = sum(delta < 0 for delta in deltas)
        ties = deltas.count(0)
        losses = len(deltas) - wins - ties
        proxy_down = sum(delta < -1e-12 for delta in proxy_deltas)
        print(
            f"{workload:10} {graph:10} {distance} {rounds:>6} {seed:>4}"
            f" {100 * float(clean):7.2f} {100 * float(hot):6.2f}"
            f" {100 * mean(baseline_rates):7.2f}"
            f" {100 * mean(deltas):+9.2f}"
            f"  {100 * min(deltas):+6.2f}..{100 * max(deltas):+6.2f}"
            f"   {wins}/{ties}/{losses}  {mean(cx_deltas):+9.1f}  {proxy_down}/{len(results)}"
        )


if __name__ == "__main__":
    main()
