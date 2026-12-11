"""Summarize paired logical failure and routing overhead on IBM snapshots."""

import argparse
import csv
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from run_hardware_study import ROUTERS


CONTRASTS = (("fresh", "oblivious"), ("stale", "oblivious"), ("sabre", "oblivious"),
             ("fresh", "stale"), ("fresh", "sabre"), ("sabre_vf2", "sabre"),
             ("fresh", "sabre_vf2"))
CONDITION_CONTRASTS = (("hotspots_4x", "uniform"), ("hotspots_10x", "hotspots_4x"),
                       ("snapshot_double", "snapshot_half"))
PAIR_FIELDS = ("nodes", "edges", "cycle_rank", "graph_diameter", "patch_nodes", "hot_links",
               "experiment_seed", "sabre_seed", "starting_placement", "shots", "versions",
               "calibration_sha256", "entangler", "link_p_mean", "link_p_sd")


def interval(deltas):
    center = mean(deltas)
    if len(deltas) == 1:
        return center, None, None
    half_width = float(t.ppf(0.975, len(deltas) - 1)) * stdev(deltas) / sqrt(len(deltas))
    return center, center - half_width, center + half_width


def summarize(path):
    blocks = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["backend"], row["workload"], row["condition"], row["nodes"], int(row["block"]))
            if row["router"] in blocks[key]:
                raise ValueError(f"Duplicate arm in {key}: {row['router']}")
            blocks[key][row["router"]] = row
    contrasts = defaultdict(list)
    baseline_rows = {}
    effects = {}
    for key, arms in sorted(blocks.items()):
        if arms.keys() != set(ROUTERS):
            raise ValueError(f"Incomplete matched block: {key}")
        baseline = arms["oblivious"]
        baseline_rows[key] = baseline
        for router, arm in arms.items():
            if any(arm[field] != baseline[field] for field in PAIR_FIELDS):
                raise ValueError(f"Mismatched workload, calibration, or placement in {key}: {router}")
            if router != "sabre_vf2" and arm["effective_placement"] != baseline["starting_placement"]:
                raise ValueError(f"Unexpected placement change in {key}: {router}")
        if key[2] == "uniform" or int(baseline["cycle_rank"]) == 0:
            for router in ("fresh", "stale"):
                if any(arms[router][field] != baseline[field]
                       for field in ("failures", "shot_seed", "swaps", "native_2q")):
                    raise ValueError(f"Greedy routing changed without an eligible alternative in {key}: {router}")
        for treatment, control in CONTRASTS:
            fresh, base = arms[treatment], arms[control]
            shots = int(base["shots"])
            delta_pp = 100 * (int(fresh["failures"]) - int(base["failures"])) / shots
            base_pp = 100 * int(base["failures"]) / shots
            changes = tuple(float(fresh[field]) - float(base[field]) for field in
                            ("swaps", "native_2q", "native_1q", "native_wire_layers", "entangler_proxy"))
            values = (delta_pp, base_pp, *changes)
            effects[key, treatment, control] = values
            for scope in ("all", "cyclic" if int(base["cycle_rank"]) else "tree"):
                contrasts[(*key[:-1], scope, treatment, control, "")].append(values)

    for (key, treatment, control), values in effects.items():
        backend, workload, condition, nodes, block = key
        for first, second in CONDITION_CONTRASTS:
            if condition != first:
                continue
            comparison_key = (backend, workload, second, nodes, block)
            comparison = effects.get((comparison_key, treatment, control))
            if comparison is None:
                continue
            baseline, other = baseline_rows[key], baseline_rows[comparison_key]
            if any(baseline[field] != other[field] for field in PAIR_FIELDS
                   if field not in {"hot_links", "link_p_mean", "link_p_sd"}):
                raise ValueError(f"Unmatched conditions in {key} and {comparison_key}")
            if second == "hotspots_4x" and baseline["hot_links"] != other["hot_links"]:
                raise ValueError(f"Unmatched hotspot locations in {key} and {comparison_key}")
            changes = tuple(a - b for a, b in zip(values, comparison))
            group = (*key[:-1], "all", treatment, control, second)
            contrasts[group].append(changes)

    rows = []
    for (backend, workload, condition, nodes, scope, treatment, control, reference), values in contrasts.items():
        deltas, base, swaps, native_2q, native_1q, layers, proxy = zip(*values)
        center, low, high = interval(deltas)
        rows.append({
            "backend": backend, "workload": workload, "condition": condition,
            "relative_to_condition": reference,
            "nodes": nodes, "patch_connectivity": scope, "treatment": treatment, "control": control,
            "blocks": len(deltas), "control_failure_pct": mean(base) if not reference else None,
            "delta_pp": center,
            "ci_low_pp": low, "ci_high_pp": high, "wins": sum(d < 0 for d in deltas),
            "ties": sum(d == 0 for d in deltas), "losses": sum(d > 0 for d in deltas),
            "extra_swaps": mean(swaps), "extra_native_2q": mean(native_2q),
            "extra_native_1q": mean(native_1q), "extra_native_wire_layers": mean(layers),
            "delta_entangler_proxy": mean(proxy),
            "proxy_down_logical_up": (None if reference else
                                      sum(p < -1e-12 and d > 0 for p, d in zip(proxy, deltas))),
        })
    return rows


def write_tex(rows, path):
    """Make a compact snapshot table for the report, including paired uncertainty."""
    data = [r for r in rows if r["condition"] == "snapshot" and r["patch_connectivity"] == "all"]
    grouped = defaultdict(dict)
    for row in data:
        grouped[row["backend"], row["workload"], row["nodes"], row["blocks"]][
            row["treatment"], row["control"]] = row
    if not grouped:
        raise ValueError("The report table requires the unscaled snapshot condition.")

    def effect(row):
        low, high = row["ci_low_pp"], row["ci_high_pp"]
        if row["delta_pp"] == low == high == 0:
            return "0.00 [0.00, 0.00]"
        bounds = "" if low is None else f" [{low:+.2f}, {high:+.2f}]"
        return f'{row["delta_pp"]:+.2f}{bounds}'

    lines = [
        r"\begin{table}[htbp]", r"\centering\small",
        r"\begin{tabular}{llrrr}", r"\toprule",
        r"Device & Code & Fresh vs. shortest & Fresh vs. SABRE & VF2 vs. SABRE \\",
        r"\midrule",
    ]
    for (backend, workload, nodes, n), comparisons in sorted(grouped.items()):
        code = "Surface" if workload == "surface_z" else "Color"
        if n < 2:
            raise ValueError("The report table requires at least two matched blocks.")
        entries = [effect(comparisons[contrast]) for contrast in
                   (("fresh", "oblivious"), ("fresh", "sabre"), ("sabre_vf2", "sabre"))]
        lines.append(" & ".join((backend.capitalize(), code, *entries)) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Unscaled IBM calibration snapshots. Entries are paired changes in logical failure",
        r"in percentage points with pointwise 95\% intervals across placement blocks.",
        r"Negative values favor the first arm.}", r"\label{tab:ibm-snapshot}", r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--tex", type=Path, help="optional LaTeX table for the unscaled snapshots")
    args = parser.parse_args()
    rows = summarize(args.results)
    if not rows:
        parser.error("No complete result blocks were found.")
    with args.summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.tex:
        write_tex(rows, args.tex)
    print(f"Wrote {len(rows)} paired contrasts.")


if __name__ == "__main__":
    main()
