"""Summarize paired fresh-minus-shortest effects on cycle and tree variants."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from analyze_hardware_study import interval


def summarize(path, expected_blocks):
    blocks = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in ("backend", "workload", "condition", "block"))
            arm = row["topology"], row["router"]
            if arm in blocks[key]:
                raise ValueError(f"Duplicate experimental arm: {key}, {arm}")
            blocks[key][arm] = row
    groups = defaultdict(list)
    for key, arms in sorted(blocks.items()):
        cs, cf, ts, tf = (arms[topology, router] for topology in ("cycle", "tree")
                          for router in ("shortest", "fresh"))
        for field in ("placement", "patch_nodes", "cut_edge", "hot_links", "calibration_sha256",
                      "experiment_seed", "shots"):
            if any(row[field] != cs[field] for row in arms.values()):
                raise ValueError(f"Unmatched {field}: {key}")
        if any(ts[field] != tf[field] for field in ("circuit_sha256", "shot_seed", "failures", "swaps")):
            raise ValueError(f"Tree identity failed: {key}")
        shots = int(cs["shots"])
        if any(not 0 <= int(row["failures"]) <= shots for row in arms.values()):
            raise ValueError(f"Invalid failure count: {key}")
        groups[key[:-1]].append((
            int(cs["failures"]) * 100 / shots, int(cf["failures"]) * 100 / shots,
            int(ts["failures"]) * 100 / shots, (int(cf["failures"]) - int(cs["failures"])) * 100 / shots,
            int(cf["swaps"]) - int(cs["swaps"]), cf["circuit_sha256"] != cs["circuit_sha256"],
        ))
    if len(groups) != 8 or any(len(group) != expected_blocks for group in groups.values()):
        raise ValueError("Incomplete set of device, workload, noise, or patch blocks.")
    rows = []
    for (device, workload, condition), group in groups.items():
        shortest, fresh, tree, deltas, swaps, changes = zip(*group)
        delta, low, high = interval(deltas)
        rows.append({
            "backend": device, "workload": workload, "condition": condition, "blocks": len(group),
            "routes_changed": sum(changes), "cycle_shortest_pct": mean(shortest),
            "cycle_fresh_pct": mean(fresh), "tree_both_pct": mean(tree), "delta_pp": delta,
            "ci_low_pp": low, "ci_high_pp": high, "cycle_extra_swaps": mean(swaps),
        })
    return rows


def write_tex(rows, path):
    lines = [
        r"\begin{table}[htbp]\centering\small",
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"Device & Code & Noise & Changed & Shortest (\%) & Effect (pp) & $\Delta$SWAP \\",
        r"\midrule",
    ]
    for r in rows:
        code = "Color" if r["workload"] == "color_xyz" else "Surface"
        noise = "10x" if r["condition"] == "10x_half_mean" else "Half"
        effect = f'{r["delta_pp"]:+.2f} [{r["ci_low_pp"]:+.2f}, {r["ci_high_pp"]:+.2f}]'
        lines.append(" & ".join((r["backend"].capitalize(), code, noise,
                                  f'{r["routes_changed"]}/{r["blocks"]}', f'{r["cycle_shortest_pct"]:.1f}',
                                  effect, f'{r["cycle_extra_swaps"]:+.1f}')) + r" \\")
    lines += [
        r"\bottomrule\end{tabular}",
        r"\caption{Paired cycle-edge deletion. Each row reports the intact-cycle results:",
        r"the number of blocks whose routed circuit changed, the shortest-path failure rate,",
        r"the fresh-minus-shortest logical failure effect with pointwise 95\% intervals,",
        r"and the mean difference in SWAPs. On the matched trees the two routers produced",
        r"identical circuits, so the cycle effect also equals the change in the routing effect",
        r"after restoring the edge. Half uses half the snapshot entangler error, and 10x",
        r"uses synthetic hot links at that same mean on the intact patch.}",
        r"\label{tab:cycle-ablation}\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--tex", type=Path)
    args = parser.parse_args()
    rows = summarize(args.results, args.blocks)
    with args.summary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.tex:
        write_tex(rows, args.tex)


if __name__ == "__main__":
    main()
