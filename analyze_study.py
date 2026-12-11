"""Summarize per-block differences and plot confidence intervals."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


TREATMENTS = ("fresh", "stale", "sabre")


def summarize(path):
    blocks = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["workload"], row["topology"], float(row["clean_p"]),
                   int(row["ratio"]), int(row["block"]))
            if row["router"] in blocks[key]:
                raise ValueError(f"Duplicate result for {key}: {row['router']}")
            blocks[key][row["router"]] = row
    groups = defaultdict(list)
    for key, routers in sorted(blocks.items()):
        if set(routers) != {"oblivious", *TREATMENTS}:
            raise ValueError(f"Incomplete block: {key}")
        for treatment, control, label in (
            *((arm, "oblivious", arm) for arm in TREATMENTS),
            ("fresh", "stale", "fresh_vs_stale"),
            ("fresh", "sabre", "fresh_vs_sabre"),
        ):
            baseline, result = routers[control], routers[treatment]
            for field in ("placement", "hot_edges", "stale_hot_edges", "shots", "experiment_seed"):
                if baseline[field] != result[field]:
                    raise ValueError(f"Mismatched {field}: {key}")
            shots = int(result["shots"])
            base_rate = 100 * int(baseline["failures"]) / shots
            delta = 100 * (int(result["failures"]) - int(baseline["failures"])) / shots
            cx_delta = int(result["native_cx"]) - int(baseline["native_cx"])
            if key[3] == 1 and control != "sabre" and treatment != "sabre" and (delta or cx_delta):
                raise ValueError(f"Broken uniform control: {key}")
            groups[(*key[:-1], label)].append((
                delta, base_rate, cx_delta, int(result["depth"]) - int(baseline["depth"]),
                float(result["proxy"]) - float(baseline["proxy"]),
                int(result["swaps"]) - int(baseline["swaps"]), int(baseline["swaps"]),
            ))

    rows = []
    for (workload, topology, clean, ratio, treatment), values in groups.items():
        data = np.asarray(values)
        n = len(data)
        delta, base, cx, depth, proxy, swaps, base_swaps = data.mean(axis=0)
        half_width = t.ppf(0.975, n - 1) * data[:, 0].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append({
            "workload": workload, "topology": topology, "clean_p": clean,
            "ratio": ratio, "router": treatment, "blocks": n,
            "baseline_pp": base, "delta_pp": delta,
            "ci_low_pp": delta - half_width, "ci_high_pp": delta + half_width,
            "wins": int((data[:, 0] < 0).sum()), "losses": int((data[:, 0] > 0).sum()),
            "mean_extra_cx": cx, "mean_extra_depth": depth, "mean_extra_proxy": proxy,
            "baseline_swaps": base_swaps, "mean_extra_swaps": swaps,
            "proxy_down": int((data[:, 4] < -1e-12).sum()),
            "proxy_down_logical_up": int(((data[:, 4] < -1e-12) & (data[:, 0] > 0)).sum()),
        })
    # Compare contrast levels within the same map and placement, before averaging.
    for row in rows:
        if row["router"] != "fresh" or row["ratio"] != 10:
            continue
        prefix = (row["workload"], row["topology"], row["clean_p"])
        four = {key[-1]: arm for key, arm in blocks.items() if key[:-1] == (*prefix, 4)}
        ten = {key[-1]: arm for key, arm in blocks.items() if key[:-1] == (*prefix, 10)}
        if four.keys() != ten.keys():
            raise ValueError(f"Unmatched contrast levels: {prefix}")
        differences = []
        for block in sorted(ten):
            rates = []
            for arms in (four[block], ten[block]):
                baseline, fresh = arms["oblivious"], arms["fresh"]
                rates.append(100 * (int(fresh["failures"]) - int(baseline["failures"]))
                             / int(baseline["shots"]))
            for field in ("placement", "hot_edges", "shots", "experiment_seed"):
                if four[block]["fresh"][field] != ten[block]["fresh"][field]:
                    raise ValueError(f"Mismatched {field} across contrast levels: {prefix}")
            differences.append(rates[1] - rates[0])
        n = len(differences)
        mean_delta = np.mean(differences)
        half = t.ppf(0.975, n - 1) * np.std(differences, ddof=1) / np.sqrt(n) if n > 1 else np.nan
        row.update(contrast_10x_minus_4x_pp=mean_delta,
                   contrast_ci_low_pp=mean_delta - half, contrast_ci_high_pp=mean_delta + half)
    return rows


def plot(rows, output, ratio=10):
    figure, panels = plt.subplots(2, 2, figsize=(8.2, 5.2), sharex=True, sharey=True)
    noise = [0.0005, 0.002, 0.01]
    treatments = [
        ("fresh", "Fresh map", "#176354", -0.09, "o"),
        ("stale", "Stale map", "#975320", 0, "s"),
        ("sabre", "LightSABRE", "#2d4e93", 0.09, "^"),
    ]
    plotted = [r for r in rows if r["ratio"] in (4, 10) and r["router"] in TREATMENTS]
    limits = (min(r["ci_low_pp"] for r in plotted) - 1,
              max(r["ci_high_pp"] for r in plotted) + 1)
    for row_index, workload in enumerate(("surface_z", "color_xyz")):
        for col_index, topology in enumerate(("grid", "heavy_hex")):
            ax = panels[row_index, col_index]
            ax.axhline(0, color="#888888", linewidth=0.8)
            ax.grid(axis="y", alpha=0.23)
            ax.spines[["right", "top"]].set_visible(False)
            for name, label, color, offset, marker in treatments:
                series = {r["clean_p"]: r for r in rows if r["workload"] == workload
                          and r["topology"] == topology and r["ratio"] == ratio and r["router"] == name}
                centers = [series[p]["delta_pp"] for p in noise]
                errors = [series[p]["ci_high_pp"] - series[p]["delta_pp"] for p in noise]
                ax.errorbar(np.arange(len(noise)) + offset, centers, yerr=errors,
                            color=color, label=label, marker=marker, capsize=3, linewidth=1.2)
            ax.set_title(f'{"Surface code" if row_index == 0 else "Color code"} · '
                         f'{"Grid" if col_index == 0 else "Heavy hex"}', fontsize=10)
            ax.set_xticks(range(len(noise)), labels=("0.05", "0.20", "1.00"))
            ax.set_ylim(*limits)
    figure.supxlabel("Ordinary-link depolarization probability (%)", y=0.11, fontsize=10)
    figure.supylabel("Logical failures vs. shortest path (percentage points)", fontsize=10)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0.035, 0.14, 1, 1))
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = summarize(args.results)
    if not rows:
        parser.error("No result blocks were found.")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "study-summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.output / "routing-effects.pdf")
    plot(rows, args.output / "routing-effects-4x.pdf", ratio=4)
    print(f"Wrote {len(rows)} contrasts.")


if __name__ == "__main__":
    main()
