"""Test calibration-aware placement and routing on shared bridge-compatible layouts."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import networkx as nx

from baseline_router import route_stim_circuit
from reproduce_stabilizer import BRIDGE, direct_check, zhao_circuit
from run_experiment import add_link_noise
from run_zhao_study import (conditions, exact_syndrome_error, graphs_and_placement,
                            measured_check, verify_ideal, write_csv)
from src.architectures import square_grid_graph


def graph_embeddings(graph):
    interactions = nx.Graph(
        (a.value, b.value)
        for inst in zhao_circuit() if inst.name == "CX"
        for a, b in zip(inst.targets_copy()[::2], inst.targets_copy()[1::2])
    )
    matcher = nx.algorithms.isomorphism.GraphMatcher(graph, interactions)
    layouts = sorted(tuple(sorted((logical, physical) for physical, logical in m.items()))
                     for m in matcher.subgraph_monomorphisms_iter())
    edge_sets = {
        frozenset(frozenset((dict(layout)[a], dict(layout)[b])) for a, b in interactions.edges)
        for layout in layouts
    }
    return layouts, len(edge_sets)


def run():
    graphs, fixed_placement = graphs_and_placement()
    patches = {
        "2x3": graphs["grid"],
        "2x4": square_grid_graph().subgraph((0, 1, 2, 3, 5, 6, 7, 8)).copy(),
    }
    fixed = tuple(sorted(fixed_placement.items()))
    direct = direct_check()
    direct.append("I", [BRIDGE])
    verified = set()
    for name, graph in patches.items():
        layouts, edge_sets = graph_embeddings(graph)
        if fixed not in layouts:
            raise RuntimeError("The shared fixed layout is missing from the placement search.")

        def routed(layout, calibration=None):
            result = route_stim_circuit(direct, graph, calibration, dict(layout))
            return measured_check(result["circuit"], result["final_mapping"])

        bridges = {p: measured_check(zhao_circuit(dict(p)), dict(p)) for p in layouts}
        shortest = {p: routed(p) for p in layouts}
        edges = sorted(map(frozenset, graph.edges), key=sorted)
        for mean_p, ratio, hot, evaluation in conditions(edges):
            def score_family(circuits):
                scores = {}
                for layout, circuit in circuits.items():
                    key = (layout, str(circuit))
                    if key not in verified:
                        verify_ideal(circuit, dict(layout))
                        verified.add(key)
                    noisy, cx, _ = add_link_noise(circuit, evaluation)
                    error, _ = exact_syndrome_error(noisy)
                    scores[layout] = (error, cx)
                return scores

            fresh = {p: routed(p, evaluation) for p in layouts}
            for family, circuits in (("bridge", bridges), ("shortest", shortest), ("fresh", fresh)):
                scores = score_family(circuits)
                best = min(layouts, key=lambda p: (round(scores[p][0], 15), scores[p][1], p))
                for placement, layout in (("fixed", fixed), ("calibrated", best)):
                    error, cx = scores[layout]
                    yield {
                        "patch": name, "mean_link_error": mean_p, "hot_ratio": ratio,
                        "hot_edge": "-".join(map(str, sorted(hot))) if hot else "",
                        "family": family, "placement": placement, "layouts": len(layouts),
                        "bridge_edge_sets": edge_sets, "parity_error": error, "cx": cx,
                        "chosen_layout": " ".join(f"{l}:{p}" for l, p in layout),
                    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in ("patch", "mean_link_error", "hot_ratio",
                                             "family", "placement"))
        groups[key].append(row)
    return [
        dict(zip(("patch", "mean_link_error", "hot_ratio", "family", "placement"), key))
        | {"maps": len(group), "mean_parity_error_pct": 100 * mean(r["parity_error"] for r in group),
           "mean_cx": mean(r["cx"] for r in group)}
        for key, group in groups.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = list(run())
    write_csv(args.output / "zhao-placement.csv", rows)
    write_csv(args.output / "zhao-placement-summary.csv", summarize(rows))
    print(f"Evaluated {len(rows)} placement and routing outcomes.")


if __name__ == "__main__":
    main()
