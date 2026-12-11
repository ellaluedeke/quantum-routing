"""Compare routing and calibration strategies on matched QEC instances."""

import argparse
import csv
import random
import sys

import stim

from baseline_router import get_active_qubits, route_stim_circuit
from run_experiment import WORKLOADS, add_link_noise, check_ideal, logical_failures
from src.architectures import heavy_hex_graph, square_grid_graph
from src.sabre_qec import route_sabre


def dependency_depth(circuit):
    """ASAP physical-wire depth with unit durations, ignoring artificial TICKs."""
    last_layer = {}
    for instruction in circuit.flattened():
        targets = [t.value for t in instruction.targets_copy() if t.is_qubit_target]
        width = 2 if instruction.name == "CX" else 1
        if instruction.name not in ("CX", "H", "C_XYZ", "R", "M", "MR"):
            continue
        for offset in range(0, len(targets), width):
            qubits = targets[offset:offset + width]
            layer = 1 + max(last_layer.get(q, 0) for q in qubits)
            for q in qubits:
                last_layer[q] = layer
    return max(last_layer.values(), default=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()
    if args.blocks < 1 or args.shots < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive blocks and shots, with a seed in [0, 2**32).")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "workload", "topology", "block", "experiment_seed", "sabre_seed",
        "shot_seed", "placement", "clean_p", "hot_p", "ratio", "hot_edges",
        "stale_hot_edges", "router", "swaps", "native_cx", "depth", "proxy",
        "shots", "failures",
    ])
    for graph_id, (topology, graph) in enumerate((
        ("grid", square_grid_graph()), ("heavy_hex", heavy_hex_graph()),
    )):
        edges = sorted((frozenset(edge) for edge in graph.edges), key=sorted)
        for workload_id, (name, task) in enumerate(WORKLOADS.items()):
            original = stim.Circuit.generated(task, distance=3, rounds=3)
            logical = get_active_qubits(original)
            original_cx = sum(len(i.targets_copy()) // 2
                              for i in original.flattened() if i.name == "CX")
            for block in range(args.blocks):
                map_rng = random.Random(f"{args.seed}:map:{graph_id}:{block}")
                route_rng = random.Random(f"{args.seed}:route:{graph_id}:{workload_id}:{block}")
                hot = set(map_rng.sample(edges, len(edges) // 5))
                refresh = max(1, len(hot) // 2)
                stale = hot - set(map_rng.sample([e for e in edges if e in hot], refresh))
                stale.update(map_rng.sample([e for e in edges if e not in hot], refresh))
                nodes = sorted(graph)
                placement = dict(zip(logical, route_rng.sample(nodes, len(logical))))
                placement_text = " ".join(f"{a}:{b}" for a, b in placement.items())
                sabre_seed = route_rng.randrange(2**32)
                oblivious = route_stim_circuit(original, graph, initial_mapping=placement)
                sabre = route_sabre(original, graph, placement, sabre_seed)
                for result in (oblivious, sabre):
                    check_ideal(original, result["circuit"])
                for clean_p in (0.0005, 0.002, 0.01):
                    for multiplier in (1, 4, 10):
                        hot_p = clean_p * multiplier
                        errors = {edge: hot_p if edge in hot else clean_p for edge in edges}
                        estimate = {edge: hot_p if edge in stale else clean_p for edge in edges}
                        fresh_route = route_stim_circuit(original, graph, errors, placement)
                        stale_route = route_stim_circuit(original, graph, estimate, placement)
                        for result in (fresh_route, stale_route):
                            check_ideal(original, result["circuit"])
                            if multiplier == 1 and result["circuit"] != oblivious["circuit"]:
                                raise RuntimeError("Uniform noise changed greedy routing.")
                        sampled = {}
                        for router, result in (
                            ("oblivious", oblivious), ("fresh", fresh_route),
                            ("stale", stale_route), ("sabre", sabre),
                        ):
                            key = str(result["circuit"])
                            if key not in sampled:
                                noisy, native_cx, proxy = add_link_noise(result["circuit"], errors)
                                if native_cx != 3 * result["swap_count"] + original_cx:
                                    raise RuntimeError("Routing changed the original CX count.")
                                shot_seed = route_rng.randrange(2**63)
                                sampled[key] = (
                                    shot_seed, native_cx, proxy, dependency_depth(noisy),
                                    logical_failures(noisy, args.shots, shot_seed),
                                )
                            shot_seed, native_cx, proxy, depth, failures = sampled[key]
                            writer.writerow([
                                name, topology, block, args.seed, sabre_seed, shot_seed,
                                placement_text, clean_p, hot_p, multiplier,
                                " ".join("-".join(map(str, sorted(e))) for e in edges if e in hot),
                                " ".join("-".join(map(str, sorted(e))) for e in edges if e in stale),
                                router, result["swap_count"], native_cx, depth, proxy,
                                args.shots, failures,
                            ])


if __name__ == "__main__":
    main()
