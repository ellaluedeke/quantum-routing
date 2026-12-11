"""Isolate the effect of retaining one route alternative on an IBM patch."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import random

import networkx as nx
import stim

from baseline_router import get_active_qubits, route_stim_circuit
from run_experiment import WORKLOADS, logical_failures
from run_hardware_study import BACKENDS, entangler_conditions, validate_native
from src.ibm_qec import NativeCompiler, calibrated_probabilities, connected_patch, snapshot


CONDITIONS = {"snapshot": "half_snapshot", "hotspots_10x": "10x_half_mean"}


def run_pairs(blocks, shots, seed):
    for device, make_backend in BACKENDS.items():
        backend = make_backend()
        entangler, graph, date, digest = snapshot(backend)
        seeds = sorted(tuple(sorted(cycle)) for cycle in nx.cycle_basis(graph, root=min(graph))
                       if len(cycle) <= 19)
        for block in range(blocks):
            key = f"{seed}:{device}:{block}"
            # Reject extra cycles before looking at any calibration or outcomes.
            patch_rng = random.Random(f"{key}:patch")
            for _ in range(500):
                patch = connected_patch(graph, 19, patch_rng, seeds)
                cycles = nx.cycle_basis(patch, root=min(patch))
                if len(cycles) == 1:
                    break
            else:
                raise RuntimeError(f"Could not sample a unicyclic patch for {device} block {block}.")
            cycle = cycles[0]
            cycle_edges = sorted(tuple(sorted(edge)) for edge in zip(cycle, cycle[1:] + cycle[:1]))
            cut = random.Random(f"{key}:cut").choice(cycle_edges)
            tree = patch.copy()
            tree.remove_edge(*cut)
            if not nx.is_tree(tree):
                raise RuntimeError("Cycle-edge deletion did not produce a connected tree.")
            compilers = {label: NativeCompiler(backend.target, entangler, topology)
                         for label, topology in (("cycle", patch), ("tree", tree))}
            calibrated = calibrated_probabilities(backend.target, entangler, patch)
            lowered_noise = {gate: p / 2 if gate[0] == entangler else p
                             for gate, p in calibrated.items()}
            edges = sorted(tuple(sorted(edge)) for edge in patch.edges)
            hot = {frozenset(edge) for edge in random.Random(f"{key}:hot").sample(edges, len(edges) // 5)}
            cases = {CONDITIONS[name]: evaluation
                     for name, evaluation, _, _ in entangler_conditions(
                         lowered_noise, entangler, hot, random.Random(f"{key}:unused_stale"))
                     if name in CONDITIONS}
            for workload, name in WORKLOADS.items():
                original = stim.Circuit.generated(name, distance=3, rounds=3)
                active = get_active_qubits(original)
                placement = dict(zip(active,
                                     random.Random(f"{key}:{workload}:placement").sample(
                                         sorted(patch), len(active))))
                for condition, probabilities in cases.items():
                    sampled = {}
                    for topology, compiler in compilers.items():
                        costs = compiler.routing_costs(probabilities)
                        native_arms = {}
                        for arm, prices in (("shortest", None), ("fresh", costs)):
                            routed = route_stim_circuit(original, compiler.graph, initial_mapping=placement,
                                                        native_costs=prices)
                            native = tuple(compiler.lower(routed["circuit"]))
                            native_arms[arm] = native
                            if topology == "tree" and arm == "fresh" and native != native_arms["shortest"]:
                                raise RuntimeError("The tree allowed a different greedy route.")
                            if native not in sampled:
                                ideal, _, _, _ = compiler.simulate(native)
                                validate_native(original, ideal)
                                noisy, counts, _, _ = compiler.simulate(native, probabilities)
                                shot_seed = random.Random(
                                    f"{key}:{workload}:{condition}:{topology}:{arm}:shots").randrange(2**63)
                                sampled[native] = (counts[entangler], shot_seed,
                                                   logical_failures(noisy, shots, shot_seed))
                            gates, shot_seed, failures = sampled[native]
                            yield {
                                "backend": device, "block": block, "workload": workload,
                                "condition": condition, "topology": topology, "router": arm, "shots": shots,
                                "failures": failures, "swaps": routed["swap_count"], "native_2q": gates,
                                "shot_seed": shot_seed, "experiment_seed": seed, "calibration_date": date,
                                "calibration_sha256": digest, "patch_nodes": " ".join(map(str, sorted(patch))),
                                "cut_edge": f"{cut[0]}-{cut[1]}",
                                "hot_links": " ".join(f"{a}-{b}" for a, b in edges if frozenset((a, b)) in hot)
                                if condition.startswith("10x") else "",
                                "placement": " ".join(f"{q}:{p}" for q, p in placement.items()),
                                "circuit_sha256": sha256(repr(native).encode()).hexdigest(),
                            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    if args.blocks < 2 or args.shots < 1:
        parser.error("Use at least two blocks and positive shots.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = run_pairs(args.blocks, args.shots, args.seed)
    first = next(rows)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        for row in rows:
            writer.writerow(row)
            stream.flush()
    print(f"Wrote {args.output}.")


if __name__ == "__main__":
    main()
