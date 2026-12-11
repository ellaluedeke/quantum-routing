"""Run a matched noise-adaptive routing pilot on QEC memory circuits."""

import argparse
import csv
import random
import sys
from math import log1p

import numpy as np
import pymatching
import stim

from baseline_router import route_stim_circuit
from src.architectures import heavy_hex_graph, square_grid_graph


WORKLOADS = {
    "surface_z": "surface_code:rotated_memory_z",
    "color_xyz": "color_code:memory_xyz",
}


def add_link_noise(circuit, edge_errors):
    """Expand SWAPs into three CXs and inject noise after each physical CX."""
    noisy = stim.Circuit()
    native_cx = 0
    proxy_cost = 0.0
    for instruction in circuit.flattened():
        if instruction.name not in ("CX", "SWAP"):
            noisy.append(instruction)
            continue
        targets = [target.value for target in instruction.targets_copy()]
        for control, target in zip(targets[::2], targets[1::2]):
            probability = edge_errors[frozenset((control, target))]
            gates = [(control, target)]
            if instruction.name == "SWAP":
                gates += [(target, control), (control, target)]
            for first, second in gates:
                noisy.append("CX", [first, second])
                if probability:
                    noisy.append("DEPOLARIZE2", [first, second], probability)
                native_cx += 1
                proxy_cost -= log1p(-probability)
    return noisy, native_cx, proxy_cost


def check_ideal(original, routed):
    if (original.num_measurements, original.num_detectors, original.num_observables) != (
        routed.num_measurements, routed.num_detectors, routed.num_observables
    ):
        raise RuntimeError("Routing changed the measurement or detector structure.")
    # Evaluate raw routed measurements against the original reference parities.
    measurements = routed.compile_sampler(seed=41).sample(64)
    converter = original.compile_m2d_converter()
    detectors, observables = converter.convert(
        measurements=measurements, separate_observables=True
    )
    if detectors.any() or observables.any():
        raise RuntimeError("Routed measurements violate the ideal QEC parities.")


def logical_failures(circuit, shots, seed):
    model = circuit.detector_error_model(decompose_errors=True)
    decoder = pymatching.Matching.from_detector_error_model(model)
    detectors, observables = circuit.compile_detector_sampler(seed=seed).sample(
        shots, separate_observables=True
    )
    predictions = decoder.decode_batch(detectors)
    return int(np.count_nonzero(np.any(predictions != observables, axis=1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--maps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.shots < 1 or args.maps < 1 or not 0 <= args.seed < 2**63:
        parser.error("Use positive shots and maps and a seed in [0, 2**63).")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "workload", "topology", "distance", "rounds", "map_id", "experiment_seed",
        "sampling_seed", "clean_link_p", "hot_link_p", "hot_edges", "router",
        "swaps", "native_cx", "no_fault_log_cost", "shots", "failures",
        "logical_failure_rate",
    ])
    architectures = {"grid": square_grid_graph(), "heavy_hex": heavy_hex_graph()}
    sampling_rng = random.Random(args.seed)
    for topology, graph in architectures.items():
        edges = sorted(tuple(sorted(edge)) for edge in graph.edges)
        for name, task in WORKLOADS.items():
            original = stim.Circuit.generated(task, distance=3, rounds=3)
            baseline = route_stim_circuit(original, graph)
            check_ideal(original, baseline["circuit"])
            for map_id in range(args.maps):
                hot_edges = set(random.Random(args.seed + map_id).sample(edges, len(edges) // 5))
                hot_edge_ids = " ".join(f"{u}-{v}" for u, v in sorted(hot_edges))
                for clean_p in (0.0005, 0.002, 0.01):
                    for multiplier in (1, 4, 10):
                        hot_p = clean_p * multiplier
                        errors = {
                            frozenset(edge): hot_p if edge in hot_edges else clean_p
                            for edge in edges
                        }
                        adaptive = route_stim_circuit(original, graph, errors)
                        check_ideal(original, adaptive["circuit"])
                        if multiplier == 1 and adaptive["circuit"] != baseline["circuit"]:
                            raise RuntimeError("Uniform noise changed routing.")
                        sampling_seed = sampling_rng.randrange(2**63)
                        for router, result in (("oblivious", baseline), ("adaptive", adaptive)):
                            noisy, native_cx, proxy_cost = add_link_noise(
                                result["circuit"], errors
                            )
                            failures = logical_failures(noisy, args.shots, sampling_seed)
                            writer.writerow([
                                name, topology, 3, 3, map_id, args.seed, sampling_seed,
                                clean_p, hot_p, hot_edge_ids, router, result["swap_count"],
                                native_cx, proxy_cost, args.shots, failures,
                                failures / args.shots,
                            ])


if __name__ == "__main__":
    main()
