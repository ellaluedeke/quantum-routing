"""Compare QEC routing on actual IBM graphs using archived calibration snapshots."""

import argparse
import csv
from collections import defaultdict
from importlib.metadata import version
import platform
import random
from statistics import mean, pstdev
import sys

import networkx as nx
import stim
from qiskit_ibm_runtime.fake_provider import FakeBrisbane, FakeTorino

from baseline_router import get_active_qubits, route_stim_circuit
from run_experiment import WORKLOADS, check_ideal, logical_failures
from src.ibm_qec import NativeCompiler, calibrated_probabilities, connected_patch, snapshot
from src.sabre_qec import route_sabre


BACKENDS = {"torino": FakeTorino, "brisbane": FakeBrisbane}
SNAPSHOT_SCALES = {"snapshot_half": 0.5, "snapshot": 1.0, "snapshot_double": 2.0}
SYNTHETIC_RATIOS = {"uniform": 1, "hotspots_4x": 4, "hotspots_10x": 10}
CONDITIONS = (*SYNTHETIC_RATIOS, *SNAPSHOT_SCALES)
ROUTERS = ("oblivious", "fresh", "stale", "sabre", "sabre_vf2")


def entangler_conditions(calibrated, entangler, hot, stale_rng):
    native = {qargs: p for (name, qargs), p in calibrated.items() if name == entangler}
    groups = defaultdict(list)
    for a, b in sorted({tuple(sorted(pair)) for pair in native}):
        directions = tuple(pair for pair in ((a, b), (b, a)) if pair in native)
        groups[len(directions)].append(directions)

    # Reassign whole link bundles, preserving the distribution, direction
    # multiplicity, and symmetry of each native gate's recorded link errors.
    permutation = {}
    for links in groups.values():
        shuffled = links.copy()
        stale_rng.shuffle(shuffled)
        for destination, source in zip(links, shuffled):
            permutation.update(zip(destination, source))

    calibrated_mean = mean(native.values())
    hot_fraction = mean(frozenset(pair) in hot for pair in native)
    for condition in CONDITIONS:
        if condition in SNAPSHOT_SCALES:
            scale = SNAPSHOT_SCALES[condition]
            evaluated = {pair: p * scale for pair, p in native.items()}
        else:
            ratio = SYNTHETIC_RATIOS[condition]
            base = calibrated_mean / (1 + (ratio - 1) * hot_fraction)
            evaluated = {pair: base * (ratio if frozenset(pair) in hot else 1) for pair in native}
        if any(not 0 <= p < 1 for p in evaluated.values()):
            raise ValueError(f"{condition} produces an invalid entangler probability.")
        maps = [calibrated | {(entangler, pair): errors[pair] for pair in native}
                for errors in (evaluated, {pair: evaluated[src] for pair, src in permutation.items()})]
        yield condition, *maps, evaluated


def validate_native(original, ideal):
    check_ideal(original, ideal)
    # Stim also verifies that the ideal detector parities are deterministic.
    ideal.detector_error_model(allow_gauge_detectors=False)
    annotations = {"DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS"}
    if ([i for i in original.flattened() if i.name in annotations]
            != [i for i in ideal.flattened() if i.name in annotations]):
        raise RuntimeError("Native compilation changed QEC record annotations.")


def run_block(writer, compiler, graph, calibrated, common, args):
    nodes = sorted(graph)
    edges = sorted(tuple(sorted(edge)) for edge in graph.edges)
    seed = f"{args.seed}:{common['backend']}:{common['block']}"
    hot_rng = random.Random(f"{seed}:hot")
    hot = {frozenset(edge) for edge in hot_rng.sample(edges, max(1, len(edges) // 5))}
    cases = list(entangler_conditions(calibrated, compiler.entangler, hot,
                                     random.Random(f"{seed}:stale")))
    for name, workload in WORKLOADS.items():
        original = stim.Circuit.generated(workload, distance=3, rounds=3)
        logical = get_active_qubits(original)
        original_cx = sum(len(i.targets_copy()) // 2 for i in original.flattened() if i.name == "CX")
        route_rng = random.Random(f"{seed}:{name}:route")
        placement = dict(zip(logical, route_rng.sample(nodes, len(logical))))
        sabre_seed = route_rng.randrange(2**32)
        oblivious = route_stim_circuit(original, graph, initial_mapping=placement)
        sabre = route_sabre(original, graph, placement, sabre_seed)
        sabre_native = compiler.lower(sabre["circuit"])
        oblivious_native = compiler.lower(oblivious["circuit"])

        validated = set()
        for condition, evaluated, stale, link_probabilities in cases:
            if condition not in args.conditions:
                continue
            fresh_costs = compiler.routing_costs(evaluated)
            stale_costs = compiler.routing_costs(stale)
            fresh_route, stale_route = [
                oblivious if costs is None else route_stim_circuit(
                    original, graph, initial_mapping=placement, native_costs=costs)
                for costs in (fresh_costs, stale_costs)
            ]
            vf2_native, remapping, reason = compiler.calibrated_post_layout(
                sabre_native, evaluated, sabre_seed)
            arms = (
                ("oblivious", oblivious, oblivious_native),
                ("fresh", fresh_route, compiler.lower(fresh_route["circuit"])),
                ("stale", stale_route, compiler.lower(stale_route["circuit"])),
                ("sabre", sabre, sabre_native),
                ("sabre_vf2", sabre, vf2_native),
            )
            if condition == "uniform" or common["cycle_rank"] == 0:
                if any(native != oblivious_native for _, _, native in arms[1:3]):
                    raise RuntimeError("Greedy routing changed without an eligible alternative.")

            shot_rng = random.Random(f"{seed}:{name}:{condition}:shots")
            sampled = {}
            for router, route, native in arms:
                expected_entanglers = original_cx + 3 * route["swap_count"]
                key = tuple(native)
                if key not in validated:
                    ideal, _, _, _ = compiler.simulate(native)
                    validate_native(original, ideal)
                    validated.add(key)
                if key not in sampled:
                    noisy, counts, layers, proxy = compiler.simulate(native, evaluated)
                    shot_seed = shot_rng.randrange(2**63)
                    sampled[key] = (counts, layers, proxy, shot_seed,
                                    logical_failures(noisy, args.shots, shot_seed))
                counts, layers, proxy, shot_seed, failures = sampled[key]
                if counts[compiler.entangler] != expected_entanglers:
                    raise RuntimeError("Native entangler count disagrees with CX and SWAP expansion.")
                physical_placement = (remapping if router == "sabre_vf2" else {})
                writer.writerow(common | {
                    "workload": name, "condition": condition, "router": router,
                    "hot_links": (" ".join(f"{a}-{b}" for a, b in edges if frozenset((a, b)) in hot)
                                  if condition.startswith("hotspots") else ""),
                    "link_p_mean": mean(link_probabilities.values()),
                    "link_p_sd": pstdev(link_probabilities.values()),
                    "link_p_min": min(link_probabilities.values()),
                    "link_p_max": max(link_probabilities.values()),
                    "starting_placement": placement_as_text(placement),
                    "effective_placement": placement_as_text(
                        {q: physical_placement.get(p, p) for q, p in placement.items()}),
                    "vf2_status": reason if router == "sabre_vf2" else "",
                    "sabre_seed": sabre_seed, "shot_seed": shot_seed, "shots": args.shots,
                    "failures": failures, "logical_failure_rate": failures / args.shots,
                    "swaps": route["swap_count"], "expanded_cx": expected_entanglers,
                    "native_2q": counts[compiler.entangler], "native_1q": sum(
                        counts[gate] for gate in ("x", "sx", "rz")),
                    "native_wire_layers": layers, "entangler_proxy": proxy,
                })


def placement_as_text(placement):
    return " ".join(f"{q}:{p}" for q, p in placement.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--patch-size", type=int, default=19, help="0 uses the full processor")
    parser.add_argument("--cycle-patches", action="store_true",
                        help="grow patches from fitting cycles to test route alternatives")
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.blocks < 1 or args.shots < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive blocks and shots, with a seed in [0, 2**32).")
    if args.patch_size != 0 and args.patch_size < 17:
        parser.error("Both workloads require patches of at least 17 qubits.")
    versions = " ".join([f"python={platform.python_version()}", *(
        f"{name}={version(name)}" for name in
        ("numpy", "networkx", "stim", "pymatching", "qiskit", "qiskit-ibm-runtime", "rustworkx")
    )])
    backends = []
    for name in dict.fromkeys(args.backends):
        backend = BACKENDS[name]()
        entangler, graph, calibration_date, calibration_hash = snapshot(backend)
        if args.patch_size > len(graph):
            parser.error(f"Patch size exceeds {name}'s {len(graph)} qubits.")
        backends.append((name, backend, entangler, graph, calibration_date, calibration_hash))

    writer = csv.DictWriter(sys.stdout, lineterminator="\n", fieldnames=[
        "backend", "entangler", "calibration_date", "calibration_sha256", "versions", "block",
        "experiment_seed", "nodes", "edges", "cycle_rank", "graph_diameter", "patch_nodes",
        "workload", "condition", "router", "hot_links", "link_p_mean", "link_p_sd", "link_p_min",
        "link_p_max", "starting_placement", "effective_placement", "vf2_status", "sabre_seed",
        "shot_seed", "shots", "failures", "logical_failure_rate", "swaps", "expanded_cx",
        "native_2q", "native_1q", "native_wire_layers", "entangler_proxy",
    ])
    writer.writeheader()
    for name, backend, entangler, graph, calibration_date, calibration_hash in backends:
        cycle_seeds = ()
        if args.cycle_patches:
            cycle_seeds = sorted(tuple(sorted(cycle)) for cycle in nx.cycle_basis(graph, root=min(graph))
                                 if len(cycle) <= (args.patch_size or len(graph)))
            if not cycle_seeds:
                parser.error(f"No cycle seed fits the requested {name} patch size.")
        for block in range(args.blocks):
            patch_rng = random.Random(f"{args.seed}:{name}:{block}:patch")
            patch = connected_patch(graph, args.patch_size or len(graph), patch_rng, cycle_seeds)
            compiler = NativeCompiler(backend.target, entangler, patch)
            calibrated = calibrated_probabilities(backend.target, entangler, patch)
            common = {
                "backend": name, "entangler": entangler, "calibration_date": calibration_date,
                "calibration_sha256": calibration_hash, "versions": versions, "block": block,
                "experiment_seed": args.seed, "nodes": len(patch), "edges": patch.number_of_edges(),
                "graph_diameter": nx.diameter(patch), "patch_nodes": " ".join(map(str, sorted(patch))),
                "cycle_rank": patch.number_of_edges() - len(patch) + 1,
            }
            run_block(writer, compiler, patch, calibrated, common, args)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
