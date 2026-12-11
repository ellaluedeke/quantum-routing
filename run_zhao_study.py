"""Compare the reproduced parity circuit with the project's SWAP routers."""

import argparse
import csv
from itertools import product
from math import prod, sqrt
from pathlib import Path
from statistics import mean

import numpy as np
import stim

from baseline_router import route_stim_circuit
from reproduce_stabilizer import BRIDGE, DATA, SYNDROME, direct_check, zhao_circuit
from run_experiment import add_link_noise
from src.architectures import square_grid_graph


MEAN_ERRORS = (0.002, 0.01)
HOT_RATIOS = (4, 10)


def graphs_and_placement():
    # Two adjacent rows and three columns of the same grid as the memory study.
    grid = square_grid_graph().subgraph((0, 1, 2, 5, 6, 7)).copy()
    placement = dict(enumerate((0, 2, 5, 7, 1, 6)))
    tree = grid.copy()
    tree.remove_edges_from(((0, 5), (2, 7)))
    return {"tree": tree, "grid": grid}, placement


def measured_check(unitary, placement):
    circuit = unitary.copy()
    circuit.append("M", [placement[q] for q in (*DATA, SYNDROME, BRIDGE)])
    return circuit


def verify_ideal(circuit, placement):
    # These circuits use only classical reversible Clifford gates, so checking
    # all basis inputs also establishes action on their linear span.
    for bits in product((0, 1), repeat=4):
        trial = stim.Circuit()
        flips = [placement[q] for q, bit in zip(DATA, bits) if bit]
        if flips:
            trial.append("X", flips)
        trial += circuit
        observed = trial.compile_sampler(seed=42).sample(shots=1)[0].tolist()
        if observed != [*bits, sum(bits) % 2, 0]:
            raise RuntimeError(f"Parity check or logical data/bridge output changed for {bits}.")


def exact_syndrome_error(noisy):
    """Propagate the output syndrome Z back through the noisy Clifford circuit."""
    instructions = list(noisy.flattened())
    measurement = instructions.pop()
    syndrome = measurement.targets_copy()[len(DATA)].value
    observable = stim.PauliString(noisy.num_qubits)
    observable[syndrome] = "Z"
    biases = []
    sensitive = 0
    for instruction in reversed(instructions):
        if instruction.name == "DEPOLARIZE2":
            targets = [q.value for q in instruction.targets_copy()]
            p, = instruction.gate_args_copy()
            for a, b in zip(targets[::2], targets[1::2]):
                if observable[a] or observable[b]:
                    # Eight of the fifteen nonidentity Paulis anticommute
                    # with a nonidentity two-qubit Pauli.
                    biases.append(1 - 16 * p / 15)
                    sensitive += 1
        elif instruction.name != "TICK":
            observable = observable.before(instruction)
    return (1 - prod(biases)) / 2, sensitive


def conditions(edges):
    for mean_p in MEAN_ERRORS:
        yield mean_p, 1, None, dict.fromkeys(edges, mean_p)
        for ratio in HOT_RATIOS:
            ordinary = mean_p * len(edges) / (len(edges) - 1 + ratio)
            for hot in edges:
                yield mean_p, ratio, hot, {edge: ordinary * (ratio if edge == hot else 1)
                                          for edge in edges}


def run():
    graphs, placement = graphs_and_placement()
    bridge = measured_check(zhao_circuit(placement), placement)
    direct = direct_check()
    direct.append("I", [BRIDGE])
    verified = set()
    for topology, graph in graphs.items():
        edges = sorted(map(frozenset, graph.edges), key=sorted)
        shortest_route = route_stim_circuit(direct, graph, initial_mapping=placement)
        for mean_p, ratio, hot, errors in conditions(edges):
            fresh_route = route_stim_circuit(direct, graph, errors, placement)
            arms = {"bridge": (bridge, 0)}
            for name, route in (("shortest", shortest_route), ("fresh", fresh_route)):
                arms[name] = (measured_check(route["circuit"], route["final_mapping"]),
                              route["swap_count"])
            changed = arms["shortest"][0] != arms["fresh"][0]
            if changed and (topology == "tree" or ratio == 1):
                raise RuntimeError("Fresh routing changed a route without an eligible alternative.")
            for name, (circuit, swaps) in arms.items():
                signature = str(circuit)
                if signature not in verified:
                    verify_ideal(circuit, placement)
                    # add_link_noise also rejects any gate using a missing link.
                    verified.add(signature)
                noisy, cx, _ = add_link_noise(circuit, errors)
                expected_cx = 7 if name == "bridge" else 4 + 3 * swaps
                if cx != expected_cx:
                    raise RuntimeError("Unexpected CX count.")
                error, sensitive = exact_syndrome_error(noisy)
                # Cross-check the exact calculation against an independent
                # sampler on one shared connector-hot map per topology.
                if mean_p == 0.01 and ratio == 10 and hot == frozenset((placement[SYNDROME],
                                                                       placement[BRIDGE])):
                    shots = 100_000
                    sampled = np.mean(noisy.compile_sampler(seed=442).sample(shots)[:, len(DATA)])
                    if abs(sampled - error) > 6 * sqrt(error * (1 - error) / shots) + 1 / shots:
                        raise RuntimeError(f"Exact parity error disagrees with Stim: {topology}, {name}.")
                yield {
                    "topology": topology, "mean_link_error": mean_p, "hot_ratio": ratio,
                    "hot_edge": "-".join(map(str, sorted(hot))) if hot else "",
                    "method": name, "parity_error": error, "swaps": swaps, "cx": cx,
                    "syndrome_sensitive_cx": sensitive, "fresh_changed": changed,
                }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    for r in rows:
        key = (r["topology"], r["mean_link_error"], r["hot_ratio"], r["method"])
        groups.setdefault(key, []).append(r)
    summary = []
    for (topology, mean_p, ratio, method), group in groups.items():
        errors = [100 * r["parity_error"] for r in group]
        summary.append({
            "topology": topology, "mean_link_error": mean_p, "hot_ratio": ratio, "method": method,
            "maps": len(group), "mean_parity_error_pct": mean(errors),
            "min_parity_error_pct": min(errors), "max_parity_error_pct": max(errors),
            "mean_cx": mean(r["cx"] for r in group), "mean_swaps": mean(r["swaps"] for r in group),
            "fresh_changed_maps": sum(r["fresh_changed"] for r in group),
        })
    return summary


def write_tex(path, summary):
    lines = [r"\begin{table}[htbp]\centering\small", r"\begin{tabular}{llrrr}",
             r"\toprule", r"Graph & Method & Mean error (\%) & Min--max (\%) & Mean CX \\",
             r"\midrule"]
    for r in summary:
        if (r["mean_link_error"], r["hot_ratio"]) != (0.01, 10):
            continue
        name = {"bridge": "Zhao bridge", "shortest": "Shortest path", "fresh": "Fresh greedy"}
        lines.append(f'{r["topology"].capitalize()} & {name[r["method"]]} & '
                     f'{r["mean_parity_error_pct"]:.2f} & '
                     f'{r["min_parity_error_pct"]:.2f}--{r["max_parity_error_pct"]:.2f} & '
                     f'{r["mean_cx"]:.2f}' + r" \\")
    lines += [r"\bottomrule\end{tabular}",
              r"\caption{Exact single-check parity error at 1\% mean link error and 10x hotspot",
              r"contrast. Each link takes a turn as the hot link. Ranges describe hotspot locations.}",
              r"\label{tab:zhao-noise}\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for raw results, summary, and LaTeX table")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = list(run())
    summary = summarize(rows)
    write_csv(args.output / "zhao-study.csv", rows)
    write_csv(args.output / "zhao-study-summary.csv", summary)
    write_tex(args.output / "zhao-study-findings.tex", summary)
    print(f"Verified and evaluated {len(rows)} parity-check cases.")


if __name__ == "__main__":
    main()
