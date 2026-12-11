
from math import log1p

import networkx as nx
import stim
import numpy as np


def get_active_qubits(circuit):
    """Get all qubits used by actual circuit operations."""
    active = set()

    for instruction in circuit.flattened():
        if instruction.name == "QUBIT_COORDS":
            continue

        for target in instruction.targets_copy():
            if target.is_qubit_target:
                active.add(target.value)

    return sorted(active)


def route_stim_circuit(circuit, graph, edge_errors=None, initial_mapping=None, *,
                       native_costs=None):
    """
    Greedy, noise-oblivious routing using shortest-path SWAP insertion.

    Initial placement: sorted logical qubits onto sorted physical nodes.
    Routing: move the first CX operand towards the second along a
    shortest hardware path until they are adjacent.

    With edge_errors, minimize the negative log of the no-fault proxy
    for the inserted SWAPs and final CX. Keys are unordered frozensets.
    Alternatively, native_costs supplies precomputed negative log costs
    for directed CX implementations and unordered SWAP implementations.
    SWAPs are represented as ideal Stim SWAP gates.
    """

    graph = graph.copy()

    if not nx.is_connected(graph):
        raise ValueError("Hardware graph must be connected.")

    logical_qubits = get_active_qubits(circuit)
    physical_nodes = sorted(graph.nodes())

    if len(logical_qubits) > len(physical_nodes):
        raise ValueError("Not enough physical qubits.")

    # Initial placement
    if initial_mapping is None:
        initial_mapping = dict(zip(logical_qubits, physical_nodes))
    if (set(initial_mapping) != set(logical_qubits)
            or not set(initial_mapping.values()) <= set(physical_nodes)
            or len(set(initial_mapping.values())) != len(logical_qubits)):
        raise ValueError("Initial placement must map each logical qubit to a distinct hardware node.")
    logical_to_physical = initial_mapping.copy()

    physical_to_logical = {p: None for p in physical_nodes}
    if edge_errors is not None and native_costs is not None:
        raise ValueError("Choose either symmetric link errors or native costs.")
    interaction_costs, swap_costs = native_costs or (None, None)
    if edge_errors is not None and len(set(edge_errors.values())) > 1:
        edge_costs = {
            frozenset((p, q)): -log1p(-edge_errors[frozenset((p, q))])
            for p, q in graph.edges
        }
        interaction_costs = {
            (p, q): edge_costs[frozenset((p, q))] for p in graph for q in graph[p]
        }
        swap_costs = {edge: 3 * cost for edge, cost in edge_costs.items()}

    for logical, physical in logical_to_physical.items():
        physical_to_logical[physical] = logical

    output = stim.Circuit()
    swap_count = 0
    routed_cx_count = 0

    def insert_swap(p, q):
        """Insert a physical SWAP and update the state mapping."""
        nonlocal swap_count

        if not graph.has_edge(p, q):
            raise ValueError(f"Cannot SWAP nonadjacent qubits: {p}, {q}")

        # Isolate this operation in its own time step.
        output.append("TICK")
        output.append("SWAP", [p, q])
        output.append("TICK")

        logical_p = physical_to_logical[p]
        logical_q = physical_to_logical[q]

        physical_to_logical[p] = logical_q
        physical_to_logical[q] = logical_p

        if logical_p is not None:
            logical_to_physical[logical_p] = q

        if logical_q is not None:
            logical_to_physical[logical_q] = p

        swap_count += 1

    def route_pair(logical_a, logical_b):
        """Make two logical qubits physically adjacent."""
        physical_a = logical_to_physical[logical_a]
        physical_b = logical_to_physical[logical_b]

        if interaction_costs is None:
            if graph.has_edge(physical_a, physical_b):
                return
            path = nx.shortest_path(graph, physical_a, physical_b)[:-1]
        else:
            # The second operand stays fixed while Dijkstra prices SWAPs.
            movement_graph = nx.subgraph_view(
                graph, filter_node=lambda node: node != physical_b
            )
            costs, paths = nx.single_source_dijkstra(
                movement_graph,
                physical_a,
                weight=lambda p, q, _: swap_costs[frozenset((p, q))],
            )
            endpoint = min(
                (node for node in graph[physical_b] if node in costs),
                key=lambda node: (
                    costs[node] + interaction_costs[node, physical_b],
                    len(paths[node]),
                    node,
                ),
            )
            path = paths[endpoint]

        for p, q in zip(path, path[1:]):
            insert_swap(p, q)

    flat_circuit = circuit.flattened()

    for instruction in flat_circuit:

        # QUBIT_COORDS describe the original workload layout.
        # They are omitted because states move between hardware nodes.
        if instruction.name == "QUBIT_COORDS":
            continue

        # Route each CX pair individually.
        if instruction.name == "CX":
            targets = instruction.targets_copy()

            for i in range(0, len(targets), 2):
                logical_a = targets[i].value
                logical_b = targets[i + 1].value

                route_pair(logical_a, logical_b)

                physical_a = logical_to_physical[logical_a]
                physical_b = logical_to_physical[logical_b]

                output.append("TICK")
                output.append("CX", [physical_a, physical_b])
                output.append("TICK")

                routed_cx_count += 1

            continue

        # Remap qubit targets in all other instructions.
        # Measurement-record targets are left unchanged.
        mapped_targets = []

        for target in instruction.targets_copy():
            if target.is_qubit_target:
                mapped_targets.append(
                    logical_to_physical[target.value]
                )
            else:
                mapped_targets.append(target)

        output.append(
            instruction.name,
            mapped_targets,
            instruction.gate_args_copy()
        )

    return {
        "circuit": output,
        "initial_mapping": initial_mapping.copy(),
        "final_mapping": logical_to_physical.copy(),
        "swap_count": swap_count,
        "cx_count": routed_cx_count,
        "total_qubits": output.num_qubits,
    }


def validate_routing(original, routed, shots=100):

    original_sampler = original.compile_detector_sampler(seed=42)
    routed_sampler = routed.compile_detector_sampler(seed=42)

    original_detectors, original_observables = (
        original_sampler.sample(
            shots=shots,
            separate_observables=True
        )
    )

    routed_detectors, routed_observables = (
        routed_sampler.sample(
            shots=shots,
            separate_observables=True
        )
    )

    detectors_match = np.array_equal(
        original_detectors,
        routed_detectors
    )

    observables_match = np.array_equal(
        original_observables,
        routed_observables
    )

    print("\n--- Correctness validation ---")
    print("Detector samples match:", detectors_match)
    print("Observable samples match:", observables_match)

    return detectors_match and observables_match

if __name__ == "__main__":

    # Import or construct these using your existing graph functions.
    from src.architectures import square_grid_graph, heavy_hex_graph

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3
    )

    architectures = {
        "Square grid": square_grid_graph(),
        "Heavy hex": heavy_hex_graph(distance=3),
    }

    for name, graph in architectures.items():

        print(f"\n{'=' * 40}")
        print(name)
        print(f"{'=' * 40}")

        result = route_stim_circuit(circuit, graph)

        routed = result["circuit"]

        print("Physical qubits:", graph.number_of_nodes())
        print("Hardware edges:", graph.number_of_edges())
        print("Active workload qubits:", len(get_active_qubits(circuit)))
        print("Inserted SWAPs:", result["swap_count"])
        original_cx_count = sum(
            len(instruction.targets_copy()) // 2
            for instruction in circuit.flattened()
            if instruction.name == "CX"
        )
        print("Original CX gates:", original_cx_count)
        print("Routed CX gates:", result["cx_count"])
        print("Routed circuit qubits:", routed.num_qubits)
        print("Routed circuit instructions:", len(routed))

        validate_routing(circuit, routed)
