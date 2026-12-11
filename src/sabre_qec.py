"""Fixed-placement LightSABRE routing with preserved Stim record boundaries."""

import stim
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreSwap


def route_sabre(original, graph, placement, seed):
    nodes = sorted(graph)
    index = {node: position for position, node in enumerate(nodes)}
    circuit = QuantumCircuit(len(nodes))
    metadata = []
    for instruction in original.flattened():
        name = instruction.name
        if name == "QUBIT_COORDS":
            continue
        if name in ("TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS"):
            circuit.barrier()
            metadata.append(instruction)
            continue
        targets = [index[placement[target.value]] for target in instruction.targets_copy()]
        if name == "CX":
            for a, b in zip(targets[::2], targets[1::2]):
                circuit.cx(a, b)
            continue
        if name not in ("R", "M", "MR", "H", "C_XYZ") or instruction.gate_args_copy():
            raise ValueError(f"Unsupported workload operation: {instruction}")
        if name in ("M", "MR"):
            # One opaque operation retains the ordered list of measurement
            # targets. It is a directive so SABRE does not route it as a gate.
            for qubit in targets:
                circuit.barrier()
                metadata.append((name, nodes[qubit]))
        else:
            for qubit in targets:
                circuit.append(Gate(name, 1, []), [qubit])

    coupling = CouplingMap([(index[a], index[b]) for a, b in graph.edges])
    coupling.make_symmetric()
    routed = PassManager(SabreSwap(coupling, heuristic="decay", seed=seed, trials=4)).run(circuit)
    output = stim.Circuit()
    moved = dict(zip(nodes, nodes))
    markers = iter(metadata)
    swap_count = 0
    for instruction in routed.data:
        name = instruction.operation.name
        qubits = [nodes[routed.find_bit(qubit).index] for qubit in instruction.qubits]
        if name == "barrier":
            marker = next(markers)
            if isinstance(marker, tuple):
                output.append(marker[0], [moved[marker[1]]])
            else:
                output.append(marker)
        elif name == "swap":
            a, b = qubits
            if not graph.has_edge(a, b):
                raise RuntimeError("SABRE inserted a nonlocal SWAP.")
            for start, current in moved.items():
                if current == a:
                    moved[start] = b
                elif current == b:
                    moved[start] = a
            output.append("SWAP", qubits)
            swap_count += 1
        else:
            if name == "cx" and not graph.has_edge(*qubits):
                raise RuntimeError("SABRE emitted a nonlocal CX.")
            output.append(name.upper(), qubits)
    if next(markers, None) is not None:
        raise RuntimeError("SABRE removed a record boundary.")
    return {"circuit": output, "swap_count": swap_count}
