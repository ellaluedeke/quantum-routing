"""Lower routed Stim QEC circuits to calibrated IBM native instructions."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from math import isclose, log1p, pi
from pathlib import Path

import networkx as nx
import stim
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import ECRGate
from qiskit.quantum_info import Clifford
from qiskit.transpiler import CouplingMap, InstructionProperties, PassManager, Target
from qiskit.transpiler.passes import VF2PostLayout


@dataclass(frozen=True)
class NativeGate:
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()


def snapshot(backend):
    """Use gate-specific target edges, preserving the hardware's qubit IDs."""
    target = backend.target
    entangler, = target.operation_names & {"cx", "cz", "ecr"}
    graph = nx.Graph(sorted(target[entangler]))
    if not nx.is_connected(graph) or len(graph) != backend.num_qubits:
        raise ValueError(f"{backend.name} has a disconnected or incomplete native gate graph.")
    files = [Path(backend.dirname) / getattr(backend, name)
             for name in ("conf_filename", "props_filename")]
    digest = sha256(b"".join(path.read_bytes() for path in files)).hexdigest()
    return entangler, graph, backend.properties().last_update_date.isoformat(), digest


def connected_patch(graph, size, rng, cycle_seeds=()):
    """Grow a connected induced patch from a random root or cycle."""
    if size == len(graph):
        return graph
    selected = set(rng.choice(cycle_seeds)) if cycle_seeds else {rng.choice(sorted(graph))}
    while len(selected) < size:
        frontier = {neighbor for node in selected for neighbor in graph[node]} - selected
        selected.add(rng.choice(sorted(frontier)))
    return graph.subgraph(sorted(selected)).copy()


def pauli_probability_factor(name, qubits):
    if name in {"measure", "reset"}:
        return 1.0
    return 1 + 2 ** -len(qubits)


def calibrated_probabilities(target, entangler, graph):
    """Translate average gate infidelity to Stim's nonidentity Pauli probability."""
    nodes = set(graph)
    probabilities = {}
    for name in (entangler, "rz", "sx", "x", "measure", "reset"):
        for qubits, props in target[name].items():
            if not nodes.issuperset(qubits):
                continue
            error = None if props is None else props.error
            if error is None:
                if name == "reset":
                    error = 0.0
                else:
                    raise ValueError(f"Missing calibration for {name} on {qubits}.")
            probability = pauli_probability_factor(name, qubits) * error
            if not 0 <= probability < 1:
                raise ValueError(f"Invalid Pauli probability for {name} on {qubits}: {probability}")
            probabilities[name, qubits] = probability
    return probabilities


@cache
def native_recipe(name, entangler, directions=()):
    """Translate a one-gate Clifford fragment using Qiskit's basis and direction passes."""
    circuit = QuantumCircuit(2 if name == "CX" else 1)
    if name == "CX":
        circuit.cx(0, 1)
    else:
        if name == "C_XYZ":
            circuit.sdg(0)
        circuit.h(0)
    coupling = CouplingMap(directions) if directions else None
    compiled = transpile(
        circuit, basis_gates=[entangler, "rz", "sx", "x"], coupling_map=coupling,
        initial_layout=list(range(2)) if directions else None,
        routing_method="none", optimization_level=0,
    )
    return tuple(
        NativeGate(item.operation.name, tuple(compiled.find_bit(q).index for q in item.qubits),
                   tuple(float(p) for p in item.operation.params))
        for item in compiled.data
    )


class NativeCompiler:
    def __init__(self, target, entangler, graph):
        self.target = target
        self.entangler = entangler
        self.graph = graph
        self.cx = {}
        for a, b in graph.edges:
            for pair in ((a, b), (b, a)):
                directions = tuple((i, j) for i, j in ((0, 1), (1, 0))
                                   if (pair[i], pair[j]) in target[entangler])
                recipe = self.instantiate(native_recipe("CX", entangler, directions), pair)
                if sum(gate.name == entangler for gate in recipe) != 1:
                    raise RuntimeError(f"Expected a single native entangler per CX on {pair}.")
                self.cx[pair] = recipe
        self.swaps = {
            (a, b): self.cx[a, b] + self.cx[b, a] + self.cx[a, b]
            for a, b in sorted(tuple(sorted(edge)) for edge in graph.edges)
        }

    @staticmethod
    def instantiate(recipe, qubits):
        return tuple(NativeGate(gate.name, tuple(qubits[i] for i in gate.qubits), gate.params)
                     for gate in recipe)

    def lower(self, circuit):
        native = []
        for instruction in circuit.flattened():
            name = instruction.name
            if name in {"TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS"}:
                native.append(instruction)
                continue
            qubits = [q.value for q in instruction.targets_copy()]
            if name in {"CX", "SWAP"}:
                for a, b in zip(qubits[::2], qubits[1::2]):
                    if not self.graph.has_edge(a, b):
                        raise ValueError(f"Nonadjacent {name} on {(a, b)}.")
                    native.extend(self.cx[a, b] if name == "CX" else
                                  self.swaps[tuple(sorted((a, b)))])
            elif name in {"H", "C_XYZ"}:
                for q in qubits:
                    native.extend(self.instantiate(native_recipe(name, self.entangler), (q,)))
            elif name in {"M", "MR", "R"}:
                for q in qubits:
                    if name in {"M", "MR"}:
                        native.append(NativeGate("measure", (q,)))
                    if name in {"R", "MR"}:
                        native.append(NativeGate("reset", (q,)))
            else:
                raise ValueError(f"Unsupported workload operation: {instruction}")
        return native

    def routing_costs(self, probabilities):
        def cost(recipe):
            return sum(-log1p(-probabilities[g.name, g.qubits])
                       for g in recipe if g.name == self.entangler)

        interaction = {pair: cost(recipe) for pair, recipe in self.cx.items()}
        if len(set(interaction.values())) == 1:
            return None
        swaps = {frozenset(pair): cost(recipe) for pair, recipe in self.swaps.items()}
        return interaction, swaps

    def simulate(self, native, probabilities=None):
        """Build a Stim circuit, checking the ordered qargs against the IBM target."""
        circuit = stim.Circuit()
        counts = dict.fromkeys(("cx", "cz", "ecr", "rz", "sx", "x", "measure", "reset"), 0)
        layers = dict.fromkeys(self.graph, 0)
        proxy = 0.0
        for gate in native:
            if isinstance(gate, stim.CircuitInstruction):
                circuit.append(gate)
                continue
            name, qubits = gate.name, gate.qubits
            if qubits not in self.target[name] or not set(qubits) <= self.graph.nodes:
                raise ValueError(f"Unsupported native operation: {gate}")
            counts[name] += 1
            layer = 1 + max(layers[q] for q in qubits)
            for q in qubits:
                layers[q] = layer
            probability = 0.0 if probabilities is None else probabilities[name, qubits]
            if name == "measure":
                circuit.append("M", qubits, probability if probability else [])
                continue
            if name == "ecr":
                for instruction in ecr_clifford():
                    circuit.append(instruction.name,
                                   [qubits[q.value] for q in instruction.targets_copy()])
            elif name == "rz":
                angle = gate.params[0] / (pi / 2)
                if not isclose(angle, round(angle), abs_tol=1e-9):
                    raise ValueError(f"Non-Clifford rotation: {gate}")
                rotation = (None, "S", "Z", "S_DAG")[round(angle) % 4]
                if rotation:
                    circuit.append(rotation, qubits)
            else:
                circuit.append({"sx": "SQRT_X", "reset": "R"}.get(name, name.upper()), qubits)
            if probability:
                if name == self.entangler:
                    proxy -= log1p(-probability)
                circuit.append(f"DEPOLARIZE{len(qubits)}" if name != "reset" else "X_ERROR",
                               qubits, probability)
        return circuit, counts, max(layers.values()), proxy

    def calibrated_post_layout(self, native, probabilities, seed):
        """Use Qiskit VF2PostLayout on the native circuit, with only patch qubits eligible."""
        nodes = sorted(self.graph)
        index = {q: i for i, q in enumerate(nodes)}
        circuit = QuantumCircuit(len(nodes), sum(isinstance(g, NativeGate) and g.name == "measure"
                                                 for g in native))
        measurement = 0
        for gate in native:
            if isinstance(gate, stim.CircuitInstruction):
                continue
            qubits = [index[q] for q in gate.qubits]
            if gate.name == "measure":
                circuit.measure(qubits[0], measurement)
                measurement += 1
            else:
                getattr(circuit, gate.name)(*gate.params, *qubits)
        target = Target(num_qubits=len(nodes))
        for name in (self.entangler, "rz", "sx", "x", "measure", "reset"):
            # VF2 expects average gate infidelities. Convert back from the Pauli model.
            properties = {
                tuple(index[q] for q in qubits): InstructionProperties(
                    error=probability / pauli_probability_factor(name, qubits))
                for (operation, qubits), probability in probabilities.items() if operation == name
            }
            target.add_instruction(self.target.operation_from_name(name), properties)
        manager = PassManager(VF2PostLayout(target=target, seed=seed, strict_direction=True,
                                            max_trials=500, call_limit=100_000))
        manager.run(circuit)
        layout = manager.property_set["post_layout"]
        reason = manager.property_set["VF2PostLayout_stop_reason"].name
        mapping = {} if layout is None else {
            nodes[circuit.find_bit(qubit).index]: nodes[i]
            for qubit, i in layout.get_virtual_bits().items()
        }
        remapped = native
        if mapping:
            remapped = [
                NativeGate(gate.name, tuple(mapping[q] for q in gate.qubits), gate.params)
                if isinstance(gate, NativeGate) else gate
                for gate in native
            ]
        return remapped, mapping, reason


@cache
def ecr_clifford():
    """Convert IBM ECR to a Stim Clifford, with little-endian Qiskit Pauli labels."""
    labels = Clifford(ECRGate()).to_labels(mode="B")
    xs, zs = ([stim.PauliString(label[0] + label[:0:-1]) for label in section]
              for section in (labels[:2], labels[2:]))
    return stim.Tableau.from_conjugated_generators(xs=xs, zs=zs).to_circuit()
