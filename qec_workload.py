from collections import Counter
import networkx as nx
import stim
import matplotlib.pyplot as plt

circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z",
    distance=3,
    rounds=3
)

print(circuit)
print("Qubits:", circuit.num_qubits)
print("Detectors:", circuit.num_detectors)
print("Observables:", circuit.num_observables)
print("Circuit instructions:", len(circuit))

flat = circuit.flattened()

used_qubits = set()
cx_interactions = []

for instruction in flat:
    if instruction.name in ("CX", "H", "R", "MR", "M"):
        targets = instruction.targets_copy()

        for target in targets:
            if target.is_qubit_target:
                used_qubits.add(target.value)

    if instruction.name == "CX":
        targets = instruction.targets_copy()

        for i in range(0, len(targets), 2):
            control = targets[i].value
            target = targets[i + 1].value
            cx_interactions.append((control, target))

print("\n--- Workload analysis ---")
print("Active qubits:", len(used_qubits))
print("Active qubit indices:", sorted(used_qubits))
print("Total CX interactions:", len(cx_interactions))
print("Unique interaction pairs:", len(set(cx_interactions)))

operation_counts = Counter(
    instruction.name for instruction in flat
)

print("Flattened operations:", operation_counts)


interaction_graph = nx.Graph()

interaction_graph.add_nodes_from(used_qubits)
interaction_graph.add_edges_from(set(cx_interactions))

pos = {}

for instruction in circuit:
    if instruction.name == "QUBIT_COORDS":
        targets = instruction.targets_copy()
        coords = instruction.gate_args_copy()

        for target in targets:
            pos[target.value] = tuple(coords)

plt.figure(figsize=(9, 7))

nx.draw(
    interaction_graph,
    pos=pos,
    with_labels=True,
    node_color="lightblue",
    node_size=800,
    font_size=10
)

plt.title("Surface Code Distance-3 Interaction Graph")
plt.show()

# Extract CX interactions by time layer
cx_layers = []
current_layer = []

for instruction in flat:
    if instruction.name == "CX":
        targets = instruction.targets_copy()

        for i in range(0, len(targets), 2):
            control = targets[i].value
            target = targets[i + 1].value
            current_layer.append((control, target))

    elif instruction.name == "TICK":
        if current_layer:
            cx_layers.append(current_layer)
            current_layer = []

if current_layer:
    cx_layers.append(current_layer)

print("\n--- CX scheduling ---")

for i, layer in enumerate(cx_layers):
    print(f"Layer {i + 1}: {len(layer)} interactions: {layer}")

print("Total CX layers:", len(cx_layers))