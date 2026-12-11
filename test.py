
from matplotlib.pyplot import grid
from qiskit import QuantumCircuit
import networkx as nx

from src.architectures import heavy_hex_graph, square_grid_graph
from src.routing import route_circuit

from qiskit import QuantumCircuit

qc = QuantumCircuit(8)

for i in range(8):
    qc.h(i)

for _ in range(3):
    for i in range(7):
        qc.cx(i, i + 1)

    for i in range(4):
        qc.cx(i, i + 4)

qc.measure_all()



architectures = {
    "Square grid": square_grid_graph(),
    "Heavy hex": heavy_hex_graph(distance=3),
}

for name, graph in architectures.items():
    result = route_circuit(qc, graph)

    print(f"\n{name}")
    print("Nodes:", graph.number_of_nodes())
    print("Edges:", graph.number_of_edges())
    print("Degree sequence:", sorted(dict(graph.degree()).values()))
    print("Connected:", nx.is_connected(graph))
    print("Depth:", result["depth"])
    print("CX count:", result["cx_count"])
    print("SWAP count:", result["swap_count"])
    print("Compilation time:", result["compile_time"])

    print("Original operations:", qc.count_ops())
    print("Compiled operations:", result["circuit"].count_ops())

    print("Original depth:", qc.depth())
    print("Compiled depth:", result["circuit"].depth())

    for seed in [42, 123, 456]:
        result = route_circuit(qc, graph, seed=seed)
        print(
            f"Seed {seed}: "
            f"CX={result['cx_count']}, "
            f"Depth={result['depth']}"
        )
