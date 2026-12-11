
import networkx as nx
from qiskit.transpiler import CouplingMap


def square_grid_graph():
    graph = nx.grid_2d_graph(4, 5)
    graph.remove_node((3, 4))  # Remove the last node to make it a 19-qubit graph
    return nx.convert_node_labels_to_integers(graph)


def heavy_hex_graph(distance=3):
    coupling_map = CouplingMap.from_heavy_hex(
        distance=distance,
        bidirectional=True
    )

    graph = nx.Graph()
    graph.add_nodes_from(range(coupling_map.size()))
    graph.add_edges_from(coupling_map.get_edges())

    return graph

def describe_graph(name, graph):
    degrees = dict(graph.degree())

    print(f"\n{name}")
    print(f"Qubits: {graph.number_of_nodes()}")
    print(f"Connections: {graph.number_of_edges()}")
    print(f"Average degree: {sum(degrees.values()) / len(degrees):.2f}")
    print(f"Maximum degree: {max(degrees.values())}")
    print(f"Connected: {nx.is_connected(graph)}")