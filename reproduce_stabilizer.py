"""Reconstruct the local Z-parity routing result of Zhao et al., Eq. 6."""

import argparse
from itertools import product

import networkx as nx
import stim

from src.architectures import heavy_hex_graph, square_grid_graph


DATA = tuple(range(4))
SYNDROME, BRIDGE = 4, 5


def zhao_circuit(mapping=None):
    """Return the reproduced five-layer circuit with logical or physical labels."""
    q1, q2, q3, q4 = DATA
    z, bridge = SYNDROME, BRIDGE
    layers = [
        [(q3, bridge), (q1, z)],
        [(q4, bridge), (q2, z)],
        [(bridge, z)],
        [(q4, bridge)],
        [(q3, bridge)],
    ]
    gadget = stim.Circuit()
    for layer in layers:
        gadget.append("CX", [qubit if mapping is None else mapping[qubit]
                             for pair in layer for qubit in pair])
        gadget.append("TICK")
    return gadget


def direct_check():
    circuit = stim.Circuit()
    circuit.append("CX", [qubit for data in DATA for qubit in (data, SYNDROME)])
    return circuit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ibm", action="store_true",
                        help="also test direct embedding on the IBM processor graphs")
    args = parser.parse_args()
    gadget = zhao_circuit()
    # On arbitrary bridge input, the reference includes one bridge-to-Z
    # CX. Its effect vanishes for the initialized bridge in Eq. 6.
    reference = direct_check()
    reference.append("CX", [BRIDGE, SYNDROME])
    if gadget.to_tableau() != reference.to_tableau():
        raise RuntimeError("Routed gadget does not match the reference Clifford.")
    for bits in product((0, 1), repeat=4):
        trial = stim.Circuit()
        flips = [qubit for qubit, bit in enumerate(bits) if bit]
        if flips:
            trial.append("X", flips)
        trial += gadget
        trial.append("M", list(range(6)))
        if list(trial.compile_sampler().sample(1)[0]) != [*bits, sum(bits) % 2, 0]:
            raise RuntimeError(f"Wrong output for input {bits}.")
    cx_layers = [i.targets_copy() for i in gadget if i.name == "CX"]
    interaction = nx.Graph((a.value, b.value)
                           for layer in cx_layers for a, b in zip(layer[::2], layer[1::2]))
    print("Z parity correct for all 16 data inputs. Full Clifford equivalence verified.")
    print(f"Routed CXs: {sum(map(len, cx_layers)) // 2}. CX layers: {len(cx_layers)}.")
    print(f"Maximum required degree: {max(dict(interaction.degree()).values())}.")
    graphs = {"grid": square_grid_graph(), "heavy_hex": heavy_hex_graph()}
    if args.ibm:
        from run_hardware_study import BACKENDS
        from src.ibm_qec import snapshot

        graphs.update((name, snapshot(backend())[1]) for name, backend in BACKENDS.items())
    for name, hardware in graphs.items():
        matcher = nx.algorithms.isomorphism.GraphMatcher(hardware, interaction)
        print(f"Direct gadget embedding on {name}: {matcher.subgraph_is_monomorphic()}")


if __name__ == "__main__":
    main()
