"""Check native Clifford recipes and verify that saved result tables regenerate."""

import csv
from pathlib import Path

import stim

from analyze_cycle_ablation import summarize as summarize_ablation
from analyze_hardware_study import summarize as summarize_hardware
from analyze_study import summarize as summarize_synthetic
from run_hardware_study import BACKENDS
from run_zhao_placement import run as run_placement, summarize as summarize_placement
from run_zhao_study import run as run_zhao, summarize as summarize_zhao
from src.ibm_qec import NativeCompiler, snapshot


def verify_native_recipes():
    for device, backend_type in BACKENDS.items():
        backend = backend_type()
        entangler, graph, _, _ = snapshot(backend)
        compiler = NativeCompiler(backend.target, entangler, graph)
        # Test one physical edge per direction pattern used by this target.
        representatives = {}
        for a, b in sorted(tuple(sorted(edge)) for edge in graph.edges):
            pattern = ((a, b) in backend.target[entangler], (b, a) in backend.target[entangler])
            representatives.setdefault(pattern, (a, b))
        checks = []
        for a, b in representatives.values():
            checks.extend((("CX", (a, b)), ("CX", (b, a)), ("SWAP", (a, b))))
        checks.extend((gate, (min(graph),)) for gate in ("H", "C_XYZ"))
        for name, targets in checks:
            original = stim.Circuit()
            original.append(name, targets)
            native, _, _, _ = compiler.simulate(compiler.lower(original))
            if native.to_tableau() != original.to_tableau():
                raise RuntimeError(f"{device} native recipe differs from {name} on {targets}.")
        print(f"{device}: verified {len(checks)} native Clifford recipes.")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def verify_table(path, expected):
    saved = read_csv(path)
    if len(saved) != len(expected):
        raise RuntimeError(f"Summary row count differs: {path}.")
    for saved_row, expected_row in zip(saved, expected):
        # The synthetic analyzer serializes its union of fields as the CSV header.
        actual = {key: "" if value is None else str(value) for key, value in expected_row.items()}
        if any(saved_row[key] != actual.get(key, "") for key in saved_row) or actual.keys() - saved_row.keys():
            raise RuntimeError(f"Summary does not match regenerated results: {path}.")
    print(f"{path}: {len(saved)} summary rows match.")


def main():
    data = Path("output")
    verify_native_recipes()
    for filename, expected in (("study/study-results.csv", 1728), ("hardware-study.csv", 1440),
                               ("hardware-cycles.csv", 240), ("cycle-ablation.csv", 256)):
        rows = read_csv(data / filename)
        if len(rows) != expected or {row["shots"] for row in rows} != {"2000"}:
            raise RuntimeError(f"Unexpected raw row or shot count: {filename}.")
    verify_table(data / "study/study-summary.csv", summarize_synthetic(data / "study/study-results.csv"))
    verify_table(data / "hardware-summary.csv", summarize_hardware(data / "hardware-study.csv"))
    verify_table(data / "hardware-cycles-summary.csv", summarize_hardware(data / "hardware-cycles.csv"))
    verify_table(data / "cycle-ablation-summary.csv", summarize_ablation(data / "cycle-ablation.csv", 8))
    zhao = list(run_zhao())
    verify_table(data / "zhao-study.csv", zhao)
    verify_table(data / "zhao-study-summary.csv", summarize_zhao(zhao))
    placement = list(run_placement())
    verify_table(data / "zhao-placement.csv", placement)
    verify_table(data / "zhao-placement-summary.csv", summarize_placement(placement))


if __name__ == "__main__":
    main()
