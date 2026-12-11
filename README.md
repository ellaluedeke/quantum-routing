# Reliability-aware routing for quantum error correction

**Research question.** Under what hardware connectivity and noise conditions does noise-adaptive routing improve the logical reliability of QEC workloads?

The study combines a controlled synthetic grid/heavy-hex sweep with IBM processor graphs and archived hardware calibrations. Both use distance-3 surface- and color-code memories, decoded failures per memory experiment, and routing overhead. The Zhao parity-routing reproduction remains part of the study. Dirty-qubit borrowing is out of scope.

## Run the IBM hardware-snapshot study

Use the existing Windows environment from the repository root. In a fresh Python 3.12 venv, run `python -m pip install -r requirements-hardware.txt`. The IBM snapshots are bundled with IBM Runtime 0.27.0. The runner works offline and requires no IBM account.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force output | Out-Null
.\.venv\Scripts\python.exe run_hardware_study.py --blocks 1 --shots 100
.\.venv\Scripts\python.exe run_hardware_study.py --patch-size 0 --blocks 1 --shots 100 --conditions snapshot
.\.venv\Scripts\python.exe run_hardware_study.py --blocks 12 --shots 2000 --seed 20261130 |
    Set-Content -Encoding ascii output/hardware-study.csv
.\.venv\Scripts\python.exe analyze_hardware_study.py output/hardware-study.csv output/hardware-summary.csv
.\.venv\Scripts\python.exe run_hardware_study.py --cycle-patches --blocks 6 --shots 2000 --conditions hotspots_10x snapshot |
    Set-Content -Encoding ascii output/hardware-cycles.csv
.\.venv\Scripts\python.exe analyze_hardware_study.py output/hardware-cycles.csv output/hardware-cycles-summary.csv
.\.venv\Scripts\python.exe reproduce_stabilizer.py --ibm
```

### Hardware study design

| Factor | Hardware-snapshot setting |
| --- | --- |
| Connectivity | IBM Torino and Brisbane's actual ordered native-gate couplings from archived IBM snapshots. The default samples connected 19-qubit induced patches using original hardware IDs. Use `--cycle-patches` to grow patches from hardware cycles or `--patch-size 0` for the full processors. |
| Native gates | Torino uses CZ and Brisbane uses ECR. Qiskit lowers CXs and each three-CX SWAP into the device basis. Ordered native qargs are validated against the IBM target. |
| Noise variation | Uniform and 4×/10× synthetic hot links at the same mean entangler error as the patch snapshot. The hot links are shared across the two ratios. |
| Noise level | Half, unscaled, and double snapshot entangler noise on the same patch and placement, with the calibrated gate-error pattern held fixed. |
| Calibration freshness | Fresh routing uses the evaluation entangler errors. Stale routing uses a seeded reassignment of link error bundles with the same distribution and direction multiplicity. Every arm is simulated on the evaluation map. |
| Fixed-placement routers | Greedy shortest path, fresh and stale noise-adaptive greedy routing, and LightSABRE. |
| Qiskit calibrated reference | LightSABRE followed by direction-aware `VF2PostLayout` on the same patch. This arm can change the effective placement while preserving the native gate sequence, SWAP count, and record order. Compare it directly with fixed-placement LightSABRE to estimate the effect of post-layout selection. |
| Outcomes | Logical failures and shots, SWAPs, expanded CX equivalents, native entanglers and one-qubit gates, physical-wire layers, and the entangler no-fault proxy. |

Two-qubit and one-qubit calibration infidelities are converted to independent symmetric Pauli depolarization with total nonidentity probability `(d+1)/d × infidelity` for gate dimension `d`. Readout uses an independent symmetric measurement-record flip at the calibrated assignment-error rate. Single-qubit and readout calibration stay fixed across the six noise conditions. The two snapshots lack reset error estimates, so reset is ideal. Idle error, crosstalk, leakage, and coherent and temporal correlations are omitted. Native physical-wire layers assume unit-duration operations and ignore Stim ticks. SWAP orientation is fixed by physical qubit IDs, and the adaptive greedy objective prices the entanglers only. Reported logical failure uses a circuit-specific, noise-informed PyMatching decoder.

The CSV records calibration timestamps and snapshot hashes, native basis, patch IDs, edge count, cycle rank, graph diameter, evaluation noise statistics, placements, package versions, and seeds. The analyzer reports paired percentage-point changes and pointwise 95% intervals, with exploratory tree-versus-cyclic patch summaries. When `relative_to_condition` is populated, `delta_pp` is the same-block change in a routing effect between the two noise conditions. The graph, basis, and calibration all differ across processors, so processor comparisons describe the combined conditions. The synthetic grid/heavy-hex sweep supplies the more controlled connectivity contrast. The hardware-derived simulations use archived snapshots and make no claim about current calibration or execution on a real device.

## Extend the Zhao parity-check reproduction

```powershell
.\.venv\Scripts\python.exe run_zhao_study.py output
.\.venv\Scripts\python.exe run_zhao_placement.py output
```

The study compares the bridge check, shortest path, and fresh greedy routing on the same six-qubit grid tile and its matched tree. The methods share a starting placement and noise map. Uniform and 4x/10x single-hotspot conditions use the same mean link error within each graph. The runner checks all 16 data inputs for each distinct ideal circuit, computes exact syndrome error by propagating a Pauli observable, and cross-checks the calculation with Stim. It writes 156 raw cases and a summary. This experiment measures one parity check. The memory experiments measure decoded logical failure.

The placement experiment exhaustively scores the same bridge-compatible layouts for the bridge and SWAP-based check on `2x3` and `2x4` grids. It compares fixed versus selected placement, and shortest-path versus fresh greedy SWAP routing. Placement selection minimizes the exact modeled syndrome error using the evaluated link map.

## Reproduce the remaining experiments

Run the IBM study and the Zhao extension above, then run the paired cycle-edge experiment and synthetic sweep from the repository root. Use Python 3.12 and `requirements-hardware.txt`. Once all results are available, run `verify_reproduction.py` to check saved results without rerunning the memory shots.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force output/study | Out-Null
.\.venv\Scripts\python.exe reproduce_stabilizer.py
.\.venv\Scripts\python.exe run_cycle_ablation.py output/cycle-ablation.csv
.\.venv\Scripts\python.exe analyze_cycle_ablation.py output/cycle-ablation.csv output/cycle-ablation-summary.csv
.\.venv\Scripts\python.exe run_study.py --blocks 12 --shots 2000 --seed 20261124 |
    Set-Content -Encoding ascii output/study/study-results.csv
.\.venv\Scripts\python.exe analyze_study.py output/study/study-results.csv output/study
.\.venv\Scripts\python.exe verify_reproduction.py
```

The synthetic study matches four arms on each randomized placement and evaluation map. The paired IBM edge-deletion experiment compares fresh greedy and shortest path on the same patch before and after cutting one cycle edge. The raw data record the removed edge, shared placement, and routed-circuit hashes. The package verifier checks all four result datasets and regenerated summary values, and independently verifies native CX, SWAP, H, and color-code Clifford recipes. The local reproduction verifies Zhao et al.'s Z-check parity gadget and tests its embedding.

## Run the pilot

The commands below use PowerShell from the repository root and the existing Python environment. For a fresh environment, install the pilot's dependencies with `python -m pip install networkx numpy stim pymatching qiskit`. The workspace pilot used Python 3.12.6, NetworkX 3.7, NumPy 2.5.4, Stim 1.16.0, PyMatching 2.4.0, and Qiskit 1.2.1.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe run_experiment.py --maps 1 --shots 100
.\.venv\Scripts\python.exe run_experiment.py --maps 3 --shots 2000 --seed 42 |
    Set-Content -Encoding ascii "$env:TEMP\quantum-routing-pilot.csv"
.\.venv\Scripts\python.exe summarize_pilot.py "$env:TEMP\quantum-routing-pilot.csv"
```

The second command produces 216 rows with workload, topology, hot links, routing mode, expanded CX and SWAP counts, proxy cost, sampling seed, shots, and decoded logical failures. Native CX count assumes three CXs per SWAP. The runner checks that uniform noise produces identical circuits and tests ideal routed measurement parities against the original circuit.

The summary pairs routers within each map and reports adaptive-minus-oblivious logical failure in percentage points, its range across maps, the map win/tie/loss counts, and the mean CX change. Map ranges describe observed variation. They are not confidence intervals.

## Experimental design

| Factor | Pilot setting |
| --- | --- |
| QEC workloads | Distance-3 rotated surface-code Z memory and color-code XYZ memory, each with three rounds |
| Connectivity | 19-node square-grid patch and 19-node heavy-hex graph |
| Routing | Greedy shortest path and greedy noise-aware path, both with sorted initial placement and the same movable operand |
| Clean link error | Two-qubit depolarizing probability of 0.05%, 0.2%, or 1% per CX |
| Link variation | About 20% hot links per map, with 1×, 4×, or 10× the clean-link error |
| Outcome | Fraction of shots where PyMatching's predicted logical observable differs from the simulated observable |

The pilot uses symmetric, static link noise and ideal reset, measurement, single-qubit gates, and idle time. Each arm gets its own noise-matched detector error model, so the comparison measures routing with a decoder informed by its circuit's noise. The noise-aware router uses a local no-fault proxy for each interaction and the SWAPs needed to reach it. Whole-circuit logical error can move in a different direction. The pilot's serialized Stim ticks are bookkeeping. A depth comparison needs a common scheduler and a defined gate-duration model.

## Original pilot and follow-up questions

The original pilot used a single sorted placement and three maps. Idle-noise experiments, QEC-specific placement, and additional code distances are follow-up questions. A QEC threshold claim requires multiple code distances and finite-size scaling.

## References

- Huo et al. (2025), [Revisiting Noise-adaptive Transpilation in Quantum Computing](https://arxiv.org/abs/2507.01195). Motivates testing whether the benefit justifies updating calibration-informed compilation, using a different workload and outcome from this project.
- Zhao, Yan and Ni (2025), [A simple universal routing strategy for reducing the connectivity requirements of quantum LDPC codes](https://arxiv.org/abs/2509.00850). Recent QEC-specific routing reference with a surface-code example.
- IBM Quantum, [archived IBM Quantum system snapshots](https://qiskit.qotlabs.org/docs/api/qiskit-ibm-runtime/fake-provider) and [Qiskit VF2PostLayout](https://qiskit.qotlabs.org/docs/api/qiskit/qiskit.transpiler.passes.VF2PostLayout).
