# Quantum Project

This is Ella Luedeke's L332 project on reliability-aware routing of quantum error-correction circuits.

- Use `README.md` for the research question, experiment commands, source papers, and current scope.
- Use Stim QEC memory circuits as workloads. Keep measurement order, detector definitions, and logical observables intact through routing. Check hardware adjacency and ideal detector and observable parities whenever the router changes.
- Compare routers with matched workloads, starting placements, hardware graphs, and noise maps. Keep noise used to route distinct from noise used to simulate when studying calibration drift.
- Report decoded logical failures per memory experiment alongside SWAPs and expanded CX counts. Treat the no-fault cost as a routing proxy. Describe the simulated noise model and keep scheduling costs distinct from Stim tick counts.
- Keep the 19-node grid and heavy-hex pilot runnable from the repo root. On Windows use the existing `.venv\Scripts\python.exe` when available. Record library versions and seeds for reported experiments.
- Preserve exploratory scripts and existing working-tree changes. Keep generated data and Python bytecode out of new commits.
