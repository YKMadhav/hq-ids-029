# Hardware robustness check: the trained 4-qubit layer on ibm_kingston (IBM Open Plan, free)

Run date 2026-12-12. Package: `hw_package/` (inputs `hw_inputs.npz`, scripts `run_ibm.py`, `analyze.py`). Raw counts: `hw_package/results/hardware_200pc.json` (400 circuits, 8 jobs) and `hardware_5pc.json` (10-circuit test run). Numbers below were recomputed from the raw counts here, independently of the user's printout.

**What was run.** One trained Full hybrid (family DDoS held out, target NF3_TON, seed 0, 20 epochs, 890 parameters). Encoder and output layer ran on a laptop. Only the 4-qubit circuit (depth 27 after transpilation, 6 CZ gates) ran on `ibm_kingston`, 1,000 shots per circuit, for 400 never-trained-on flows (200 attack, 200 benign). Cost: 120 s of QPU time for the full run plus 5 s for the test, on the free Open Plan (plan confirmed as `open` by the script).

| Measure | Exact simulator | Ideal shot sampling | Noisy simulator (FakeKingston) | Real hardware |
|---|---|---|---|---|
| AUC on the 400 flows | 0.9165 | 0.9168 | 0.9187 | **0.9179** |
| Mean abs error of the 4 expectation values | 0 | 0.0172 | 0.0765 | **0.027** |

- AUC difference, hardware minus exact: +0.0014, bootstrap 95% CI [-0.0026, +0.0054]. Not distinguishable from zero.
- Hardware and exact scores correlate at 0.9996 (per-qubit expectation values 0.9993-0.9996).
- At the 5% false-positive operating point set from the exact scores: TPR 0.595 (exact) against 0.585 (hardware); hardware FPR 0.050.
- AUC in four 100-circuit blocks, hardware against exact: 0.884/0.887, 0.942/0.949, 0.913/0.908, 0.917/0.917.
- Per-qubit bias (hardware minus exact): +0.019 on qubit 0, within 0.003 on the others.
- Repeating the same 10 circuits in the two hardware runs differs by 0.0215 on average, about what shot noise alone gives.

**Reading.** [Certain] The trained circuit runs on real hardware with no measurable loss of detection quality: the AUC matches the exact simulator within +-0.005. [Likely] The circuit is shallow, and the output layer averages over four expectation values, so small errors in each barely change the score. [Likely] The FakeKingston noise model overstated the real error (0.077 against 0.027), so it is a pessimistic stand-in for the device on the day of the run. This agrees with the earlier simulated-noise result (AUC change under 0.001).

**What it does not show.**
- It is not a test of quantum advantage. It shows only that the simulated model survives real noise. The controls (`GAP_V3_RESULTS.md`) show a frozen random circuit or an MLP head performs the same.
- One model, one pair, one seed, 400 flows. The interval above is wide relative to any effect worth caring about.
- Inference only: the model was trained in noiseless simulation, nothing was trained on hardware.
- Run on one day, one device. Device noise changes over days.
