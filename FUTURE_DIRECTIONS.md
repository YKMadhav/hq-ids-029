# Future directions (kept at the user's request, 2026-12-11)

## 1. Cross-dataset novelty: hold one attack family out of training and test it on a different dataset
Needs a mapping between the datasets' attack names, which only partly exists. From the NetFlow-v3 label map (flow counts verified against the UQ NetFlow v3 page, 2026-12-11), families present in 2 or more sources are:
DoS (UNSW, CIC18, TON, BoT), DDoS (CIC18, TON, BoT), Reconnaissance (UNSW, TON, BoT), Brute force (CIC18, TON), Web (CIC18, TON), Backdoor (UNSW, TON). Everything else is single-source (Botnet, Infiltration, MITM, Ransomware, Theft, Exploits, Fuzzers, Generic, Shellcode, Analysis, Worms) and cannot be tested this way.
Before trusting the unified label, run a label-compatibility check: does a family trained on source A transfer to the same family in source B better than a shuffled-family control? (Semantic mismatches: brute force FTP/SSH vs web password cracking; UNSW DoS vs BoT floods; UNSW vs TON backdoor.)
Also test whether benign traffic alone identifies the source (source classifier on benign flows); if it does, any cross-source result is confounded.

## 2. Synthetic multi-source dataset (plan: user's exported chat + HQ-IDS-029_dataset_plan.xlsx)
Staged after direction 1. Pass mark must beat the cheap real baseline: 100-1,000 labelled flows from the target network (AUC about 0.91 / 0.97 in our results).

## Status update 2026-12-12
Direction 1 (cross-dataset novelty) was run on four NetFlow-v3 sources: `benchmark/NOVELTY_V3_RESULTS.md`. Result: removing the family from training makes no difference (the failure is source shift, not novelty). Still open: a source-invariant feature learner, and a held-out source that is not one of these four.

## Status update 2026-12-12 (b)
Source-invariant features (feature dropping, benign-referenced normalisation, gradient-reversal adversary) were tested: `benchmark/INVARIANT_V3_RESULTS.md`. None improved zero-shot transfer; the source stayed readable (95-100%) in every representation. Still open: stronger adversaries or more source domains, and a held-out source outside these four.

## Direction 2 status: CTU-13 (licence confirmed; later run on all 13 scenarios, see `research/CTU13_OPERATIONAL_RESULTS.md`)

**License confirmed, 2026-12-27: Scenario 1 (Botnet-42) downloaded and benchmarked.**
The publisher overview explicitly states CTU-13 is released under CC-BY 2.0.
The raw bidirectional NetFlow file remains outside git; provenance, source URL,
download date, size, and SHA-256 are recorded in `data/CTU13_PROVENANCE.md`.

## Direction 4 status: few-shot adaptation

**Exploratory verified locally, 2026-12-27.** The synthetic-flow benchmark
measured 5, 20, and 50 chronological labelled target flows across 5 seeds and
5 windows. Nearest-neighbour, XGBoost and RBF one-class controls had 1.000
median recall and continuous MPS/TTN had 0.000. Toy data only; not in the paper.

## Direction 5 status: MAWI/MAWILab stress

**Pure-local synthetic stress, 2026-12-27.** No MAWI or MAWILab files were
present and none were downloaded. The synthetic backbone stress and drift report
is in `benchmark/mawi_stress_benchmark.py` and
`benchmark/results/direction5_mawi_stress_summary.csv`. Synthetic labels are
simulation ground truth, never MAWILab detector-consensus labels.

## Direction 6 status: quantum-native telemetry/QKD subproject

**Exploratory local simulation, 2026-12-27.** The separate subproject in
`quantum_native/` evaluates simulated decoy-state BB84 measurement aggregates
with classical baselines. It does not use raw quantum states or hardware
telemetry. `data/real_traces/salrashid123_x25519mlkem768_go.cap` is a classical
PQC TLS capture and is explicitly excluded. No quantum advantage claim is made.

## Status update 2026-12-12 (c)
Direction 2 (Full vs matched classical at 50+50 shots, 10 seeds, 8 and 20 epochs, frozen-circuit and MLP controls): `benchmark/GAP_V3_RESULTS.md`. The earlier +0.020 gap fell to +0.006-0.010, and the Full hybrid is not distinguishable from a frozen random circuit or an MLP head.

## Status update 2026-12-12 (d)
Hardware robustness check done on ibm_kingston (Open Plan): `quantum/HARDWARE_RESULT.md`. AUC 0.9179 against 0.9165 exact (diff +0.0014, CI [-0.0026, +0.0054]).
