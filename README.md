# Project HQ-IDS-029: hybrid quantum-classical network intrusion detection

**Result: we found no evidence of a quantum advantage.** On the official UNSW-NB15 split with duplicates
removed, XGBoost is ahead of the hybrid model, and training the quantum circuit was in no run
significantly better than bypassing or freezing it. The gap between the hybrid and a classical MLP
depends on the platform; `paper/paper.tex` gives every run side by side. This is research code, not a
deployable detector: false-positive rates are high.

## Which files are current

| What | Where |
|---|---|
| Manuscript (the authoritative account, with limits) | `paper/paper.tex` |
| Numbers in the manuscript | `results/PAPER_NUMBERS.json`, `paper/generated_numbers.tex` (made by `scripts/generate_paper_numbers.py`; some reproducibility figures are filled in by hand in `reproduction/rerun_comparison.json`) |
| How to rerun | `REPRODUCE.md`, `RUN_ON_MAC.md`, `datasets/README.md` |
| Reruns on other machines and audits | `reproduction/` |
| Historical, do not cite | `PROJECT_FINAL_REPORT.md`, `EXECUTION_LOG.md`, `SCIENTIFIC_STATUS.md`, `archive/` |

There are two pipelines. The *original* one (`src/`, `experiments/`, `qadv/`, `reproduce.sh`, Python 3.11)
is the audited UNSW-NB15 study and the advantage search. The *rebuilt* one (`classical/`, `benchmark/`,
`quantum/`, `run_everything.py`) is the classical study, the NetFlow benchmark, the matched controls and the
IBM hardware check. Full raw datasets are not in git; a few small samples are.

Code licence: MIT (`LICENSE`). Data is not covered: see `DATA_LICENCES.md`.

The sections below describe the design of the original pipeline. Accuracy figures in them are historical.

## 1. Overview
Project **HQ-IDS-029** (`hq-ids-029`) investigates and implements a resource-constrained, NISQ-compatible Hybrid Quantum-Classical Network Intrusion Detection System. Operating within a strict hardware budget of $\le 4$ to $6$ qubits, the architecture integrates:
- High-throughput classical network flow preprocessing and skew reduction.
- Classical compression via bottleneck encoders (PyTorch Autoencoder / MLP) reducing high-dimensional network flow representations down to 4 latent continuous parameters $z \in [-\pi, \pi]^4$.
- Parameterized Quantum Circuits (PQCs) utilizing entangling feature maps (`ZZFeatureMap` / data re-uploading) and variational ansatzes (`RealAmplitudes` / `TwoLocal`) measured via Pauli-$Z$ expectation values.
- Classical decision heads for binary threat detection and zero-day anomaly classification.
- Rigorous ablation controls, classical tree ensemble baselines (Random Forest, XGBoost), and simulated NISQ noise with readout error mitigation.

## 2. Theoretical & Literature Backbone
This codebase operationalizes key insights from foundational literature in QML network security:
1. **Abreu et al. (QuantumNetSec / QML-IDS)**: Benchmarking VQC, QSVM, and QCNN against flow datasets (UNSW-NB15, CICIDS2017, CICIoT23).
2. **Resource-Constrained Encoders**: Compressed feature representations ($\le 4$ qubits) via classical MLP encoders + VQC with simulated assignment-matrix readout correction.
3. **Critical Baseline Auditing**: Rigorous benchmarking demonstrating that classical tree ensembles (Random Forest, XGBoost) remain formidable baselines, mandating strict ablation controls to prevent attribution of classical post-processing power to "quantum advantage."
4. **Fourier Expansion in QML (Schuld et al.)**: Schuld et al. show that single-qubit rotation encoding in variational circuits yields truncated Fourier series, which motivates classical Fourier surrogates. The surrogates in this repo are not parameter-matched to the circuit.
5. **Spadari et al. (University of Napoli Federico II / Verona)**: Quantum and classical traffic classification studies at the mobile-network edge. This repository's separate Phase 4 experiment is only a $k=2$ connection-setup header proxy using proto, sttl, dttl, swin, and dwin; it is not a raw-PCAP or literal packet-prefix study.

## 3. Repository Architecture
```text
hq-ids-029/
├── README.md               # Project overview and reproduction guidelines
├── requirements.txt        # Python dependency manifest
├── EXECUTION_LOG.md        # Chronological audit trail of all actions and autonomous decisions
├── configs/
│   └── config.yaml         # Centralized hyperparameters, seeds, and qubit budgets
├── data/                   # Raw and processed flow datasets (CSV/PCAP/Parquet)
├── notebooks/              # Exploratory data analysis and circuit visualization
├── src/
│   ├── data_loader.py      # Flow data generation, cleaning, log scaling, and normalization
│   ├── classical_models.py # RF, XGBoost, MLP baseline classifiers
│   ├── encoders.py         # PyTorch Autoencoder and Bottleneck MLP compressors
│   ├── quantum_circuits.py # Qiskit and PennyLane feature maps and variational ansatzes
│   ├── hybrid_pipeline.py  # End-to-end PyTorch-QML neural network module
│   └── error_mitigation.py # M3 readout mitigation and dynamical decoupling routines
├── experiments/
│   ├── run_baselines.py    # Classical baseline benchmarking suite
│   ├── run_hybrid_sim.py   # Hybrid quantum simulator benchmarking
│   └── run_ablation.py     # Rigorous ablation studies (quantum bypassed/frozen)
└── results/
    ├── figures/            # ROC-AUC curves, confusion matrices, circuit diagrams
    └── metrics.csv         # Structured comparative metrics log
```

## 4. Setup & Quickstart
```bash
# Clone or navigate to the repository
cd hq-ids-029

# Install dependencies
pip install -r requirements.txt

# Run initial pipeline verification with synthetic dummy traffic
python3 src/data_loader.py
```

## 5. Reproducing the Full Benchmark

Run the four stages in order. Every stage writes CSV artifacts to `results/` and
appends an audit entry to `EXECUTION_LOG.md`.

```bash
# Stage 1: classical baselines (Random Forest, XGBoost, Classical MLP) x 5 seeds
python3 experiments/run_baselines.py

# Stage 2: Hybrid QNN on the real UNSW-NB15 test splits x 5 seeds
python3 experiments/run_hybrid_sim.py

# Stage 3: 3-variant quantum-layer ablation + true shot-based Qiskit Aer
#          NISQ simulation (1024 shots, depolarising + readout noise, M3 mitigation)
python3 experiments/run_ablation.py

# Stage 4: publication figures + PROJECT_FINAL_REPORT.md, generated from the CSVs
python3 experiments/generate_plots_and_report.py
```

**Notes on the environment.** The project targets Python 3.10 with PyTorch,
PennyLane, and Qiskit/Aer. If the default interpreter lacks `torch`, point `python3`
at the interpreter that has it.

**Data.** `data/real_flows.csv` holds 5,000 real UNSW-NB15 flows (3,403 attack /
1,597 benign). `src/data_loader.py` strips the non-predictive columns
(`id`, `proto`, `service`, `state`, `attack_cat`) and retains **39** continuous
features; the scaler is fit on the train partition only.

**Dataset source.** The 5,000-flow sample `data/real_flows.csv` is committed to
the repository and is sufficient to reproduce all Phase 1–3 experiments.
The full UNSW-NB15 CSVs (`UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`)
are NOT committed; download them from the source below and place them in `data/` (for the full rerun put them in `datasets/raw/unsw_nb15/` instead and see `RUN_ON_MAC.md`). The original dataset is publicly available from the UNSW Canberra
Cyber research group at <https://research.unsw.edu.au/projects/unsw-nb15-dataset>.
CIC-IDS2017 data used for cross-dataset evaluation is available from the
Canadian Institute for Cybersecurity at
<https://www.unb.ca/cic/datasets/ids-2017.html>; a 5-class 5,000-flow aligned
sample is committed as `data/cic_aligned_5k.csv`.

**Checkpoints.** Only scalers and a manifest are committed in `models/checkpoints/`;
model weights are not. Retraining is required for `scripts/run_scaled_inference.py` and
the Phase 4 early-packet-proxy scripts. All other experiments retrain from scratch.

**Results at a glance (corrected protocol, 5 seeds, 5k sample, mean accuracy):** XGBoost 0.9325, Random Forest
0.9318, MLP 0.9284, Hybrid QNN 0.9269, one-threshold stump 0.9126. On the official UNSW train-to-test split:
XGBoost 0.854, Hybrid 0.818, stump 0.762. The quantum layer shows no benefit. Source: `SCIENTIFIC_STATUS.md`.
- **Ablation (legacy numbers, superseded):** the older 30-seed run found the full VQC and a bypassed control close in accuracy, and the corrected 30-seed run in the first environment found the full circuit slightly worse than bypassed and frozen controls (p = 0.015 and 0.007). A rerun on a second platform did not (p = 0.391 and 0.651), so the direction of this small difference is not stable. No equivalence claim is made; earlier TOST figures used an assumed margin and the old leaky protocol. See `SCIENTIFIC_STATUS.md`.
- **Fourier surrogate comparison (legacy, superseded):** the Random Fourier Feature and trainable Fourier controls are not parameter-matched to the VQC, so differences or similarities in them do not establish equivalence. Cross-dataset inputs lack verified field semantics (`data/ALIGNED_DATA_PROVENANCE.md`).
- **Unsupervised Zero-Day Detection (Phase 3 Negative Result):** Unsupervised anomaly detection on benign-trained autoencoders yields near-chance detection on novel zero-day attack families (CAE ROC-AUC $0.6939 \pm 0.0232$, QAE $0.6912 \pm 0.1042$, Hybrid Ensemble $0.7447 \pm 0.0775$, recall at operational $\tau_{95}$ of only $7\%$--$13\%$; Hybrid vs CAE $p = 0.2432$, non-significant). See `PROJECT_FINAL_REPORT.md` for complete disclosures.

**Key artifacts:**
- `results/metrics.csv` — aggregated benchmark, one row per model
- `results/ablation_results.csv` — 15 rows (3 variants x 5 seeds)
- `results/noise_results.csv` — 5 rows of 1024-shot Aer NISQ metrics
- `results/zeroday_summary.json` — Phase 3 unsupervised anomaly detection results
- `results/rff_surrogate_summary.json` — Classical Fourier surrogate vs VQC results
- `results/figures/` — latency, ablation, confusion matrix, noise, and zero-day figures
