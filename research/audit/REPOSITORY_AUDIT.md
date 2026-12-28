# Repository audit (2026-12-27)

Audited commits: `main` 67d0932, `uc029-rare-novel` bf75eb6. Branch of this audit: `uc029-audit`. `main` not changed.

## Commands run on bf75eb6
| Command | Exit | Result |
|---|---|---|
| `python3 reproduction/verify_reproduction.py` | 0 | REPRODUCED: 56 result files identical to HEAD, 494/494 paper macros, 44/44 tables |
| `python3 -m pytest -q` | 0 | 20 passed |
| `git status --short` | 0 | clean |

Limit: the verifier compares files on disk with the committed ones and the macros built from them. It does **not** rerun experiments. No experiment was rerun in this audit. IBM hardware outputs are skipped as not regenerable.

## Claims in the repository
| Claim | Evidence | Status |
|---|---|---|
| XGBoost beats the hybrid on UNSW | `paper/generated_numbers.tex`: accuracy 86.35 vs 84.11, AUC 0.981 vs 0.970 | Saved, consistent with macros |
| Trained circuit not needed | paper Table abl: bypassed and frozen circuits are not worse | Saved; five seeds, p uncorrected |
| Geometric difference leaves no room for kernel advantage | `results/qadv/FINDINGS.md` item 1: g 2.6-4.6, sqrt(N) 24.5, 600 flows, up to 12 qubits | Saved; holds for that representation only |
| MPS is not useful for zero-day | FINDINGS items 2 and 4: AUC 0.714 best after 16 configurations vs kNN 0.881; `uc029/RESULTS.md` recall 19.5% at 1% FPR | Saved; binned inputs only |
| False-alarm rates are too high for a SOC | paper: learned models 26.6-31.6% at the default threshold; UC-029 precision 2-4% at 0.1% prevalence | Saved |

## Data present in the cloud clone
UNSW-NB15 official partitions, a CIC-IDS2017 sample, four NetFlow v3 *samples*. Not present: CTU-13, MAWI/MAWILab, BETH, IoT-PRISM. Full NetFlow v3 files, if held, are on the author's machine and were not checked.

## Research gaps
| Requirement | Existing | Evidence | Missing |
|---|---|---|---|
| Rare, unseen attacks | family holdout, benign-only training | `uc029/` | malware families; time-ordered split |
| Low false alarms | recall at 1% and 0.1% FPR, precision at two prevalences; paired intervals for quantum vs others in `uc029/results/quantum_vs_others.csv` | `uc029/RESULTS.md` | FPR at 95% recall in the UC-029 run; false alerts per million in the table; intervals shown in RESULTS.md and for the wider-grid run |
| Evolving traffic | CIC-IDS2017 day-wise drift | FINDINGS, item5 scripts | drift in the UC-029 run |
| Early detection | none | - | detection delay per scenario |
| Quantum detectors | 8-qubit fidelity kernel, noiseless | `uc029/run.py` | projected kernels; hardware (not advised yet) |
| Quantum-inspired | binned MPS Born machine | qadv, uc029 | continuous-input MPS/TTN |
| Massive traffic | single-thread flows/s | `uc029/RESULTS.md` | end-to-end feature extraction cost |
