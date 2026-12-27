# Verification of the two Gemini reports

Checked 2026-12-27. "Read" means the page was opened in this audit. Anything not opened is marked Not checked; it is not thereby wrong.

| Claim | Verdict | Note |
|---|---|---|
| arXiv 2610.09717: tuned fidelity kernel AUC 0.840 vs one-class SVM 0.765 on 777 aggregated pairs, simulation | **Partially verified** | Read. Numbers match. Omitted: geometric difference 4.3 is below that paper's own threshold sqrt(N)=14.1; 200 training flows; no seeds reported; only one classical baseline; no FPR; on hardware AUC 0.532 (fidelity), 0.612 (projected), on a different evaluation set |
| Hohenfeld, Beuerle, Mounzer (arXiv 2505.03911): explainable anomaly detection with MPS and tree tensor networks | **Verified** | Read abstract. Its code repository evaluates satellite, spambase and ECG5000, not network intrusion data. It extends earlier MPS work on discrete cyber-security data, so "MPS for security" is not new |
| Extend that line on CTU-13 and NetFlow v3 | **Partially verified** as a gap | This repository already tested a binned MPS twice and it lost. Only continuous-input MPS/TTN is untested here. No prior-work search has ruled out others |
| IoT-PRISM (arXiv 2612.10484), rebuilt CICIoT2023 with corrected labels | **Partially verified** | Read abstract: preprint of 2026-12-08; labels are rule-derived. Release files and licence not checked |
| CTU-13: 13 scenarios, labelled botnet/C&C/normal/background | **Verified** | Read. Full tar 1.9 GB; full pcap with normal traffic is not published; licence not stated on the page |
| "Only CTU-13 records real infections in an operational network" (arXiv 2611.20812) | **Not checked** | Page could not be opened and search did not return it. Do not quote it |
| MAWILab labels come from combining detectors, not ground truth | **Partially verified** | Search result titles agree (Fontugne et al., "Combining diverse anomaly detectors..."); documentation page not opened |
| BETH: host telemetry, Isolation Forest AUROC 0.850 | **Not checked** | The modality warning (host events, not flows) is consistent with the dataset's description; figures not confirmed |
| NF-BoT-IoT-v3 is over 99% attacks | **Partially verified** | 16.88M of 16.99M is 99.3%; counts themselves not re-checked at source |
| NetFlow v3 is "already local" | **Partially verified** | Samples only in this clone |
| Repository has geometric-difference, MPS, few-shot, zero-day, CIC-2017, QKD scripts | **Verified** | Listed in `qadv/` |
| `data/real_traces` holds a classical post-quantum TLS handshake, not quantum-channel telemetry | **Not applicable** to this plan | Not re-inspected |
| Engelen 2021 and Lanvin 2023 label errors; Dhaou 2026 Edge-IIoTset shortcut; UGRansome composition; QAEF audit; 91-study survey; MDPI Computers 15(11):858; arXiv 2611.32314; Preprints.org 202610.2472 | **Not checked** | Verify each before citing |
| "Quantum detectors shine on quantum data" as a route to advantage for UC-029 | **Not applicable** | UC-029 is about network traffic; QKD telemetry is a different problem, and the repository's QKD data is simulated or injected |

Format problem: the research report begins with the model's own working notes. Do not forward it as is.
