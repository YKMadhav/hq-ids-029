# HQ-IDS-029 handoff (written 2026-11-27, paste into a new Claude session)

## 0. How to use this
Repo: https://github.com/YKMadhav/hq-ids-029 (public). **Work on branch `forensic-rerun-corrected` + PR #1
(`claude/forensic-additions` -> `forensic-rerun-corrected`). Do NOT treat `main` as current**: main is the old, leaky
protocol (last commit 13 Nov). A new session must `git fetch origin forensic-rerun-corrected claude/forensic-additions`.
Read first: `SCIENTIFIC_STATUS.md`, `results/qadv/FINDINGS.md`, `README.md` header, this file.
Owner's goal: find ANY area where the quantum layer genuinely helps. Honest result so far: none found. The owner wants
exploration of new directions, not a justification of the existing story. Be skeptical, tag confidence, do not flatter.
Owner style: challenge assumptions first, uncomfortable truth first, tag claims [Certain]/[Likely]/[Guessing].
Session limits: GitHub pushes work via git to new branches; branch DELETION and some GitHub writes are blocked by the
proxy; PR creation works via `gh api repos/YKMadhav/hq-ids-029/pulls` (GraphQL blocked). 2 CPU cores only.
Stale/hook noise: a stop hook repeatedly claims "15 unpushed commits" - it is wrong (checked with git ls-remote).

## 1. Project in one paragraph
Hybrid quantum-classical network IDS on UNSW-NB15 (5,000-flow sample `data/real_flows.csv`, 39 features, binary label).
Classical encoder -> 4 latent angles -> 4-qubit variational circuit (PennyLane/Qiskit, exact simulation) -> classifier.
Part of an Amaravati Quantum Valley / QAIC program (attached PDF was the team-lead portal manual; not project content).

## 2. History
- Months 1-3: built autonomously by Antigravity (owner suspected hallucination). Audit found a fabricated "Matched MLP"
  number (removed 12 Nov), a zero-day target leak (patched), unsourced citations (removed).
- `main` (last commit 13 Nov): old protocol, results NOT citable per its own SCIENTIFIC_STATUS.md.
- `forensic-rerun-corrected` (to 17 Nov, work done in another account/session): the real corrected rerun. Found
  571/5000 duplicate feature vectors -> 17% of test flows had a training twin; de-duplication added
  (`experiments/common.py::deduplicate_flows`); official UNSW train->test evaluation; threads pinned to 1
  (`src/determinism.py`, bit-reproducible); paper regenerated (`paper/paper.tex`, `scripts/generate_paper_numbers.py`,
  `results/PAPER_NUMBERS.json`); large quantum-advantage search in `qadv/`.

## 3. Authoritative results (corrected protocol; from SCIENTIFIC_STATUS.md / FINDINGS.md)
- Headline (5 seeds, ~886 test flows, 64.5% attack): flag-everything 0.6445; one-feature stump 0.9126; RF 0.9318;
  XGBoost 0.9325; MLP 0.9284; HybridQNN 0.9269. Quantum is 1.4 pts above ONE threshold on ONE feature (sttl/ct_state_ttl).
- 30-seed ablation: full 0.9247, quantum bypassed 0.9270, quantum frozen 0.9273 -> quantum layer slightly WORSE (p=0.015,
  uncorrected; split variance only). Old "TOST equivalence / quantum helps" claims are unsupported.
- Official UNSW test (80,717 flows): XGB 0.854, RF 0.836, MLP 0.825, Hybrid 0.818, stump 0.762; all models have 30-40% FPR.
- Zero-day (benign-only training) AE-based: AUC ~0.67-0.72, recall 6-14%. Weak.
- qadv search (exact simulation, 4-12 qubits): geometric difference gate shows no kernel-advantage room; quantum-kernel
  one-class SVM <= tuned RBF/Laplacian/kNN on UNSW, CIC-IDS2017 and CIC-PQC_OAV; few-shot quantum-kernel SVM below RBF-SVM;
  MPS Born machine weak (AUC 0.70-0.71); Grover signature search not competitive (resource model); PQ-TLS handshake
  size is a trivially classical separator. Every apparent early win vanished against a tuned classical control.

## 4. What this session added (all on `claude/forensic-additions`, PR #1)
1. `scripts/run_grouped_artifact_ablation.py` -> `results/grouped_artifact_results.csv` (80 rows; de-duplicated
   protocol, 1 thread). Random-split arm reproduces headline (RF .9318, XGB .9325, Hybrid .9269).
   - Dropping 8 ASSUMED testbed-artifact fields (sttl,dttl,swin,dwin,stcpb,dtcpb,ct_state_ttl,is_sm_ips_ports; list is my
     assumption) costs all models ~0.4-0.6 acc pts -> artifacts are not the main driver.
   - Leave-one-attack-family-out (1 seed/family): DoS, Recon, Generic ~0.99-1.0 recall for all models, Exploits 0.84-0.99,
     Fuzzers only 0.26-0.41 for EVERY model incl. VQC. VQC never better on any family.
2. `scripts/verify_aligned_data.py` + `data/aligned_data_manifest.json` + `data/ALIGNED_DATA_PROVENANCE.md`: all 12 fields of
   `unsw_aligned_5k.csv` / `cic_aligned_5k.csv` reproduced exactly from raw. UNSW aligned = real_flows (sinpkt/dinpkt /1000).
   CIC mapping: dur=FlowDuration/1e6; rate=(spkts+dpkts)/max(dur,1e-4); smean/dmean=Fwd/Bwd Packet Length Mean;
   sinpkt/dinpkt=Fwd/Bwd IAT Mean/1e6; swin/dwin=clip(Init_Win*255/65535,0,255). 581/5000 CIC labels ambiguous in raw.
   **Semantic mismatch (kept `field_semantics_verified=false`, RFF benchmark stays blocked)**: UNSW rate=(pkts-1)/dur vs CIC
   pkts/dur; UNSW swin only {0,172,255} vs CIC continuous; IAT definitions differ; CIC class order mirrors UNSW (3403/1597).
   Owner decision: do NOT accept the mismatch; treat cross-dataset as exploratory; do not flip the flag to bypass the guard.
3. Environment recipe that works: `uv venv --python 3.11`; install pinned `requirements.txt` in two steps (light deps, then
   torch/pennylane/qiskit in background - one big install times out); `pytest` ran 19 tests on old tree.
4. Mistakes to avoid: an old-protocol rerun I did earlier (results on a now-stale branch `claude/audit-followup-2026-11-27`,
   undeletable by the session; owner should delete it) is WRONG protocol; ignore it. The earlier "VQC collapses on unseen
   Generic attacks" finding was a leaky-protocol artifact. Earlier README claim "formally proves" lives in
   EXECUTION_LOG.md not README.
5. Not done: Phase 4 early-packet proxy rerun (SequentialQNN training >25 min on 2 cores - run on a bigger machine);
   temporal split (UNSW has no timestamps); regenerating manuscripts; manuscript-number tests expectedly fail on old branch.

## 5. Recommended next directions (ordered; goal = find where quantum could genuinely help)
Principle: classical flow features + <=12 simulated qubits has been exhausted. Next, change the SETTING, not tune the circuit.
A. Quantum-native data (highest value). Network-derived data with real quantum structure: e.g. QKD/quantum-network
   telemetry, quantum-channel tomography/noise-fingerprint anomaly detection, PQC handshake/side-channel traces (timing,
   power), quantum-random-number-generator health tests. Quantum models can plausibly win where the DATA is quantum.
   Need a dataset or a physically-motivated simulator (Qiskit Aer noise models) - define the task first.
B. Constrained-resource regimes where small models matter: parameter/FLOP-matched comparisons at very small budgets
   (e.g. <=50 parameters, edge/line-rate), measuring accuracy per parameter and latency, with matched classical controls.
   Honest test of "quantum as compact model class". Use the parameter-matched Fourier/RFF controls (needs item 3 resolved).
C. Combinatorial/optimization sub-tasks of an IDPS (not classification): rule/feature-subset selection, alert correlation,
   signature-set cover as QUBO; compare QAOA/annealing-style (simulated) against strong classical solvers (CP-SAT, SA,
   tabu) on instance families with equal wall-clock. Expect classical to win at small n; look at scaling trends only.
D. Fix the evaluation before inventing models: temporal split on CIC-IDS2017 (day-wise) or CSE-CIC-IDS2018 (sampler exists:
   `qadv` CIC-2018 sampler/drift experiment on branch), grouped CV with multiple seeds per held-out family for Fuzzers
   (all models ~0.3 recall: hardest, most informative failure). Report FPR@95%TPR, not accuracy.
E. Quantum reservoir / data re-uploading with higher expressivity tested for Fuzzers specifically; dequantization check
   (does a Random-Fourier-Features model with matched frequency spectrum reproduce it?) before claiming anything.
F. Noise as a feature: test whether hardware noise (shot noise, readout error) acts as regularisation on tiny datasets;
   run few-shot (k<=20) on real IBM hardware only after a simulated noisy result looks different from classical.
G. If nothing wins: write the rigorous negative-result/benchmark paper (already supported by data): 4-qubit VQC IDS is
   no better than a bypass, a frozen random circuit, or a one-threshold stump after leakage removal.
Direction C status (2026-11-28): DONE at n<=18, no benefit; see results/qadv/FINDINGS.md (QUBO section). Owner has no non-packet data, so A is blocked; remaining sensible options are B (parameter-matched small models), D (temporal/Fuzzers evaluation), or G (negative-result paper).
Direction D status (2026-11-28): Fuzzers diagnostic DONE (see FINDINGS); day-wise temporal split BLOCKED: needs the owner to upload CIC-IDS2017 per-day CSVs (Monday..Friday) - no network here and the available 56k file has no day/timestamp. Then adapt qadv/item5_drift.py (written for CIC-2018 columns day,Timestamp,Label).
Direction D status update (2026-11-28): day-wise temporal split DONE on owner-made private CIC-IDS2017 sample (not in repo; recreate with scripts/make_cic2017_sample.py). Result: benign drift real; quantum-kernel one-class SVM competitive, no robust advantage (Thursday edge vanished after extending classical grid). Open: re-test benign-false-alarm-rate edge against an extended classical grid; supervised temporal split; CSE-CIC-IDS2018.
Direction D final (2026-11-28): the benign false-alarm-rate lead was tested against an extended classical grid at equal detection and REFUTED (see FINDINGS). Four ways of testing the quantum kernel on classical flow features now agree: competitive, never better. Recommended next: write the negative-result paper (all evidence is in results/qadv/FINDINGS.md and SCIENTIFIC_STATUS.md), or change setting entirely (needs quantum-native data).
Immediate concrete steps for the next agent: (1) merge/review PR #1; (2) decide A vs B vs C with the owner (ask which data
or resources exist); (3) pick one, write the task + classical controls + success criterion BEFORE running; (4) pin threads,
dedup, 5+ seeds, bootstrap CIs, tune classical controls as hard as the quantum model; (5) log in EXECUTION_LOG.md and
update SCIENTIFIC_STATUS.md; push to a new `claude/...` branch and open a PR.

## 6. Open decisions for the owner
- Which direction (A/B/C) and what data/hardware access exists (IBM account? QKD/PQC traces? bigger CPU?).
- Delete stale branch `claude/audit-followup-2026-11-27` (session cannot).
- Whether to regenerate manuscripts and fix README on the forensic branch, and whether to keep the cross-dataset section.
- Confirm/edit the testbed-artifact feature list.

---
## Update 2026-11-30: four further directions executed (all negative; pre-registered where stated)
Branch `claude/forensic-additions` (PR #1). Details and numbers: `results/qadv/FINDINGS.md`; paper paragraph "Accuracy per parameter, quantum-link telemetry, and a supervised temporal split".
1. **Accuracy per parameter** (`qadv/PARAM_BUDGET_PREREGISTRATION.md`, `param_budget.py`, `analyze_param_budget.py`): VQC beat the best classical model at 2/6 budgets (37, 69 params) but lost at 133 and 197; the pre-registered criterion (>= 3/6) failed. POST HOC (`param_budget_tuned.py`): a wider classical grid removed both wins (0/6). Do not cite the 2/6 without that control.
2. **QKD telemetry simulation** (`qadv/QKD_PREREGISTRATION.md`, `qkd_sim.py`, `qkd_eval.py`, `analyze_qkd.py`): classical aggregates only, not quantum states; quantum slightly below tuned RBF in-distribution, tied on zero-day. Raw quantum-state (tomography-level) data remains UNTESTED and is the only route left with a theoretical case for advantage; it needs a physics-grounded simulator written to a pre-registered spec (beware circularity).
3. **Supervised temporal split on CIC-IDS2017** (`qadv/item6_cic2017_supervised_temporal.py`, `analyze_item6.py`; private data at /home/claude/private, not in repo): quantum-kernel SVM tied with tuned RBF on all 3 days; logistic regression best on Thursday (0.95) and below chance on Wednesday. CSE-CIC-IDS2018 NOT run (no data; `scripts/make_cic2018_sample.py` exists for the user).
4. **Phase 4 checkpoints regenerated** (`scripts/save_phase4_checkpoints.py` took < 40 min on 2 cores, not the feared hours): scaled inference reproduces the committed numbers (0.7858 vs 0.7857); all models sit on the exact-lookup ceiling (99.8% of test vectors seen in training). `.pt` files are git-ignored.
Housekeeping done: README overclaims removed; paper is 6 pages in the fallback article layout (real IEEEtran still untested); `qadv/common.py` no longer hard-codes /home/claude/hq-ids-029 (data must be copied into `data/`, git-ignored).
Still open: DOI check of 11 from-memory references; real IEEEtran build; author names; user must delete branch `claude/audit-followup-2026-11-27` (proxy blocks it); optional CSE-CIC-IDS2018; the quantum-state-data route above.

## Update 2026-12-01: quantum-state input (direction "raw quantum data")
Done in simulation, pre-registered (`qadv/qstate/PREREGISTRATION.md`): exact Helstrom (all quantum measurements) vs best classical single-copy bound for N = 2-4 copies. Gaps 0.0001-0.0013 (< 0.005 bar); shallow trained VQCs are worse than "measure X on every copy". Post hoc: gap reaches 0.0055 only at N = 8 copies. Hardware script + user guide exist (`hw_run.py`, `HARDWARE_GUIDE.md`) but the pre-registered gate says a hardware run cannot show advantage; it is only a pipeline demo. If the user uploads `qstate_result_ibm_*.json`, compare `vqc` vs `classical` CIs and the ideal values in the file. Adaptive single-copy strategies were tested (no gain, N<=6). Untested: other priors (sensitivity sweep), N >= 8 circuits, entangled (E91) formulations.
Sweep + confirmation (post hoc): large fixed-strategy gaps for large-angle rotation attacks (up to 0.037 at N=4) mostly vanish against fully adaptive fine-axis classical strategies (gap 0.0003-0.0044 for 32 axes, N=2-4); trained VQC = adaptive classical. See FINDINGS.md.
Env note: do NOT pip-install qiskit-ibm-runtime into /tmp/claude-0/venv311 (it upgrades numpy/qiskit and breaks pandas 2.0.3); a separate venv /tmp/hwvenv was used for it.

## Update 2026-12-01 (end of quantum-state line)
Final checks done (see FINDINGS "Final checks on quantum-state input"). Summary: S* advantage was an artifact of weak classical strategies; for noisier rotate-attack priors an exact gap persists against adaptive 32-axis classical; a PRE-REGISTERED HELD-OUT setting confirms advantage (VQC L=6/8 beats adaptive classical by 0.0087 at N=3, 0.0131 at N=4); noisy-device simulation (FakeSherbrooke) erases it (0.2796 vs 0.2542). Paper has a new paragraph "Quantum-state input". `hw_run.py` supports keys H3_L6 / H4_L8 (held-out prior) in addition to N2_L2 / N3_L4; a real-device run would almost surely show no advantage at these depths. Project is at a stopping point; optional extras: error-mitigated/hardware run, other attack families, DOI check of references, IEEEtran build.
