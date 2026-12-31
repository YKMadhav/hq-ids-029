# Independent audit of `paper/paper.tex`

- **Audited head:** `2d4d93e46081527506ef51d1eebd308e90ab66ed`.
- **`main` moved during the audit** to `f6dce02` (5 commits). Line numbers and status below refer to `f6dce02`, which is this branch's base. Only this `audit/` folder is added; nothing on `main` was changed.
- **RAN** = executed during this audit. **READ** = inspected only.

## Verdict
The headline negative result (no evidence that the circuit helps) holds. The paper is not ready as written: the test set is described as de-duplicated when 28.7% of it repeats another test row, and two results sentences are contradicted by the paper's own result files.

## What was run
| Check | Result | What it does not show |
|---|---|---|
| `generate_paper_numbers.py` and `generate_uc029_tables.py`, pinned packages (both heads) | 507 macros and tables byte-identical | That result files are right |
| `pytest` (both heads) | 110 passed, 1 skipped (raw CTU-13 capture absent) | Paper claims |
| `reproduction/verify_reproduction.py` (both heads) | exit 0, 87 files identical, 2 hardware JSON skipped | On a clean clone it compares committed files with themselves |
| Primary protocol retrained, 5 seeds | XGBoost 86.35 and RF 85.54 match the paper exactly; neural models differ from the paper's values (platform dependence, which the paper reports) | Other platforms |
| Within-source novelty arm, NetFlow v3 samples | Leak confirmed (fixed on `main` since) | |
| Recomputations from committed CSV/JSON | See findings | |

## A. Changes a paper number or claim

### A1. The primary test set still contains its own duplicates (RAN)
- **Where:** `paper.tex:31` ("With duplicates removed"), `:74` ("Exact feature-vector duplicates are collapsed"), `:383` ("After removing duplicate-induced leakage", "with duplicates removed"). `scripts/run_official_heldout_eval.py:81` de-duplicates the test set only under `--dedup-test`, which the primary protocol does not use.
- **Evidence:** of 73,791 test flows, 21,147 repeat an earlier test row (28.7%); 26,645 share a vector (36%); 91.2% of the repeats are attacks. Removing them leaves 52,644 flows and lowers accuracy:

| Model | Seeds | Acc. full | Acc. dedup | Bal. acc. full / dedup | AUC full / dedup | FPR full / dedup |
|---|---|---|---|---|---|---|
| Majority | 5 | 48.15 | 63.94 | 50.00 / 50.00 | 0.5000 / 0.5000 | 0.0 / 0.0 |
| Stump | 5 | 74.88 | 68.01 | 73.92 / 74.98 | 0.7392 / 0.7498 | 52.1 / 50.0 |
| RandomForest | 5 | 85.54 | 81.17 | 85.03 / 84.86 | 0.9774 / 0.9632 | 28.7 / 28.4 |
| XGBoost | 5 | 86.35 | 82.43 | 85.88 / 85.66 | 0.9810 / 0.9678 | 26.6 / 25.9 |
| ClassicalMLP | 5 | 84.76 | 80.44 | 84.24 / 84.04 | 0.9693 / 0.9534 | 29.8 / 28.9 |
| HybridQNN | 5 | 83.39 | 78.56 | 82.78 / 82.87 | 0.9696 / 0.9550 | 33.5 / 32.6 |
| QNN_Bypassed | 5 | 84.53 | 80.21 | 83.98 / 84.08 | 0.9711 / 0.9555 | 30.9 / 29.8 |
| QNN_Frozen | 5 | 85.60 | 81.63 | 85.11 / 84.97 | 0.9684 / 0.9547 | 28.1 / 27.0 |

- **What moves and what does not:** accuracy falls about 4-7 points and AUC about 0.013-0.016 for the learned models, but balanced accuracy and FPR barely change. Much of the accuracy drop is the attack share falling (51.9% to 36.1%). The order of the six learned models by accuracy is the same in both columns, so the negative result survives.
- This is test-set weighting, not train/test leakage (train/test overlap is correctly zero). It is not disclosed anywhere in the paper; only the script docstring says so.
- **Reproduce:** `python audit/scripts/duplicates.py <data_dir>`; apply `audit/scripts/dedup_scoring.patch`, run with `--train-source official --max-train 30000`; `python audit/scripts/summarise_dedup.py`. Raw lines are in `audit/dedup_rerun_log.txt`.
- **Fix:** report both columns, or say plainly "train/test overlap removed; repeats within the test set are kept (28.7% of test rows)".

### A2. "Stacking does not exceed gradient boosting" is false (RAN)
- **Where:** `paper.tex:196`; `paper/tab_xextra.tex`.
- **Evidence:** official-split accuracy is stacking 83.85 (`classical/directions/extra.csv`) against XGBoost 82.66 default / 82.19 tuned and HistGB 82.69 / 82.54 (`classical/tuning/tuned_vs_default.csv`). `tab_xextra` also prints `nan` in "Acc. official" for five rows.
- **Fix:** say stacking is about 1.2 points higher on the official split (one seed); fill or drop the `nan` cells.

### A3. "The hybrid is not better than the classical models on any family" is false (RAN)
- **Where:** `paper.tex:145`; `results/grouped_artifact_results.csv`.
- **Evidence:** Fuzzers recall, all fields: hybrid .364, RF .320, XGBoost .284 (matched MLP .414). Testbed fields removed: hybrid .360 against .311, .303, .264. Exploits: hybrid .919 against matched MLP .844. One seed per family.
- **Fix:** "the hybrid is not consistently better; with one seed per family the differences are not interpretable".

## B. Weakens a claim

### B1. Matched-layer comparison depends on the inferential unit (RAN)
`paper.tex:323`, `tab_scgap`. Over 3 seeds, full minus 12-parameter classical includes zero. Over the 16 family-target pairs it is +0.0087 [+0.0025, +0.0149] (8 epochs) and +0.0044 [+0.0018, +0.0069] (20 epochs), positive on 13 of 16. Pairs share targets and training sources, so neither interval is clean. `python audit/scripts/intervals.py` (from the repo root). **Fix:** report both and state the unit.

### B2. "At most +0.0095, the largest mean on any platform" (RAN)
`paper.tex:323`. The 50-shot arm of `benchmark/results/v3_novelty.csv` gives full minus classical = +0.0182 (seeds .042, .006, .006). **Fix:** limit the sentence to the matched-control table, or quote this arm too.

### B3. Seed intervals treat re-splits as independent (RAN)
`paper.tex` section "Ablation and matched controls" (`tab_qabl`, `tab_qctrl`). With the Nadeau-Bengio correction most full-minus-control intervals include zero; exceptions are UNSW NetFlow full-bypass and CIC18 full-classical. **Fix:** use corrected intervals or label these as split variability only.

### B4. Quantum-state noise comparison is not like for like (RAN for the numbers, READ for the code)
`paper.tex:182`, `:383`. Noisy circuit error .280 is compared with the noise-free adaptive classical .254. Under the same noise model the circuit beats the fixed classical measurement (.280 against .340). Noisy adaptive was never simulated, so "does not survive a noise model" is not established either way. The model is FakeSherbrooke; `ibm_sherbrooke` has been [retired](https://quantum.cloud.ibm.com/docs/guides/retired-qpus), so "current IBM processor" is wrong. **Fix:** simulate noisy adaptive, or state exactly what was compared; name the backend.

### B5. "Zero-shot" leave-one-source-out uses target labels (READ)
`paper.tex:248`, `tab_scloso`, `benchmark/run_invariant3.py`. The benign-referenced variants normalise with 300 *labelled* benign target flows. The reported best (0.630) is one of them, chosen after seeing test AUC, and is only 0.012 above raw features (sd 0.04-0.05). **Fix:** mark these variants as using benign target labels.

### B6. Drift result comes from a synthetic mixing sweep the paper does not mention (READ code, RAN values)
`paper.tex:234`, `classical/netflow_directions.py` stage `drift`. Test sets are source flows mixed with a controlled 0-100% of target flows. Within a pair, Spearman is -1.0 for KS **and +1.0 for mean confidence**, so "confidence is a weaker signal" holds only for the pooled figure. **Fix:** describe the sweep and report within-pair values.

### B7. The verifier covers less than it appears to (RAN)
`reproduction/verify_reproduction.py:21`. 65 of the 107 files read by the generator are outside `ROOTS` (original-pipeline `results/*`, `results/qadv/*`, data files, rerun JSON, zips). CTU-13, uc029, qadv and quantum-native stages are not in `run_all.py`. **Fix:** say which tables the rebuilt pipeline regenerates; add the other roots.

### B8. Numbers typed by hand (READ)
`scripts/generate_paper_numbers.py:5` says nothing is typed, but `:528-531` (CTU target and gate) and `:634` (`qrFrames`, `qrWindows`) are literals, and `tab:repro` is typed into `paper.tex`. `rr*` values come from a hand-filled JSON (disclosed). **Fix:** derive them or say so.

### B9. Causal and general statements beyond the evidence (READ)
- `:354` "duplicates inflate scores": the paper shows no with/without comparison. A1's table supports it for accuracy and AUC, not for balanced accuracy.
- `:348` XGBoost "commits more strongly to source-specific shortcuts": untested.
- `:133` "no kernel advantage is possible": `sec:theory` says unlikely. Use "none is indicated on these samples".
- `:383` "The only advantage we found is on quantum-state input": the QKD T2 VQC lead (+0.112 [+0.056, +0.168]) is a second lead the paper itself dismisses. Say "the only one meeting a pre-registered criterion".

### B10. Five-field "capped by lookup" (RAN)
`paper.tex:31`, `:114`, `:383`. The train-fitted lookup (78.64) is not an upper bound. The best per-vector decision on the 82,332 official test flows, which needs test labels, is 79.72. The substance (about one point of headroom) holds. **Fix:** quote the ceiling.

## C. Cosmetic
- `:31` "four further datasets": CSE-CIC-IDS2018 already appears earlier.
- `:240` "raw files are mostly repetition": CSE-CIC-IDS2018 keeps 72%, and ToN-IoT's removals include 13.2M label-conflict rows.
- Handshake "maximum standard deviation 0 bytes" holds for client-to-server only (server-to-client 1.0).
- `:135` CIC-IDS2017 kernel figures differ from `tab_qzd` (bandwidth choice); state the selection rule.

## D. Found and already fixed on `main` since `2d4d93e`
- **Within-source novelty test rows in training** (`benchmark/run_novelty3.py`): 1,345 to 4,261 benign test rows per pair. Effect negligible (0.874 to 0.873 in my rerun; paper 0.869 to 0.868). Fixed in `2d3b562`.
- **Active-labelling diversity selection returned `idx[:k]` on large pools** (`classical/netflow_directions.py`). Fixed in `c1e3791`. **This audit missed it**, so treat its coverage of the classical code as incomplete.

## References and licences
- Reference checker (Crossref / Semantic Scholar): no retractions. Entries it flagged are arXiv preprints or proceedings it matches poorly; this is not proof either way, and I did not open each one. It confirmed existence by title, not that each source supports its sentence.
- arXiv 2601.02237 opened: authors, UNSW-NB15 and the 160/40 subset match the paper's description.
- CTU-13 CC BY 2.0: [publisher page](https://www.stratosphereips.org/datasets-overview) agrees.
- UQ NetFlow: the [record](https://researchdata.edu.au/nf-unsw-nb15-v3/3485172) lists licence "Other" with UQ terms. I did not read those terms. NetFlow samples are not committed as files.
- `data/real_flows.csv` and the two `*_aligned_5k.csv` files are dataset derivatives committed to the repository. `DATA_LICENCES.md` excludes them from MIT, but I did **not** confirm that the publishers permit redistribution. Check this before submission.

## Reproducing this audit
Run the scripts from the repo root with the pinned environment. `duplicates.py <dir>` needs `test.csv`, `p1.csv`, `p2.csv` (official UNSW-NB15 testing and the two training parts). `within_source_overlap.py <dir>` needs `<dir>/nf3/` with the four v3 samples, and describes the code before the fix in `2d3b562`. `recompute_claims.py` and `intervals.py` need only committed files. No dataset is added by this branch.

## Not checked
- Raw NetFlow, CIC-IDS, ToN-IoT, CTU-13, QKD and CIC-PQC files: deduplication counts and samplers were not re-derived.
- IBM hardware outputs.
- Full retraining of anything except the primary protocol and the within-source arm.
- Most of `uc029/`, CTU-13, quantum-kernel, noise, QUBO and multiclass code was read partly or not at all.
- The other audit branches and earlier audit reports were deliberately not used.
- `paper.pdf` was not compared with the source.
