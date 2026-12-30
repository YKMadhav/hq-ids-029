# Independent audit of `paper/paper.tex`

**Repository:** `YKMadhav/hq-ids-029`<br>
**Audited branch and HEAD:** `main`, `2d4d93e46081527506ef51d1eebd308e90ab66ed`<br>
**Audit scope:** manuscript results, generating scripts and committed artifacts, experiment methods, reproduction checks, claims, references, and dataset provenance/licensing. No earlier audit report was used as evidence.

## Findings, ordered by severity

### 1. Material result inputs are not independently reproducible

**Files:** `paper/paper.tex:167`; `scripts/generate_paper_numbers.py:633`; `qadv/QKD_REAL_PREREGISTRATION.md:4`.

The paper reports 184,850 QKD frames and 3,697 windows, but the generator assigns both numbers as literals rather than deriving them from the trace or a committed result artifact. The preregistration identifies the source repository, commit, file hash, and these counts, but the raw trace is not in the repository and its source repository has no license file. Thus the provenance declaration is specific, but the counts and trace contents cannot be recomputed from the audited checkout. This is a traceability limitation, not evidence that either count is wrong.

**Reproduce/check:** inspect the two literals at `scripts/generate_paper_numbers.py:633` and compare with the preregistration; the trace needed to count frames and block IDs is absent.<br>
**Impact/fix:** this qualifies the abstract's “regenerates every number ... from the released result files” claim at `paper/paper.tex:31`. Where terms permit, publish the input or an independently checkable, licensed extract and compute the counts from it; otherwise label these counts as source-reported and retain the source hash and explicit non-reproducibility caveat.

### 2. The independent-rerun table's stage breakdown has no committed machine-readable source

**Files:** `paper/paper.tex:386-400`; `reproduction/rerun_comparison.json:1-3,56-57`; `scripts/generate_paper_numbers.py:647-674`.

The reproducibility prose says the rerun figures and table come from `rerun_comparison.json`, which was filled by hand. That JSON records aggregate number counts (379 total, 126 rerun, 11 hardware), but not the stage-level cells in the table (49/36/3/10, 54/28/4/22, and 23/11/3/9) or its 75/10/41 aggregate outcome split. The generator reads selected JSON values into macros but does not derive those table rows from a committed comparison dataset. The manuscript's stated independent rerun therefore does not let a reader recompute that breakdown from the checked-in JSON.

**Reproduce/check:** compare the table rows at `paper/paper.tex:396-400` with all fields in `reproduction/rerun_comparison.json`; no corresponding per-stage/status fields are present.<br>
**Suggested fix:** commit the comparison records or a summary JSON containing each table cell, and generate the table from that data.

### 3. Temporal-split CV preprocesses before its folds and uses unequal search grids

**File:** `qadv/item6_cic2017_supervised_temporal.py:18,37-44`.

The scaler, PCA, and second scaler are fitted once on all rolling-origin training rows before `GridSearchCV`/the manual kernel CV divides those rows into folds. The held-out test day is not used for fitting, but each validation fold influences preprocessing used to choose hyperparameters, so the CV scores are not fold-isolated. The RBF search starts with 7 gamma values × 3 C values (21 settings), and may expand at an edge; the quantum search uses 5 bandwidths × 3 C values (15 settings). This is not an equal-size search despite the script's description, and can affect the tuned comparison reported for the temporal study.

**Reproduce/check:** inspect the preprocessing at line 37, the `GridSearchCV` at lines 42-44, and the `GAM`, `CS`, and `BW` grids at line 18.<br>
**Suggested fix:** fit preprocessing independently inside each CV fold and predeclare equal search budgets (or report the unequal budgets and compare on a separate validation protocol). The outer test day should remain untouched.

### 4. Per-family and per-day sample caps/support are incompletely reported

**Files:** `qadv/item4_zeroday.py:13,52-54`; `qadv/item3_fewshot.py:15,22-27`; `qadv/item5_cic2017_days.py:20,29-34`; `paper/paper.tex:31-32,365,354-355,385`.

The zero-day code caps each attack family at 2,000 evaluation rows; committed `results/qadv/item4_zeroday.csv` rows show 2,000 for several families but only 127 Worms rows. The few-shot code limits benign test rows to 1,500 and uses the available held-out attack rows; its committed Worms rows contain 27 attack examples. The day-wise CIC study samples up to 5,000 benign rows on Monday and 3,000 on other days, and at most 1,500 attack rows per day. The manuscript discloses that the CIC sample is subsampled and benign flows are capped per file, but does not give these per-family/day caps or the resulting supports for these results. The underlying full UNSW and private CIC inputs are unavailable here, so the number of excluded rows cannot be determined.

**Reproduce/check:** compare the caps in the cited code with `results/qadv/item4_zeroday.csv` (e.g. rows 4 and 10), `results/qadv/item3_fewshot.csv` (Worms rows 162-181), and the sample-selection logic in `item5_cic2017_days.py`.<br>
**Suggested fix:** report the cap and actual post-cap support with each affected result, identify the uncapped population where known, and include a sensitivity analysis or state explicitly that the result is cap-dependent.

### 5. The novelty conclusion is stronger than its reported test

**File:** `paper/paper.tex:246`.

The text says the result “shows no contribution of novelty” while reporting a non-significant Wilcoxon test, then acknowledges that the test cannot exclude a small effect. Failure to reject a difference does not establish no contribution.

**Reproduce/check:** compare the “shows no contribution” wording with the immediately following non-significance caveat in the same paragraph.<br>
**Suggested fix:** change this to “we did not detect evidence of a novelty contribution,” and report an interval or an explicit detectable-effect limitation if available.

### 6. CIC-PQC_OAV provenance is named but not properly referenced, and its reuse terms remain unclear

**Files:** `paper/paper.tex:386`; bibliography entries at `paper/paper.tex:427-463`.

The paper says CIC-PQC_OAV results use data that are not released, but the bibliography has no dataset citation and the manuscript does not identify the dataset's license or reuse terms. The official [UNB CIC-PQC_OAV page](https://www.unb.ca/cic/datasets/pqc-oav-dataset-2025.html) describes a synthetic testbed, instructs researchers to cite an associated paper, and provides a download link; I found no explicit dataset license on that page. I could not verify the local experiment inputs because they are absent.

**Reproduce/check:** search the bibliography and manuscript for `CIC-PQC_OAV`; it appears in the reproducibility sentence but not as a citation key. Compare with the official UNB page's citation and download guidance.<br>
**Suggested fix:** add the dataset/source citation and state the verified reuse terms, or clearly say that the terms could not be established and the data/results cannot be independently reproduced.

### 7. UQ NetFlow-v3 bibliography entries have author-order and name-spelling errors

**File:** `paper/paper.tex:455-458`.

The four dataset entries list authors in an order that differs from the associated paper and spell `Seyedehfaezeh Hosseininoorbin` as `Sayedehfaezeh Hoseininoorbin`; the BoT-IoT entry also places Moustafa and Nour in the reverse order. The DOI records resolve in DataCite, and the associated arXiv record (2503.04404) gives the full paper author list and spelling.

**Reproduce/check:** compare the four bibliography lines with the [associated arXiv record](https://arxiv.org/abs/2503.04404) and the corresponding DataCite records.<br>
**Suggested fix:** correct the author names/order, and distinguish the dataset record's DataCite creator metadata from the associated paper citation if the records are intentionally cited as datasets.

## Results and claims that matched, and verified provenance

- The generated result macros and tables were traced to their scripts and committed source artifacts. The tested reconstruction check found 507 macros and 48 tables identical to their committed versions; the traceability exceptions are the hard-coded QKD counts and the hand-entered rerun-table breakdown described above.
- The core official-split preprocessing and validation selection use training/validation data rather than official test labels. The paper also discloses exploratory exposure to the official test set, transductive target normalization in few-label stages, and residual NetFlow-v2 duplicates.
- The CTU-13 Creative Commons Attribution 2.0 statement is supported by the current [Stratosphere dataset page](https://www.stratosphereips.org/datasets-overview), which explicitly names CC-BY 2.0. This verifies the stated license, not that the locally staged archive came from that publisher: `data/ctu13_archive_manifest.json:12` says transfer provenance was not observed.
- IoT-23's Zenodo DOI resolves in DataCite and identifies CC-BY 4.0. The UQ dataset DOI records resolve and include UQ usage terms; “public” in the manuscript should not be read as an unrestricted open license.
- All 40 citation keys used in the paper have corresponding bibliography entries. I verified the eight arXiv identifiers through arXiv metadata, the dataset DOI records through DataCite, and selected article DOI records through Crossref. This does not constitute independent publisher-page verification of every journal and conference citation.

## Ran

- `git rev-parse HEAD` — `2d4d93e46081527506ef51d1eebd308e90ab66ed`; matches the requested expected head.
- `git status --short --branch` — clean worktree at the audited commit before report creation.
- `PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider` — **110 passed, 1 skipped**.
- `PYTHONDONTWRITEBYTECODE=1 python reproduction/verify_reproduction.py` — reported 87 files identical to `HEAD`; two IBM-hardware artifacts were skipped; generated macros/tables matched the committed versions.
- `git ls-remote --heads origin refs/heads/copilot-audit` — no remote branch was returned at the time checked.

## Read, not run

- Read `paper/paper.tex`, `scripts/generate_paper_numbers.py`, `reproduction/rerun_comparison.json`, the relevant `qadv` scripts and committed `results/qadv` files, `reproduction/data_manifest.json`, `data/ctu13_archive_manifest.json`, and `qadv/QKD_REAL_PREREGISTRATION.md`.
- Inspected official Stratosphere, UNB, UQ/DataCite, Zenodo/DataCite, Crossref, and arXiv metadata/pages for dataset terms, source details, DOI resolution, and cited author metadata.
- `verify_reproduction.py` compares the working tree to Git `HEAD`; it does **not** regenerate experiments. Its clean-checkout “identical” result is not an independent reproduction. The full reproduction pipeline was not run because it rewrites result files.

## Not checked

- Raw QKD trace contents, full CIC-PQC_OAV inputs, private/time-ordered CIC-IDS files, and the full source dataset rows excluded by the caps; these were not present in the checkout.
- IBM hardware output beyond the committed artifacts; the verifier skipped the two hardware files.
- Whether the staged CTU-13 archive was actually transferred from Stratosphere; its archive hash does not authenticate its origin.
- Every individual journal/conference reference against its publisher's page, or every external dataset's full license text.
- A fresh full experiment rerun or a new independent hardware run.
