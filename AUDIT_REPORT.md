# Independent audit of `paper/paper.tex`

Audited checkout: `main` at `2d4d93e46081527506ef51d1eebd308e90ab66ed` (expected prefix `2d4d93e`). The audit report is being prepared on `codex-audit`; the audited `main` worktree content was not edited. The pre-existing untracked `UC029_Colab.ipynb` was left untouched.

## Findings, ordered by severity

### Weakens a result claim: the leave-one-family-out table silently caps attacks

**Paper location:** `paper/paper.tex:135,137`.

**Evidence:** `qadv/item4_zeroday.py:13,54-58` uses up to 2,000 randomly selected flows per attack family, along with 3,000 benign training flows and 3,000 benign test flows. The same cap is inherited by `qadv/item2_mps_tuning.py`. The table and its paragraph describe scoring against each unseen family but do not state the cap or per-family sampling. The committed result file confirms that DoS, Exploits, Fuzzers, Generic, and Reconnaissance each have exactly 2,000 evaluation flows; other families have fewer. This is not a full-family-population evaluation for the capped classes.

**How to reproduce:** Read `CAP = 2000` and the `rng.choice(..., min(CAP, len(ii)), replace=False)` call in `qadv/item4_zeroday.py`; inspect the `n_family` column of `results/qadv/item4_zeroday.csv`.

**Suggested fix:** State the 2,000-per-family cap and sampling rule in the methods and table note. Add uncapped or multiple-sample-size sensitivity results before making population-wide claims.

### Weakens inferential p-values: 30 resplits are overlapping reuses of one sample

**Paper location:** `paper/paper.tex:89,103,107-108`.

**Evidence:** `experiments/run_stress_tests.py:161-214` makes 30 random stratified splits of the same 5,000-flow dataset; each split uses a 20% test partition. Lines 243-267 apply paired Student t-tests to the 30 resulting scores as though they were 30 observations. Their test partitions overlap, and the training partitions overlap as well, so the observations are not independent. The paper does say these p-values describe split variance and not generalization, which is a useful limitation, but that does not repair the reference distribution of the reported p-values. This affects the reported significance statements for the 5,000-flow ablation, not the table's descriptive means.

**How to reproduce:** Follow `test_2_thirty_seed_hypothesis` in `experiments/run_stress_tests.py`, especially the split loop and `ttest_rel` calls. Compare test indices for seeds 100–129; they are separately sampled partitions from the same finite pool.

**Suggested fix:** Treat these p-values as descriptive and remove significance wording, or use an analysis designed for repeated overlapping holdouts / resample the independent unit. Keep the effect sizes and label the 30 splits as repeated partitions of one dataset.

### Weakens the reproducibility statement: one generator does not write all paper values

**Paper location:** `paper/paper.tex:386`.

**Evidence:** `scripts/generate_paper_numbers.py` does call `scripts/scratch_numbers.py` and `scripts/scratch_numbers2.py` (lines 634-637), so it writes most of the paper's tables. It does not call `scripts/generate_uc029_tables.py`. That separate script writes `paper/tab_uc029_multi.tex` and `paper/uc029_numbers.tex`, both used by the manuscript. Thus the sentence that `generate_paper_numbers.py` writes every macro and table is too broad. The separate generator is deterministic on the committed `uc029/kaggle_corrected/run_artifacts/results.csv`.

**How to reproduce:** Run `python3 scripts/generate_paper_numbers.py` and `python3 scripts/generate_uc029_tables.py`; inspect the latter's output paths and the `\\input{uc029_numbers}` / `\\input{tab_uc029_multi}` references in the paper.

**Suggested fix:** Name both generator commands, or add the UC029 generator as a dependency of a documented top-level paper-generation command.

### The verifier's “REPRODUCED” verdict is a working-tree consistency check, not evidence of a fresh experiment run

**Paper location:** `paper/paper.tex:386-388`; verifier implementation at `reproduction/verify_reproduction.py:4,21-23,107-164`.

**Evidence:** The verifier compares the current working-tree files with `git show HEAD:<path>`. It does not run experiment code. Its default roots include 87 result files in this checkout but omit tracked `results/qadv/**`, `quantum_native/results/**`, `uc029/**`, and `paper/uc029_numbers.tex`; its table check compares tracked `paper/tab_*.tex` files to the same baseline. It does not establish that the committed results can be regenerated. The script's docstring correctly says to run it *after* `reproduction/run_all.py`, but a direct invocation on the untouched checkout returned success without any experiment stage being run in this audit.

**How to reproduce:** Run `python3 reproduction/verify_reproduction.py` on an unchanged checkout, then inspect the `ROOTS` list and the file comparison at lines 112-123. In this audit it reported 87 identical result files, 507 macros unchanged, and 48 of 48 tracked tables byte-identical.

**Suggested fix:** Label the direct check as “committed artifact consistency”; record a fresh-run manifest or run ID before claiming reproduction, and include the omitted result roots and `uc029_numbers.tex` in the comparison.

## Table and result-number trace

The manuscript has 47 included `tab_*.tex` inputs. One additional tracked file, `paper/tab_qkdsim.tex`, is not included in `paper/paper.tex`.

| Table set | Included tables | Generator | Evidence source family |
|---|---|---|---|
| Primary UNSW, original QAdv, hardware, CTU and testbed | `tab_platforms`, `tab_primary`, `tab_primary_fulltrain`, `tab_ablation_official`, `tab_sample30`, `tab_phase4`, `tab_zeroday`, `tab_multiclass`, `tab_qadv_zeroday`, `tab_qadv_fewshot`, `tab_grouped`, `tab_pb`, `tab_temporal`, `tab_qkdreal`, `tab_qstate`, `tab_heldout`, `tab_handshake`, `tab_ctu13`, `tab_ctu13_operational`, `tab_direction6_qkd`, `tab_testbed` | `scripts/generate_paper_numbers.py` | `results/*.csv|json`, `results/qadv/*`, `quantum/results/*`, `quantum/hw_package/results/*`, `benchmark/results/*`, `data/netflow_v3_reports/*`, and archived platform logs under `reproduction/replication_runs/` (the script's helper modules supply the extended tables below). |
| NetFlow-v3 dedup/source-shift/control/hardware | `tab_scdedup`, `tab_scloso`, `tab_scgap`, `tab_schw` | `scripts/scratch_numbers.py`, imported by the main generator | `benchmark/results/v3_*.csv`, `data/netflow_v3_reports/*.json`, and `quantum/hw_package/results/*.json`. |
| Classical extension and rebuilt quantum comparisons | `tab_xtune`, `tab_xseeds`, `tab_xextra`, `tab_xunsup`, `tab_xthresh`, `tab_xartifact`, `tab_xton`, `tab_xcross`, `tab_xtransfer`, `tab_xcalib`, `tab_xgroup`, `tab_xactive`, `tab_xevasion`, `tab_qabl`, `tab_qzs`, `tab_qctrl`, `tab_qkern`, `tab_qsweep`, `tab_qnoise`, `tab_qfew`, `tab_qnov` | `scripts/scratch_numbers2.py`, imported by the main generator | `classical/**/*.csv|json` and `quantum/results/*.csv`. |
| Four-dataset benign-only follow-up | `tab_uc029_multi` | `scripts/generate_uc029_tables.py` (separate; see finding above) | `uc029/kaggle_corrected/run_artifacts/results.csv`. |

The numeric prose in the paper uses macros from `paper/generated_numbers.tex` or `paper/uc029_numbers.tex`; the current tests reject literal decimal results and integer “N of M” counts. The macro-generation code reads the result artifacts named above and derives aggregates. For independent table-value consistency, I ran the main generator, both imported helper scripts directly, and the separate UC029 generator: `scripts/generate_paper_numbers.py`, `scripts/scratch_numbers.py`, `scripts/scratch_numbers2.py`, and `scripts/generate_uc029_tables.py`. They completed successfully and produced no tracked-file differences. This verifies arithmetic and rendered-table consistency against the **committed** input artifacts; it does not re-run the underlying experiments.

## Executed

- `python3 -m pytest -q`: **111 passed**, one NumPy “Mean of empty slice” warning in `tests/test_ctu13_benchmark.py::test_ctu13_unavailable_family_recall_serializes_as_json_null`.
- `python3 reproduction/verify_reproduction.py`: exit 0; **87** selected result files identical to `HEAD`, two IBM hardware JSON files skipped, **507** macros same, **48/48** tracked tables byte-identical. The counted tables include the unused `tab_qkdsim.tex`.
- `python3 reproduction/stage_data.py --check`: all 15 manifest-listed staged inputs reported `ok` (hashes matched).
- Paper-number generation commands listed above: all completed; no tracked file changed.

## Read, not executed

- I read the paper, included tables, number-generation code, verifier, test definitions, the primary official-holdout code, repeated-split ablation code, zero-day / few-shot scripts, data provenance and licensing notes, and the repository bibliography.
- I did not run `reproduction/run_all.py`, `reproduce.sh`, or any full experiment stage. The former says a full run takes several hours and rewrites result outputs; the user requested tests and `verify_reproduction.py`, not that destructive-in-place pipeline. Generator runs only consumed the already committed artifacts.
- I did not independently validate the IBM hardware counts, real QKD telemetry results, CIC-PQC_OAV data, or time-ordered CIC-IDS results. The paper says the hardware job was not rerun and the latter inputs are not released; the local presence of one TLS capture does not provide the missing telemetry / benchmark inputs.
- The staged-data check verifies hashes against the repository manifest, not the original publishers or the semantics of the records.
- I read all bibliography entries and checked selected dataset records/pages (including IoT-23 Zenodo and UQ NetFlow records). I did not independently resolve every publication citation or establish a license for every dataset. The manuscript itself identifies DAPT provenance as unverified; no license statement for that copy was independently confirmed here.

## Push status

The local `codex-audit` branch is based on the audited `main` head. A network lookup of `origin` failed with `Could not resolve host: github.com`; no remote branch state or push result could be verified from this environment.
