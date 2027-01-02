# Input files of the paper: identity, provenance, how to verify

Every number in the paper was produced from the 15 files below. They are identified by SHA-256 (`reproduction/data_manifest.json`); a file with a different hash is a different input and gives different numbers. The files themselves are **not in git** (`data_external/` is git-ignored).

## Verify a file

```
shasum -a 256 <file>        # macOS
sha256sum <file>            # Linux
```

Compare with the table. `python3 datasets/prepare.py` does this check for the UNSW and ToN-IoT files and reports `ok` or `DIFFERENT`.

## The 15 files

| Group | File | Bytes | Rows | SHA-256 |
|---|---|---:|---:|---|
| `classical_raw` | `UNSW_NB15_training-set_part1.csv` | 17321374 | n/a | `04ef5e2d9a4bcf8d2d7e29d326ada3ccf1693efbaab55ad709582e5e736adffb` |
| `classical_raw` | `UNSW_NB15_training-set_part2.csv` | 14796686 | n/a | `77e6d7be8603027204fdbb454b183ab507436e17f8ec1774f5e61da3771ea056` |
| `classical_raw` | `UNSW_NB15_testing-set.csv` | 15380800 | n/a | `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559` |
| `classical_raw` | `cicids2017_raw.csv` | 19868205 | n/a | `03ba3626a0f9bb73b90c56772893e68b0577285130891cd7d811542c17b032dd` |
| `classical_raw` | `train_test_network.csv` | 29902775 | n/a | `26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974` |
| `nf2_legacy` | `NF-UNSW-NB15-v2_sample.csv` | 26623590 | 159,455 | `01c99924de1854bb9ebe68bd6cf7d9395345a8dd17309152970f1340242a90a2` |
| `nf2_legacy` | `NF-ToN-IoT-v2_sample.csv` | 26637193 | 192,696 | `027f6c9f6a91168b3855af20643d02fdfbb188387c05fe12ce4cb719fe40e128` |
| `nf2_legacy` | `NF-CSE-CIC-IDS2018-v2_sample.csv` | 26635510 | 173,024 | `c460647744f32ac30f6ce6985699fe42242ea5d347428f95ae75643a9e3c26cc` |
| `nf2` | `NF-UNSW-NB15-v2_sample.csv` | 13913442 | 68,721 | `a457e815eba000308fa277a203425daf3a4f97712bde589d081fb56eb9cbba02` |
| `nf2` | `NF-ToN-IoT-v2_sample.csv` | 17492872 | 92,692 | `6352b43df3ab00a77e1fd7ff250c2f9dd736a5189016dc0c596e82fb01563968` |
| `nf2` | `NF-CSE-CIC-IDS2018-v2_sample.csv` | 18443951 | 89,010 | `ca7ffb7ee510e75aaa3823edfdd6908d7f891f09a268a1acc3d2490e9a12c0b4` |
| `nf3` | `NF-UNSW-NB15-v3_sample.csv` | 23978435 | 85,542 | `9bacdc5c57690dc3a33f9b4e9c56c1e1de7cb17fb9b3fb662f9e327ae709508e` |
| `nf3` | `NF-ToN-IoT-v3_sample.csv` | 22752965 | 99,576 | `586fd591e5912e731855983fb6a67c25de75c1621ba6699ab5bf5ed3ede40a33` |
| `nf3` | `NF-BoT-IoT-v3_sample.csv` | 13797558 | 52,961 | `8f008b5167235456b95937ee45ac0cba771d536693e2855fb730c620bb264f37` |
| `nf3` | `NF-CICIDS2018-v3_sample.csv` | 23411345 | 94,661 | `619b9f696122aac0251c844c82b3eb3d7e0e574e4e0264adf539cef436854cc6` |

Rows are data rows without the header. `n/a` means the file was not available when this table was written (the hash and size still identify it).

## What each group is

- **`classical_raw`**: Official UNSW-NB15 files, a 56,661-row CIC-IDS2017 sample and the ToN-IoT network file; read by the classical and original-pipeline stages.
- **`nf2_legacy`**: First-generation v2 samples (balanced + realistic). The sampler that made them was not kept, so they cannot be regenerated.
- **`nf2`**: Second-generation v2 samples (balanced + realistic), made by the sampler in `datasets/prepare.py`.
- **`nf3`**: NetFlow-v3 samples, made by `data_prep/make_v3_samples.py`.

## Which files can be regenerated

- `nf2_legacy` (3 files): **no.** The first sampler was not preserved; only the hashes identify these files.
- `nf2` (3 files): the sampler is in `datasets/prepare.py`, but a run on a second machine did **not** return the same files. For UNSW v2, 29 of 68,721 rows differed (swapped Fuzzers rows, 0.04 percent); that regenerated file has SHA-256 `5ee58b551e77...` and is not a paper input. The ToN-IoT results moved as well. Use the exact files for reproduction.
- `nf3` (4 files): made by `data_prep/make_v3_samples.py` on the author's machine. A rerun on Kaggle (2027-01-02, `reproduction/replication_runs/nf3_check_2027-01-02.txt`) matched the report counts of all four files. The ToN-IoT and CICIDS2018 samples were byte-identical to the paper's; the UNSW-NB15 and BoT-IoT samples were not (a few hundred bytes or less apart in size). A cell-by-cell comparison (`data_prep/diff_samples.py`, output in `reproduction/replication_runs/nf3_diff_2027-01-02.txt`) found the differences only in `SRC_TO_DST_SECOND_BYTES` and `DST_TO_SRC_SECOND_BYTES`: 254 rows (UNSW-NB15) and 114 rows (BoT-IoT), every differing cell being the same number written differently (relative tolerance 1e-12). Row order, pool counts and attack counts matched. Why the text differs is not established, and the origin of the raw copies used on Kaggle was not verified. Use the exact files if you need matching SHA-256 values.
- `classical_raw` (5 files): copies of public downloads (UNSW-NB15, ToN-IoT, CIC-IDS2017); the CIC-IDS2017 file is the paper's own sample, made by `scripts/make_cic2017_sample.py`.

## Sources and licences

The samples are derived from public datasets: UNSW-NB15, ToN-IoT, CIC-IDS2017 / CSE-CIC-IDS2018, BoT-IoT, and the University of Queensland NetFlow v2 and v3 collections. Each has its own terms (the UQ downloads ship a `FurtherInformation.txt`). **Check those terms before redistributing the samples.** Until that is done, obtain the originals from their owners and use `datasets/prepare.py`; the exact paper files can be shared on request.

### Licence of the UQ downloads (all 7 pages read)

Each UQ download folder has a `FurtherInformation.txt` that points to a UQ eSpace page. All seven pages were read in full (printed to PDF by the author). They carry the same terms:

- Access condition: **Open Access**. Licence: **"Permitted Re-Use with Commercial Use Restriction"**.
- The user agrees (a) to acknowledge any re-use in research outputs where reliance is made on the dataset, with "a full citation as presented on the UQ eSpace record", and (b) to use the data only in non-commercial endeavours.
- The three v2 pages add: "The use of the datasets for academic research purposes is granted in perpetuity after citing the above papers. For commercial purposes, it should be agreed upon by the authors." The paper named is Sarhan, Layeghy and Portmann, *Towards a Standard Feature Set for Network Intrusion Detection System Datasets* (cited as `sarhan2022standard`). The four v3 pages name no paper.
- **None of the seven pages mentions redistribution.** The "View license details" links have not been read. Contact for questions: data@library.uq.edu.au.

| Dataset | Record (DOI) | Cited in the paper as |
|---|---|---|
| NF-ToN-IoT-v2 | https://doi.org/10.48610/38a2d07 | `uqNFToNv2` |
| NF-CSE-CIC-IDS2018-v2 | https://doi.org/10.48610/e9636b7 | `uqNFCICv2` |
| NF-UNSW-NB15-v2 | https://doi.org/10.48610/ffbb0c1 | `uqNFUNSWv2` |
| NF-ToN-IoT-v3 | https://doi.org/10.48610/44d7c5e | `uqNFToNv3` |
| NF-BoT-IoT-v3 | https://doi.org/10.48610/73c4ebc | `uqNFBoTv3` |
| NF-UNSW-NB15-v3 | https://doi.org/10.48610/6e0eda1 | `uqNFUNSWv3` |
| NF-CSE-CIC-IDS2018-v3 | https://doi.org/10.48610/ece9b83 | `uqNFCICv3` |

The paper's reference list gives each record in the wording of its eSpace page, as the licence asks (the author lists are copied as shown on the records, including their formatting). Use is therefore limited to non-commercial research.

The `classical_raw` files come from other owners (UNSW-NB15, ToN-IoT, CIC-IDS2017), whose terms also apply.

## To publish the exact files (open item)

1. Ask UQ (data@library.uq.edu.au) whether sharing sampled subsets of the NF datasets for reproducibility is allowed; the pages are silent on redistribution. The `classical_raw` sources need the same check.
2. Upload the 15 files to a release asset or an archive with a DOI (about 310 MB in total; git is the wrong place).
3. Add the download link at the top of this file and in `datasets/README.md`. The hashes above stay the contract: a downloaded file is valid only if its hash matches.
