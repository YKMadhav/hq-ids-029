# Classical baseline report (branch classical-from-scratch) - consolidated, own results only

## Protocol
UNSW-NB15 (official train+test pooled, 257,673 flows) -> 152,825 after removing 102,950 exact duplicates and 1,898 label-conflicting rows. CIC-IDS2017 (56,661-flow subsample) and TON_IoT network (211,043 -> 93,726 distinct flows ignoring IP/port). Stratified splits, scaler fit on train only, zero train/test overlap asserted, label-shuffle control (AUC 0.50). Details/scripts: run_pipeline.py, tune.py, directions.py, ton_cross.py, transfer_fix.py, calib_group.py.

## Findings (see the per-experiment .md files for tables)
1. Duplicates: 40% of UNSW-NB15 rows are duplicates; TON_IoT drops 55% when behaviourally identical flows are collapsed.
2. In-domain, random split: UNSW XGB ~0.92 acc / AUC 0.98 (5 seeds, +-0.13 pt); official split ~0.83 acc; ceiling shared by 10 tuned families, tuning adds <0.5 pt; stacking/voting no gain.
3. Shortcuts: TON labels follow attacker IP -> ports+addresses alone give 100% accuracy. UNSW `sttl` dominates (perm. importance 0.19) but dropping TTL/window features costs <0.5 pt.
4. Unseen hosts: TON grouped by destination IP drops XGB from 0.996 (random) to 0.85 mean acc (worst fold 0.53). Random splits overstate generalisation by ~15 points.
5. Unseen attack types: UNSW Fuzzers 0.53 acc, Analysis 0.75; TON password 0.58 recall. Unsupervised benign-only detectors reach AUC 0.59-0.81; 500 labels (0.5%) reach AUC ~0.95.
6. Cross-dataset (10 aligned features): XGB AUC 0.29-0.64, mostly <0.5 (reversed direction). Unlabelled normalisation / CORAL / multi-source -> ~0.55-0.59. 100 labelled target flows -> AUC 0.87-0.91; 1,000 -> 0.96-0.97.
7. False-positive control under shift: source-calibrated "1% FPR" threshold gives mean FPR 24% on a new network (median 9%). Threshold calibrated on 1,000 labelled target flows gives FPR 1.1% (alpha=1%) and 5.5% (alpha=5%) with recall 0.52 / 0.82. With 100 labels only ~25 benign calibration flows exist, so 1% FPR cannot be resolved (FPR ~4%).
8. Time-aware split: NOT possible - none of the three CSVs carries timestamps. Grouped splits are the substitute.

## Literature for context (titles/venues only; NO numbers borrowed)
Search-verified: Engelen et al., Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study (KU Leuven); Network Intrusion Datasets: A Survey, Limitations, and Recommendations (arXiv 2502.06688); Expectations Versus Reality: Evaluating Intrusion Detection Systems in Practice (arXiv 2403.17458); Hossain et al., Assessing Generalisation Capability of ML Models for IDS (arXiv 2605.04407, preprint); Pinto et al., Flow Exporter Impact on Intelligent IDS (arXiv 2412.14021, preprint).
Cited from memory, verify before use: Moustafa & Slay, UNSW-NB15 (MilCIS 2015); Sharafaldin et al., CICIDS2017 (ICISSP 2018); Booij/Alsaedi et al., TON_IoT (IEEE Access 2020).

## Limits
2-5 seeds; fixed hyperparameters for unsupervised and transfer experiments; 10-feature alignment is lossy and mixes Argus/CICFlowMeter/Zeek semantics; CIC is a subsample; no packet-level or temporal data; literature not read beyond abstracts.

## Reference verification status (updated 2026-12-11; no numbers borrowed)
Method: each record was opened on a page that returned bibliographic fields (publisher, university repository, arXiv, RePEc). dblp pages were refused by a bot-protection wall, so dblp was not used as a source. Fields I could not see on an opened page are marked UNCONFIRMED and must be checked by you.

CONFIRMED on an opened page (all fields shown):
- Sharafaldin, Lashkari, Ghorbani. Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. ICISSP 2018, vol. 1, pp. 108-116, DOI 10.5220/0006639801080116 (publisher page, earlier session).
- Booij, Chiscop, Meeuwissen, Moustafa, den Hartog. ToN_IoT: The Role of Heterogeneity and the Need for Standardization of Features and Attack Types in IoT Network Intrusion Data Sets. IEEE Internet of Things Journal 9(1), 485-496, 2022, DOI 10.1109/JIOT.2021.3085194 (University of Canberra research profile; the IEEE Xplore page returned empty).
- Havlicek, Corcoles, Temme, Harrow, Kandala, Chow, Gambetta. Supervised learning with quantum-enhanced feature spaces. Nature 567(7747), 209-212, 2019, DOI 10.1038/s41586-019-0980-2 (RePEc listing).
- Huang, Broughton, Mohseni, Babbush, Boixo, Neven, McClean. Power of data in quantum machine learning. Nature Communications 12(1), 2021, DOI 10.1038/s41467-021-22539-9 (RePEc listing; article number not shown there).
- Schuld, Sweke, Meyer. The effect of data encoding on the expressive power of variational quantum machine learning models. arXiv:2008.08605v2 (2021-03-09), DOI 10.1103/PhysRevA.103.032430 (arXiv page). Replaces the vague "Schuld 2021" cited earlier.

PARTLY CONFIRMED:
- Engelen, Rimmer, Joosen. Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study. IEEE Security and Privacy Workshops (SPW) 2021, pp. 7-12 (researchr listing), DOI 10.1109/spw53761.2021.00009 (imec repository listing). The two listings agree on title, authors, venue and year; I did not see a publisher page.
- Sarhan, Layeghy, Portmann. Towards a Standard Feature Set for Network Intrusion Detection System Datasets. arXiv:2101.11315v2 (2021-05-15), DOI 10.1007/s11036-021-01843-0 (arXiv page). The arXiv page gives no journal line; the Springer DOI prefix and a search listing point to Mobile Networks and Applications, but volume and pages are UNCONFIRMED.
- Moustafa & Slay. UNSW-NB15: a comprehensive data set for network intrusion detection systems. MilCIS 2015. The dataset owner's page (UNSW) lists it as the paper to cite but gives no DOI or pages; pages and DOI UNCONFIRMED.

PREPRINTS (abstract pages only, not peer reviewed): Hossain et al., arXiv 2605.04407; Pinto et al., arXiv 2412.14021.

Also noted: the UNSW page asks users of the NetFlow versions to cite Sarhan, Layeghy, Moustafa, Portmann (BDTA/WiCON 2020, Springer, p. 117).
NOTE: I wrongly listed Alsaedi et al. (IEEE Access 2020) as the TON_IoT network paper earlier; that paper covers the TON_IoT telemetry data. Use Booij et al. for the network data.
