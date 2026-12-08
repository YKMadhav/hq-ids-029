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

## Reference verification status (2026-12-08; no numbers borrowed)
VERIFIED on the publisher page: Sharafaldin, Lashkari, Ghorbani. Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. ICISSP 2018, vol. 1, pp. 108-116, DOI 10.5220/0006639801080116.
PARTIAL (search-result listing only; publisher/dblp page blocked or not opened - confirm volume/pages before citing): Moustafa & Slay, UNSW-NB15, MilCIS 2015 (dblp key conf/milcis/MoustafaS15); Booij, Chiscop, Meeuwissen, Moustafa, den Hartog, ToN_IoT: The role of heterogeneity and the need for standardization of features and attack types in IoT network intrusion datasets, IEEE Internet of Things Journal 2022 (IEEE Xplore 9444348; dblp journals/iotj/BooijCMMH22); Engelen, Rimmer, Joosen, Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study, IEEE S&P Workshops 2021 (dblp conf/sp/EngelenRJ21); Sarhan, Layeghy, Portmann, Towards a Standard Feature Set for NIDS Datasets (arXiv 2101.11315; journal version Mobile Networks and Applications).
NOTE: I wrongly listed Alsaedi et al. (IEEE Access 2020) as the TON_IoT network paper earlier; that paper covers the TON_IoT telemetry data. Use Booij et al. for the network data.
