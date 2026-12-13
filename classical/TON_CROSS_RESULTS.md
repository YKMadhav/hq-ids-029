# TON_IoT network + 3-way cross-dataset (script classical/ton_cross.py; outputs classical/ton/)
Data: Train_Test_Network.csv, 211,043 flows (76.3% attack). Exact duplicates removed -> 190,474 (matches the count another preprint reports). Ignoring IP/port, only 93,726 behaviourally distinct flows remain; this deduplicated set (attack rate 74%) is used for all TON runs.
Shortcut test: XGB on ONLY src/dst port + src/dst address-code = acc 1.000, AUC 1.000. Labels were assigned by attacker IP (README), so IP/port columns must be dropped.
In-domain TON without IP/port (3 seeds): XGB .996, RF .996, MLP .991, LogReg .951.  With IP/port: RF/XGB 1.000.
Leave-one-attack-type-out (XGB, recall on the unseen type): password .58, ddos .74, injection .74, xss .75, mitm .75, dos .80; backdoor/ransomware/scanning >.99.
Aligned 10-feature cross-dataset (dur, pkts, bytes, rate, load, mean size; Argus/CICFlowMeter/Zeek semantics differ). Test AUC, XGB:
 in-domain: UNSW .972, CIC .999, TON 1.000.
 UNSW->CIC .519, UNSW->TON .288, CIC->UNSW .637, CIC->TON .391, TON->UNSW .363, TON->CIC .412.
AUC well BELOW 0.5 means the learned direction reverses across datasets (e.g. attack/benign flow-size patterns differ per testbed), not just that transfer is noisy.
Caveats: 2-3 seeds; fixed hyperparameters; byte fields differ (TON src_bytes payload vs UNSW sbytes); CIC is a 56k subsample; TON dedup choice (ignoring IP/port) halves the data.
