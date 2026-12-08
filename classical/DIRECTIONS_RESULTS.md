# Directions 1-7 (script: classical/directions.py; outputs in classical/directions/)
Single split seed 0 unless stated; thresholds chosen on validation benign flows only (ORACLE rows use test labels, shown for reference).
1 Unsupervised (benign-only): best AUC autoencoder .76 (A) / .81 (B); isolation forest .75/.71; kmeans .75/.76; GMM .72/.67; PCA .68/.69; OC-SVM .59/.60. Recall at ~5% FPR: 0.14-0.34. Few-label XGB: 0.5% labels (~500 flows) AUC .95/.92.
2 Thresholds (XGB): official split fixed 0.5 -> recall .968, FPR .251. Threshold from validation 1% FPR -> actual FPR .037, recall .785; oracle 1% -> recall .692. FPR drifts 3.7x under distribution shift.
3 Extra families (A acc / official acc): LDA .861/.740, QDA .839/.730, linear SVM .875/.750, RBF SVM(20k) .902/.797, soft voting .922/.826, stacking .922/.838, XGB .922/.829.
5 Artifacts (XGB, A / B acc): all 39 .923/.829; drop sttl,dttl,ct_state_ttl,swin,dwin,stcpb,dtcpb .922/.825; drop ct_* .902/.820; drop both (23 feats) .902/.819. Permutation importance: sttl .187, ct_dst_src_ltm .029, ct_state_ttl .013, rest <.01.
6 Five seeds (acc mean+-sd): XGB .9213+-.0013, HistGB .9202+-.0009, RF .9180+-.0014, MLP .9058+-.0018, LogReg .8753+-.0020 (see seed_ci.json). XGB > RF/HistGB/MLP/LogReg in all 5 seeds; with n=5 an exact paired test cannot go below p=0.0625.
7 Cost: LogReg 1 KB, 0.1 us/flow; XGB 0.9 MB, 1.4 us/flow; RF 31 MB, 6.5 us/flow; RBF-SVM 1.6 MB, 246 us/flow.
4 Third dataset: BLOCKED - proxy refuses TON_IoT and CIC-IDS2018 hosts (403). Need user upload.
