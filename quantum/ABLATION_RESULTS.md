# Quantum-layer ablation (30 seeds, 4 datasets) - quantum/run_ablation.py, stats_ablation.py, results/
Model: encoder 39->16 (BatchNorm, ReLU)->4, tanh*pi -> [AngleEmbedding(RY) + RealAmplitudes reps=2 (12 params), <Z> on 4 qubits] -> linear 4->2.
Simulator: exact 4-qubit statevector in torch, cross-checked against PennyLane default.qubit (max abs diff 4e-7; quantum/check_sim.py). No noise, no hardware.
Variants: Full (circuit trainable, 762 params), Frozen (same random circuit fixed, 750 trainable), Bypassed (identity, no circuit, 750). XGB (150 trees) as classical reference. Same initialisation, data order and split per seed across variants. Train cap 20,000 flows, 10 epochs, Adam 3e-3, batch 256, deduplicated data, scaler fit on train only.
Datasets: UNSW_orig (pooled official UNSW-NB15, 39 features), NF_UNSW, NF_TON, NF_CIC18 (NetFlow-v2 samples, 39 shared features).
## In-domain test AUC (mean over 30 seeds)
            Bypass  Frozen  Full    XGB
UNSW_orig   .9674   .9668   .9671   .9767
NF_UNSW     .9926   .9958   .9959   .9970
NF_TON      .9691   .9721   .9730   .9921
NF_CIC18    .9698   .9689   .9707   .9743
## Paired stats on AUC (Wilcoxon, Holm across datasets)
Full-Bypass: UNSW_orig -0.0003 (Holm p .69); NF_UNSW +0.0034 (p<.0001); NF_TON +0.0040 (p .0008); NF_CIC18 +0.0009 (p .094).
Full-Frozen (does TRAINING the circuit matter?): UNSW_orig +0.0003 (p .38); NF_UNSW +0.0002 (p .065); NF_TON +0.0010 (p .76); NF_CIC18 +0.0017 (p .036).
Frozen-Bypass (does a fixed random circuit help?): NF_UNSW +0.0032 (p<.0001), NF_TON +0.0030 (p .029), others n.s.
XGB-Full: XGB higher on all four datasets (+0.001 to +0.019 AUC, all p<.0001).
Balanced accuracy at 0.5: XGB lower than the hybrids on NF_UNSW (.978 vs .985), higher elsewhere (e.g. NF_TON .952 vs .899).
Zero-shot cross-dataset (NetFlow pairs), mean AUC: Bypass .527, Frozen .536, Full .540, XGB .464 - all near chance.
## Reading
- Where the circuit "helps" (NF_UNSW, NF_TON), a FIXED random circuit gives essentially the same gain: the benefit is a fixed non-linear feature map, not quantum training.
- The gains are 0.003-0.004 AUC, far smaller than the gap to XGB.
- No variant transfers across datasets.
Caveats: noiseless simulation only; the Bypassed control is a weak classical control (linear head on the 4-d latent) - a matched classical non-linear layer with 12 trainable parameters has NOT been run; one fixed architecture; 10 epochs, no tuning of the hybrids (XGB also untuned here); 20k training flows; AUC is near ceiling on NF_UNSW so differences are hard to read there; Holm applied across the 4 datasets only.
