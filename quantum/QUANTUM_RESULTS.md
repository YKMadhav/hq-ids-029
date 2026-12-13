# Quantum results (all noiseless exact simulation unless stated). Scripts: quantum/*.py; data: quantum/results/*.csv
Simulator validated against PennyLane default.qubit for 4, 6 and 8 qubits (max abs diff 4e-7; check_sim.py, check_sim2.py).
## 1 Matched classical control (30 seeds, same splits/inits as the ablation) - AUC means
              Bypass  Classical(12-param cos layer)  MLP head(4-8-2)  Frozen  Full   XGB
UNSW_orig     .9674   .9662                           .9677            .9668   .9671  .9767
NF_UNSW       .9926   .9954                           .9927            .9958   .9959  .9970
NF_TON        .9691   .9717                           .9700            .9721   .9730  .9921
NF_CIC18      .9698   .9670                           .9702            .9689   .9707  .9743
Full vs Classical: +.0009 (UNSW_orig, Holm p .056), +.0006 (NF_UNSW, p<.0001), +.0014 (NF_TON, p .056), +.0036 (NF_CIC18, p<.0001). Full vs MLP head: -.0006 (UNSW_orig), +.0033 (NF_UNSW, p<.0001), +.0031 (NF_TON, p .0001), +.0004 (NF_CIC18, n.s.). XGB beats the MLP-head hybrid by .004-.022 AUC everywhere (p<.0001).
Reading: a parameter-matched classical layer reproduces most of the Full circuit's small edge over Bypass; the remaining Full advantage is <=.004 AUC, dataset-dependent, and ~1/5 to 1/50 of the XGB gap.
## 2 Qubit / depth sweep (10 seeds; UNSW_orig and NF_TON; full vs frozen vs classical)
Full AUC: NF_TON 4q/4rep .9735, 6q/2 .9760, 8q/2 .9761, 8q/4 .9764 (4q/2 baseline .9730); UNSW_orig .9666 / .9671 / .9672 / .9676 (baseline .9671). Full-Classical: NF_TON +.0032 (4q4), +.0031 (6q2), +.0002 (8q2), +.0040 (8q4, Holm p .031); UNSW_orig <= +.0010, none significant after Holm. Full-Frozen: no significant difference at any configuration (Holm p >= .16).
More qubits/depth do not change the picture: gains <= .004 AUC and none attributable to training the circuit.
## 3 Quantum fidelity kernel vs RBF-SVM vs RFF control (10 seeds, n_train 3000, PCA-4/8 inputs, equal 6-config tuning budget)
AUC (quantum / RBF / RFF): dim4: CIC18 .9524/.9558/.9606; TON .8944/.8968/.8412; NF_UNSW .9772/.9765/.9753; UNSW_orig .9279/.9306/.8992. dim8: CIC18 .9665/.9647/.9635; TON .9159/.9172/.9300; NF_UNSW .9914/.9900/.9913; UNSW_orig .9418/.9448/.9408.
Quantum vs RBF: |diff| <= .0034 everywhere, Holm-significant only on UNSW_orig dim8 where quantum is WORSE (-.0030, p .016). RFF (2^dim random features) is a weak control at dim4 (16 features) so wins over it are not informative.
Geometric difference g(RBF||quantum) (n=800, lambda=1e-3, 3 seeds): 6-35 across settings (sqrt(n)=28); only UNSW_orig dim4 (32) and NF_TON dim8 (35) exceed sqrt(n), yet empirical AUC shows no advantage there; g is highly sensitive to lambda so treat as indicative only.
## 4 Few-label transfer (6 NetFlow pairs x 5 seeds; source 20k + k target labels, threshold calibrated on held-out benign target flows)
k=100: AUC full .889 / classical .888 / XGB .928; recall at ~1% target FPR .50/.50/.70 (actual FPR .047/.045/.057); at 5%: .61/.59/.78.
k=1000: AUC full .951 / classical .950 / XGB .976; recall@1% .56/.51/.62 (FPR .010/.009/.008); @5% .79/.76/.90 (FPR .046/.047/.046).
Full vs classical: +.001 AUC (p .63). XGB > hybrids by .025-.040 AUC (5 paired seeds, exact Wilcoxon cannot go below p=.0625; XGB wins all 5 in every pair-group).
## 5 Noise (5 seeds; trained Full 4-qubit hybrid; depolarizing p1=.001, p2=.01, readout flip .03, density-matrix; then 1024 shots)
AUC noiseless vs noisy vs noisy+shots: UNSW_orig .9656/.9655/.9653; NF_TON .9776/.9776/.9773. Mean |<Z> shift| .08. AUC unchanged because the circuit contributes little (Full ~ Frozen ~ Bypass) and because a global rescaling of <Z> (readout correction) cannot change AUC for a linear head (ranking-invariant) - it only changes calibration. M3-style full mitigation not run. No hardware run.
## Caveats
Noiseless exact simulation (plus one simple noise model); hybrids and kernels tuned lightly; 20k-3k training flows; AUC near ceiling on NF_UNSW; sweep and kernel use 10 seeds; few-label uses 5 seeds (exact Wilcoxon floor p=.0625); geometric difference estimated on 800 points.
