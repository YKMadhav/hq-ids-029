# Pre-registration: accuracy per parameter (written before running)

Question: is a small variational circuit a more compact model class than classical models of equal trainable-parameter count?

Data: official UNSW-NB15 training set (de-duplicated) -> official testing set (de-duplicated). Train subsample 6,000 flows per seed (stratified); validation 1,500 from the same pool; test = full official test. Inputs: log1p, MinMax fit on train, PCA to 8 dims fit on train, scaled to [0, pi].
Seeds: 10 (0-9). Budgets (trainable parameters, incl. readout/bias): ~13, 21, 37, 69, 133, 197.

Models, all trained with the same Adam/epochs, learning rate chosen from {0.02, 0.1} on validation AUC (same grid for every model):
- VQC: 4 qubits, data re-uploading (RX(x_2i), RY(x_2i+1) per qubit each layer), trainable RY,RZ per qubit per layer, CZ ring, Z readout on 4 qubits, linear head (5 params). L layers set by budget.
- RFF: D random Fourier features (frequencies ~ N(0, s^2), s fixed a priori = 1.0), only the linear readout trained (D+1 params).
- TrainFourier: cos(Wx+b), trainable W,b, linear head.
- MLP: one hidden tanh layer, width from budget.
- Logistic regression (9 params) as floor.

Metrics: test ROC-AUC (primary), accuracy at threshold fixed on validation, inference latency (us/sample, batch 1000, CPU, 1 thread).

Success criterion for "quantum helps": at >= 3 of the 6 budgets, VQC mean AUC exceeds the BEST classical model at that budget, with paired-seed difference 95% CI (t, n=10) excluding 0. Otherwise: no advantage in accuracy per parameter. Latency is reported but cannot rescue a failed accuracy criterion.
No hyperparameter beyond the lr grid is tuned. Any change to this protocol after seeing results will be reported as post hoc.
