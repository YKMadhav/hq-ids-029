"""Noise study on trained Full hybrids (4 qubits): noiseless vs depolarizing (p1=0.001 per 1q gate, p2=0.01 per 2q gate) + readout bit-flip 0.03 (density-matrix, PennyLane default.mixed)
vs the same + finite shots (1024). 5 seeds x {UNSW_orig, NF_TON}; 1500 test flows. Also a simple readout-error correction (divide <Z> by 1-2*p_ro), the single-qubit analogue of M3."""
import sys, os, numpy as np, pandas as pd, torch, pennylane as qml
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import qcommon as Q
NQ, REPS, P1, P2, PRO, SHOTS = 4, 2, 0.001, 0.01, 0.03, 1024
dev = qml.device('default.mixed', wires=NQ)
@qml.qnode(dev)
def noisy(z, w):
    for q in range(NQ): qml.RY(z[..., q], wires=q); qml.DepolarizingChannel(P1, wires=q)
    for l in range(REPS + 1):
        for q in range(NQ): qml.RY(w[l, q], wires=q); qml.DepolarizingChannel(P1, wires=q)
        if l < REPS:
            for q in range(NQ - 1): qml.CNOT(wires=[q, q + 1]); qml.DepolarizingChannel(P2, wires=q); qml.DepolarizingChannel(P2, wires=q + 1)
    for q in range(NQ): qml.BitFlip(PRO, wires=q)
    return [qml.expval(qml.PauliZ(q)) for q in range(NQ)]
D, LOG = Q.load(); rows = []; rng = np.random.RandomState(0)
for ds in ('UNSW_orig', 'NF_TON'):
    for seed in range(5):
        X, y = LOG[ds], D[ds][1]; tr, va, ts = Q.split(y, seed); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; zz = lambda A: (A - mu) / sd; ts = ts[:1500]
        (res, npar, m) = Q.train_eval('full', zz(X[tr]), y[tr], seed, {'t': (zz(X[ts]), y[ts])}, keep_model=True)
        with torch.no_grad(): z = m.latent(torch.tensor(zz(X[ts]), dtype=torch.float32)); ideal = H = Q.H.circuit(z, m.w, NQ, REPS).numpy()
        ez = np.stack([np.asarray(e) for e in noisy(z.numpy().astype(np.float64), m.w.detach().numpy().astype(np.float64))], 1)
        def score(E):
            with torch.no_grad(): return torch.softmax(m.head(torch.tensor(E, dtype=torch.float32)), 1)[:, 1].numpy()
        sh = 2 * rng.binomial(SHOTS, (1 + np.clip(ez, -1, 1)) / 2) / SHOTS - 1
        rows.append(dict(dataset=ds, seed=seed, auc_noiseless=roc_auc_score(y[ts], score(ideal)), auc_noisy=roc_auc_score(y[ts], score(ez)), auc_noisy_shots=roc_auc_score(y[ts], score(sh)), auc_noisy_shots_readoutcorr=roc_auc_score(y[ts], score(np.clip(sh / (1 - 2 * PRO), -1, 1))), mean_abs_shift=float(np.abs(ez - ideal).mean())))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('results/noise.csv', index=False)
