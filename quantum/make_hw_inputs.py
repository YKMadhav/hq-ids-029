"""Train the Full hybrid on one pair of the v3 novelty protocol (50+50 shots), export what is needed to rerun its quantum layer on hardware.
Pair: family DDoS held out of training, target NF3_TON, seed 0, 20 epochs. Test set: 200 attack + 200 benign target flows (never trained on)."""
import os, sys, numpy as np, torch
_r = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{_r}/benchmark'); sys.path.insert(0, f'{_r}/quantum')
import bcommon3 as B, qcommon as Q
from sklearn.metrics import roc_auc_score
F, T, seed, K, NTR, NCAL, SHOT_W, EP = 'DDoS', 'NF3_TON', 0, 50, 8000, 300, 10.0, 20
D = B.load(); COLS = B.feats(D['NF3_UNSW']); X = {s: B.X_of(D[s], COLS) for s in B.SRC}
others = [s for s in B.SRC if s != T]; dT = D[T]; famT = dT.fam.values; iF = np.flatnonzero(famT == F); iB = np.flatnonzero(famT == 'Benign')
rs = np.random.RandomState(seed); pF = rs.permutation(iF); pB = rs.permutation(iB); cal = pB[:NCAL]; pB = pB[NCAL:]
sel = lambda s: np.flatnonzero((D[s].pool == 'balanced').values & (D[s].fam != F).values)
pool = np.vstack([X[s][sel(s)] for s in others]); ypool = np.concatenate([D[s].Label.values[sel(s)] for s in others]); ii = rs.choice(len(ypool), NTR, replace=False); Xb, yb = pool[ii], ypool[ii]
shF, shB = pF[:K], pB[:K]; tF, tB = pF[K:], pB[K:]
Xtr = np.vstack([Xb, X[T][shF], X[T][shB]]); ytr = np.r_[yb, np.ones(K, int), np.zeros(K, int)]; w = np.r_[np.ones(len(yb)), np.full(2 * K, SHOT_W)]
rs2 = np.random.RandomState(123); hF = rs2.choice(tF, 200, replace=False); hB = rs2.choice(tB, 200, replace=False)   # hardware test flows
Xh = np.vstack([X[T][hF], X[T][hB]]); yh = np.r_[np.ones(200, int), np.zeros(200, int)]
Xte = np.vstack([X[T][tF], X[T][tB]]); yte = np.r_[np.ones(len(tF), int), np.zeros(len(tB), int)]
o, npar, m = Q.train_eval('full', Xtr, ytr, seed, {'te': (Xte, yte), 'hw': (Xh, yh)}, w=w, epochs=EP, keep_model=True)
print('full-test AUC (all target flows):', round(o['te'][0], 4), '| AUC on the 400 hardware flows (exact simulator):', round(o['hw'][0], 4), '| params', npar)
m.eval()
with torch.no_grad():
    xt = torch.tensor(Xh, dtype=torch.float32); ang = m.latent(xt); z = m.circuit_out(ang) if hasattr(m, 'circuit_out') else None
    import hybrid2 as H; z = H.circuit(ang, m.w, m.nq, m.reps); logits = m.head(z); score = torch.softmax(logits, 1)[:, 1]
assert np.allclose(score.numpy(), o['hw'][3], atol=1e-5), 'head/circuit export does not reproduce the trained model'
OUT = sys.argv[1] if len(sys.argv) > 1 else 'hw_package/hw_inputs.npz'   # default = the committed file (the IBM hardware counts belong to it). Reruns pass another path so that it is not overwritten.
np.savez(OUT, angles=ang.numpy().astype(np.float64), labels=yh, weights=m.w.detach().numpy().astype(np.float64), head_W=m.head.weight.detach().numpy().astype(np.float64), head_b=m.head.bias.detach().numpy().astype(np.float64),
         z_exact=z.numpy().astype(np.float64), score_exact=score.numpy().astype(np.float64), meta=np.array([f'family={F} target={T} seed={seed} epochs={EP} k={K}']))
print('saved to', OUT, '; exact-simulator AUC on 400 flows =', round(roc_auc_score(yh, score.numpy()), 4))
