"""Compare saved runs with the exact simulator. Usage: python3 analyze.py results/ideal_200pc.json results/noisy_200pc.json results/hardware_200pc.json"""
import json, sys, numpy as np
from sklearn.metrics import roc_auc_score
from hwcommon import load_inputs, z_from_counts, scores_from_z
d = load_inputs(); rng = np.random.RandomState(0); rows = {}
for p in sys.argv[1:]:
    r = json.load(open(p)); idx = np.array(r['meta']['idx'][:len(r['counts'])]); z = np.array([z_from_counts(c) for c in r['counts']]); s = scores_from_z(z, d['head_W'], d['head_b']); y = d['labels'][idx]
    ex_z, ex_s = d['z_exact'][idx], d['score_exact'][idx]
    both = len(np.unique(y)) == 2
    out = dict(n=len(idx), mean_abs_dZ=float(np.abs(z - ex_z).mean()), auc=float(roc_auc_score(y, s)) if both else None, auc_exact=float(roc_auc_score(y, ex_s)) if both else None)
    if both:
        bs = []
        for _ in range(2000):
            b = rng.randint(0, len(y), len(y))
            if len(np.unique(y[b])) == 2: bs.append(roc_auc_score(y[b], s[b]) - roc_auc_score(y[b], ex_s[b]))
        out['auc_diff_vs_exact'] = out['auc'] - out['auc_exact']; out['diff_ci95'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    rows[p] = out; print(p); [print('  ', k, v if not isinstance(v, float) else round(v, 4)) for k, v in out.items()]
