"""POST HOC control for param_budget.py: give the classical models a wider, validation-selected grid.
(RFF/TrainFourier frequency scale in {0.25,0.5,1,2,4}; lr in {0.005,0.02,0.1,0.3}; MLP lr grid widened.)
Selection on validation AUC only. Same data, splits, budgets and seeds as the pre-registered run."""
import sys, os, time, numpy as np, pandas as pd, torch, torch.nn as nn
from qadv.common import load_unsw, seed_everything
from qadv.param_budget import prep, fit, nparams, RFF, TrainFourier, MLP, LAYERS
from sklearn.metrics import roc_auc_score
torch.set_num_threads(1)
SC = [0.25, 0.5, 1, 2, 4]; LRS = [0.005, 0.02, 0.1, 0.3]

class TF2(TrainFourier):
    def __init__(s, D, scale):
        super().__init__(D); s.W.data = scale * torch.randn(8, D)

def main(seeds, out):
    Xa, ya, _, _ = load_unsw('data/UNSW_NB15_training-set.csv'); Xt, yt, _, _ = load_unsw('data/UNSW_NB15_testing-set.csv'); rows = []
    for seed in seeds:
        seed_everything(seed); Xtr, ytr, Xva, yva, Xte = prep(Xa, ya, Xt, seed)
        for L in LAYERS:
            P = 8 * L + 5
            cands = {'RFF*': [(lambda s=s: RFF(P - 1, s), ('s', s)) for s in SC],
                     'TrainFourier*': [(lambda s=s: TF2(max((P - 1) // 10, 1), s), ('s', s)) for s in SC],
                     'MLP*': [(lambda: MLP(max((P - 1) // 10, 1)), ('s', 0))]}
            for name, lst in cands.items():
                best = None
                for mk, tag in lst:
                    for lr in LRS:
                        torch.manual_seed(seed); m = mk(); v = fit(m, Xtr, ytr, Xva, yva, lr, 40)
                        if best is None or v > best[0]: best = (v, m, tag, lr)
                v, m, tag, lr = best
                with torch.no_grad(): s_ = m(Xte).numpy()
                rows.append(dict(seed=seed, budget=P, model=name, n_params=nparams(m), scale=tag[1], lr=lr, val_auc=v, test_auc=roc_auc_score(yt, s_))); print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)

if __name__ == '__main__':
    main([int(x) for x in sys.argv[1].split(',')], sys.argv[2])
