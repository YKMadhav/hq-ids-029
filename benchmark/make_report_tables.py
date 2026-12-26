#!/usr/bin/env python3
"""Regenerate every table of the four NetFlow benchmark reports from the committed CSV files (no experiment is run).

  python3 -I benchmark/make_report_tables.py OUT_DIR

Reads benchmark/results/*.csv and benchmark/results_dedup_impact.csv. Writes one markdown fragment per table into OUT_DIR and prints
the numbers quoted in the prose of BENCHMARK_RESULTS.md, GAP_V3_RESULTS.md, INVARIANT_V3_RESULTS.md and NOVELTY_V3_RESULTS.md.
Statistics: exact two-sided Wilcoxon signed-rank (scipy), Holm within a test family, percentile bootstrap (2000 resamples, seed 0) over pairs,
and the t-interval over seeds used by scripts/scratch_numbers.py for the paper table tab:scgap.
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, 'results'); OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(R, f))
SHOW = {}


def md(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|'] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]) + '\n'


def save(name, text): open(os.path.join(OUT, name + '.md'), 'w').write(text)


def wil(d):
    d = np.asarray(d, float)
    return stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1., run)
    return adj


def boot_ci(d, seed=0, n=2000):
    rng = np.random.RandomState(seed); d = np.asarray(d, float); b = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def t_ci(d):
    d = np.asarray(d, float); se = d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(.975, len(d) - 1); return d.mean() - t * se, d.mean() + t * se


f3, f4, fs, fp = '{:.3f}'.format, '{:.4f}'.format, '{:+.3f}'.format, '{:.2f}'.format
SRC = ['NF_UNSW', 'NF_TON', 'NF_CIC18']; SN = {'NF_UNSW': 'UNSW', 'NF_TON': 'TON', 'NF_CIC18': 'CIC18'}

# ======================= BENCHMARK_RESULTS.md =======================
dd = pd.read_csv(os.path.join(HERE, 'results_dedup_impact.csv'))
fam = sorted(dd.family.unique(), key=lambda x: (x != 'Analysis', x))
rows = []
for f in sorted(dd.family.unique()):
    r = [f]
    for s in SRC:
        x = dd[(dd.source == s) & (dd.family == f)]   # a family can hold several attack sub-types (e.g. CIC18 Web): sum them
        r.append('–' if x.empty else f"{int(x.full.sum()):,} → {int(x.after_dedup.sum()):,}")
    rows.append(r)
save('b_dedup', md(['family', 'UNSW full → distinct', 'TON full → distinct', 'CIC18 full → distinct'], rows))
share = {}
for s in SRC:
    x = dd[dd.source == s]; b = x[x.family == 'Benign']
    share[s] = dict(full=1 - b.full.sum() / x.full.sum(), real=1 - b.realistic.sum() / x.realistic.sum(), dedup=1 - b.after_dedup.sum() / x.after_dedup.sum())
SHOW['attack_share'] = {SN[s]: {k: round(100 * v, 1) for k, v in d.items()} for s, d in share.items()}

e1 = rd('e1_source_id.csv'); e1p = rd('e1_pairs.csv')
save('b_e1', md(['subset', 'accuracy', 'macro AUC'], [[r.subset, f4(r.acc), f4(r.auc)] for r in e1[e1.dropped_top == 0].itertuples()]))
save('b_e1_drop', md(['top features dropped', 'accuracy', 'macro AUC'], [[int(r.dropped_top), f4(r.acc), f4(r.auc)] for r in e1[e1.subset == 'benign'].itertuples()]))
save('b_e1_pairs', '; '.join(f"{r.pair} {r.acc:.4f}" for r in e1p.itertuples()))
SHOW['e1_pairs_auc'] = {r.pair: round(r.auc, 4) for r in e1p.itertuples()}

e2 = rd('e2_compat.csv')
g = e2.groupby(['family', 'train', 'test']).agg(n=('n_test_pos', 'first'), same=('same_family', 'mean'), om=('other_family_mean', 'mean'), ox=('other_family_max', 'mean'), al=('all_attacks', 'mean'), ins=('in_source', 'mean')).reset_index().sort_values(['family', 'train', 'test'])
save('b_e2', md(['family', 'train → test', 'test flows', 'F→F', 'other families (mean / max)', 'all attacks', 'in-source'],
                [[r.family, f"{SN[r.train]} → {SN[r.test]}", f"{int(r.n):,}", f3(r.same), f"{r.om:.3f} / {r.ox:.3f}", f3(r.al), f3(r.ins)] for r in g.itertuples()]))
SHOW['e2'] = dict(pairs=len(g), mean_same=round(g.same.mean(), 3), mean_ctrl=round(g.om.mean(), 3), diff=round((g.same - g.om).mean(), 3), p=round(wil(g.same - g.om), 3),
                  wins=int((g.same > g.om).sum()), below_chance=int((g.same < .5).sum()), seeds=sorted(e2.seed.unique().tolist()),
                  dos_pairs_below=[(r.train, r.test, round(r.same, 3)) for r in g.itertuples() if r.family == 'DoS'])

lo = rd('e3_loso.csv'); idom = lo[lo.model == 'xgb_in_domain'].groupby('target').auc.mean()
SHOW['indomain_xgb'] = {SN[t]: round(v, 3) for t, v in idom.items()}
ev = lo[lo.model.isin(['xgb', 'full', 'classical'])]
m = ev.groupby(['target', 'k', 'model'])[['auc', 'fpr', 'tpr']].mean().unstack('model')
rows = []
for t in ['NF_CIC18', 'NF_TON', 'NF_UNSW']:
    for k in [0, 100, 1000]:
        r = m.loc[(t, k)]
        rows.append([SN[t], k] + [f3(r[('auc', mo)]) for mo in ('xgb', 'full', 'classical')] + [' / '.join(f3(r[('fpr', mo)]) for mo in ('xgb', 'full', 'classical'))] + [' / '.join(f3(r[('tpr', mo)]) for mo in ('xgb', 'full', 'classical'))])
save('b_e3', md(['target', 'k', 'AUC xgb', 'AUC full', 'AUC classical', 'FPR xgb / full / classical', 'TPR xgb / full / classical'], rows))
mm = ev.groupby(['k', 'model'])[['auc', 'fpr']].mean().unstack('model'); rows = []
for k in [0, 100, 1000]:
    rows.append([k] + [f3(mm.loc[k, ('auc', mo)]) for mo in ('xgb', 'full', 'classical')] + [f3(mm.loc[k, ('fpr', mo)]) for mo in ('xgb', 'full', 'classical')])
save('b_e3_mean', md(['k', 'AUC xgb', 'AUC full', 'AUC classical', 'FPR xgb', 'FPR full', 'FPR classical'], rows))
P = ev.pivot_table(index=['target', 'seed', 'k'], columns='model', values='auc'); lines = []
cell_mean = {}
for k in [0, 100, 1000]:
    for a, b in (('xgb', 'full'), ('full', 'classical')):
        d = (P.xs(k, level='k')[a] - P.xs(k, level='k')[b]).values
        lines.append(f"- k={k}: {a} − {b} = {d.mean():+.3f} AUC, {int((d > 0).sum())}/{len(d)} wins, Wilcoxon p = {wil(d):.3f}")
        cell_mean[(k, a, b)] = (round(d.mean(), 3), int((d > 0).sum()), len(d), round(wil(d), 3))
save('b_e3_paired', '\n'.join(lines) + '\n')
SHOW['e3_paired'] = {f"k={k} {a}-{b}": v for (k, a, b), v in cell_mean.items()}
k0 = ev[ev.k == 0]; SHOW['e3_k0_fpr_range'] = (round(k0.groupby(['model']).fpr.mean().min(), 3), round(k0.groupby(['model']).fpr.mean().max(), 3))
SHOW['e3_k_ge100_fpr_range'] = (round(ev[ev.k > 0].groupby(['target', 'k', 'model']).fpr.mean().min(), 3), round(ev[ev.k > 0].groupby(['target', 'k', 'model']).fpr.mean().max(), 3))
SHOW['e3_xgb_k0_auc_cic18'] = round(m.loc[('NF_CIC18', 0), ('auc', 'xgb')], 3)
SHOW['e3_thr_from'] = ev.groupby('k').thr_from.agg(lambda x: sorted(x.dropna().unique().tolist())).to_dict()
SHOW['e3_n_cal_k100_mean'] = round(ev[(ev.k == 100)].n_cal.mean(), 1) if 'n_cal' in ev else None
SHOW['e3_prevalence'] = {SN[t]: round(v, 4) for t, v in ev.groupby('target').prevalence.mean().items()}

# ======================= NOVELTY_V3_RESULTS.md =======================
v1 = rd('v3_e1_source_id.csv')
save('n_e1', md(['Features', 'Accuracy', 'Macro AUC'], [[r.features, f4(r.acc), f4(r.macro_auc)] for r in v1.itertuples()]))
n = rd('v3_novelty.csv')
col = {}
def pm(arm, model, k): return n[(n.arm == arm) & (n.model == model) & (n.k == k)].groupby(['family', 'target']).auc.mean()
col = {'XGB novel k=0': pm('novel', 'xgb', 0), 'XGB seen-elsewhere k=0': pm('seen', 'xgb', 0), 'XGB within-source': pm('within_source_family_unseen', 'xgb', 0),
       'XGB k=5': pm('novel', 'xgb', 5), 'XGB k=20': pm('novel', 'xgb', 20), 'XGB k=50': pm('novel', 'xgb', 50), 'Full k=0': pm('novel', 'full', 0), 'Classical k=0': pm('novel', 'classical', 0),
       'Full k=50': pm('novel', 'full', 50), 'Classical k=50': pm('novel', 'classical', 50)}
T = pd.DataFrame(col); rows = [[f, t] + [f3(v) for v in r] for (f, t), r in T.iterrows()]
rows.append(['**Mean**', ''] + [f"**{f3(v)}**" for v in T.mean()])
save('n_pairs', md(['Family', 'Target'] + list(T.columns), rows))
tests = [('XGB k=50 - Full k=50', 'XGB k=50', 'Full k=50'), ('XGB k=50 - Classical k=50', 'XGB k=50', 'Classical k=50'), ('Full k=50 - Classical k=50', 'Full k=50', 'Classical k=50'),
         ('Full k=0 - Classical k=0', 'Full k=0', 'Classical k=0'), ('XGB seen-elsewhere k=0 - XGB novel k=0', 'XGB seen-elsewhere k=0', 'XGB novel k=0')]
ps = [wil(T[a] - T[b]) for _, a, b in tests]; ph = holm(ps)
save('n_tests', md(['A - B', 'Mean AUC diff', 'A wins', 'Raw p', 'Holm p'], [[nm, fs(( T[a] - T[b]).mean()), f"{int((T[a] > T[b]).sum())}/{len(T)}", f4(p), f4(h)] for (nm, a, b), p, h in zip(tests, ps, ph)]))
x = n[(n.arm == 'novel') & (n.model == 'xgb')].groupby(['k', 'seed', 'family', 'target']).agg(tpr=('tpr', 'mean'), fpr=('fpr', 'mean')).reset_index().groupby('k')[['tpr', 'fpr']].mean()
save('n_op', md(['Shots k', 'TPR', 'FPR'], [[int(k), f3(r.tpr), f3(r.fpr)] for k, r in x.iterrows()]))
SHOW['novelty'] = dict(means={c: round(T[c].mean(), 3) for c in T}, below_chance_k0=int((T['XGB novel k=0'] < .5).sum()), below_pairs=[(f, t, round(v, 2)) for (f, t), v in T['XGB novel k=0'].items() if v < .5],
                       seeds=sorted(n.seed.unique().tolist()), tests={nm: (fs((T[a] - T[b]).mean()), int((T[a] > T[b]).sum()), round(p, 4), round(h, 4)) for (nm, a, b), p, h in zip(tests, ps, ph)},
                       n_pairs=len(T), nan_in_unseen=int(T.isna().sum().sum()),
                       xgb_beats_full50=int((T['XGB k=50'] > T['Full k=50']).sum()), xgb_beats_cls50=int((T['XGB k=50'] > T['Classical k=50']).sum()))
mean_by_seed_k0 = n[(n.arm == 'novel') & (n.k == 0)].groupby(['model', 'seed']).auc.mean().unstack(); SHOW['novelty_k0_by_seed'] = mean_by_seed_k0.round(3).to_dict('index')

# ======================= GAP_V3_RESULTS.md =======================
gp = rd('v3_gap.csv'); MODELS = ['full', 'classical', 'frozen', 'mlp']; NP = gp.groupby('model').n_params.first().to_dict(); SHOW['gap_n_params'] = NP
rows = []
for ep in sorted(gp.epochs.unique()):
    pa = gp[gp.epochs == ep].groupby(['family', 'target', 'model']).auc.mean().unstack()
    rows.append([ep] + [f4(pa[mo].mean()) for mo in MODELS])
save('g_means', md(['Epochs', 'Full', 'Classical (matched)', 'Frozen circuit', 'MLP head'], rows))
pairs = [('full', 'classical'), ('full', 'frozen'), ('full', 'mlp'), ('frozen', 'classical'), ('mlp', 'classical')]; rows = []; paper_rows = []
for ep in sorted(gp.epochs.unique()):
    pa = gp[gp.epochs == ep].groupby(['family', 'target', 'model']).auc.mean().unstack()
    ps_ = [wil(pa[a] - pa[b]) for a, b in pairs]; ph_ = holm(ps_)
    for (a, b), p, h in zip(pairs, ps_, ph_):
        d = (pa[a] - pa[b]).values; lo_, hi_ = boot_ci(d)
        rows.append([ep, f"{a} - {b}", f"{d.mean():+.4f}", f"[{lo_:+.4f}, {hi_:+.4f}]", f"{int((d > 0).sum())}/{len(d)}", f4(p), f4(h)])
    ps2 = gp[gp.epochs == ep].groupby(['seed', 'model']).auc.mean().unstack()
    for b in ('classical', 'frozen', 'mlp'):
        d = (ps2['full'] - ps2[b]).values; l2, h2 = t_ci(d); paper_rows.append([ep, f"full - {b}", f"{d.mean():+.4f}", f"[{l2:+.4f}, {h2:+.4f}]", f"{int((d > 0).sum())}/{len(d)}"])
save('g_pairs', md(['Epochs', 'A - B', 'Mean', '95% CI (bootstrap over pairs)', 'A wins', 'Raw p', 'Holm p'], rows))
save('g_seeds', md(['Epochs', 'A - B', 'Mean over seeds', '95% t-interval over 10 seeds (as in the paper)', 'Seeds with A ahead'], paper_rows))
SHOW['gap'] = dict(rows=rows, seeds=gp.seed.nunique(), pairs=gp[['family', 'target']].drop_duplicates().shape[0])
gain = {mo: round(gp[gp.epochs == 20].groupby(['family', 'target']).auc.mean().mean() * 0 + (gp[(gp.epochs == 20) & (gp.model == mo)].auc.mean() - gp[(gp.epochs == 8) & (gp.model == mo)].auc.mean()), 4) for mo in MODELS}; SHOW['gap_8_to_20_gain'] = gain

# ======================= INVARIANT_V3_RESULTS.md =======================
iv = rd('v3_invariant.csv'); tg = ['NF3_BOT', 'NF3_CIC18', 'NF3_TON', 'NF3_UNSW']
def inv_table(k, methods=None):
    z = iv[iv.k == k].groupby(['method', 'target']).auc.mean().unstack(); z['mean'] = z[tg].mean(axis=1)
    z = z.sort_values('mean', ascending=False); return z
for k in (0, 50):
    z = inv_table(k); save(f'i_k{k}', md(['Method'] + tg + ['mean'], [[mo] + [f3(r[t]) for t in tg] + [f3(r['mean'])] for mo, r in z.iterrows()]))
    SHOW[f'inv_k{k}_mean'] = z['mean'].round(3).to_dict()
rows = []
for k in (0, 50):
    pv = iv[iv.k == k].pivot_table(index=['target', 'seed'], columns='method', values='auc')
    for mo in sorted(c for c in pv.columns if c != 'raw'):
        d = (pv[mo] - pv['raw']).dropna().values
        if len(d): rows.append([k, mo, f"{d.mean():+.3f}", f"{int((d > 0).sum())}/{len(d)}", f4(wil(d))])
save('i_paired', md(['k', 'Method', 'Mean AUC diff', 'Wins', 'p'], rows)); SHOW['inv_paired'] = rows
dg = rd('v3_invariant_diag.csv'); pv = dg.pivot_table(index='rep', columns='target', values='source_id_acc')[tg]; pv['mean'] = pv.mean(axis=1)
save('i_diag', md(['Representation'] + tg + ['mean'], [[rp] + [f3(r[t]) for t in tg] + [f3(r['mean'])] for rp, r in pv.iterrows()])); SHOW['inv_diag_mean'] = pv['mean'].round(3).to_dict()
ind = iv[iv.k == -1].groupby(['method', 'target']).auc.mean().unstack()[tg]
save('i_indomain', md(['Features'] + tg, [[mo] + [f3(r[t]) for t in tg] for mo, r in ind.iterrows()])); SHOW['inv_indomain_max_dev'] = round(float((ind.loc['in_domain_drop0'] - ind.loc['in_domain_drop20']).abs().max()), 4)
SHOW['inv_seeds'] = sorted(iv[iv.k != -1].seed.unique().tolist()); SHOW['inv_n_pairs'] = int(iv[(iv.k == 0) & (iv.method == 'raw')].shape[0])
for k in (0,):
    pass

import json; print(json.dumps(SHOW, indent=1, default=str))
