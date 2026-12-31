import pandas as pd, numpy as np, json
def h(t): print("\n###",t)
h("A extra.csv"); e=pd.read_csv('classical/directions/extra.csv'); print(e.to_string(index=False))
h("B held-out family recall per family/model"); g=pd.read_csv('results/grouped_artifact_results.csv')
x=g[g.protocol=='family_holdout']; print(x.pivot_table(index=['features','held_out_family'],columns='model',values='attack_recall').round(4).to_string())
h("D v3 novelty full-classical"); n=pd.read_csv('benchmark/results/v3_novelty.csv'); print(n.arm.unique(), n.model.unique(), n.seed.nunique())
for arm,gg in n.groupby('arm'):
  for k,g2 in gg.groupby('k'):
    p=g2.groupby(['seed','family','target','model']).auc.mean().unstack()
    if {'full','classical'}<=set(p): d=(p.full-p.classical).dropna(); s=d.groupby('seed').mean(); print(arm,k,'full-cls %.4f seeds'%d.mean(),len(s),s.round(4).tolist())
h("E dedup impact"); print(open('benchmark/results_dedup_impact.csv').read()[:2500])
h("J sens drop sign")
a=pd.read_csv('quantum/results/ablation_featdedup_5seeds.csv'); b=pd.read_csv('quantum/results/ablation_30seeds.csv')
a=a[a['eval']=='in_domain']; b=b[(b['eval']=='in_domain')&b.dataset.isin(a.dataset.unique())&b.seed.isin(a.seed.unique())]
print((b.groupby(['dataset','model']).auc.mean()-a.groupby(['dataset','model']).auc.mean()).round(5))
h("K zero-shot absolute AUC"); b=pd.read_csv('quantum/results/ablation_30seeds.csv'); print(b[b['eval']!='in_domain'].groupby(['dataset','eval','model']).auc.mean().unstack().round(3).to_string())
h("L qubo"); q=pd.read_csv('results/qadv/qubo_featsel_results.csv'); q=q[q.n==q.n.max()]; print(q.groupby('method')[['found_opt','approx_ratio','downstream_acc']].mean(), q.groupby('method').found_opt.sum())
h("M handshake std"); q=pd.read_csv('results/qadv/handshake_sizes.csv'); print(q.columns.tolist(), q.groupby(['cert','group'])[['c2s','s2c','first_c2s']].std().max().to_dict(), (~q.ok).sum())
h("N qstate noisy"); d=json.load(open('results/qadv/qstate_hw_sim_H3_L6_fake.json')); print(json.dumps(d)[:900])
h("O stacking vs boosting official"); t=pd.read_csv('classical/tuning/tuned_vs_default.csv'); print(t[(t.protocol=='B_official')&t.model.isin(['xgb','histgb','rf','extratrees'])].to_string(index=False))
